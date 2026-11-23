"""
app.py — Hyperliquid Perpetual Futures Trading & Alpha Terminal Server.

Runs on port 8089 by default (configurable via SERVER_PORT).
DRY_RUN=true by default.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Set

import httpx
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware import Middleware
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from core.alpha_engine import (
    FuturesSignalHysteresis,
    classify_macro_regime,
    compute_breakout_velocity,
    compute_futures_alpha_z,
    compute_microstructure_clean_vol,
)
from core.auto_trader import AutoFuturesTrader
from core.bracket_order_manager import (
    FuturesBracketOrderManager,
    calculate_futures_bracket_ticket,
)
from core.database import FuturesDatabase
from core.hl_executor import HyperliquidExecutor
from core.hl_ws_feed import HyperliquidWSFeed
from core.kill_switch import KillSwitch
from core.spot_feed_manager import SpotFeedManager

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
)
logger = logging.getLogger("HLFuturesApp")

# Load coin configs
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "coins.json")
with open(CONFIG_PATH, "r") as f:
    COIN_CONFIGS: Dict[str, Dict[str, Any]] = json.load(f)

ACTIVE_COINS = list(COIN_CONFIGS.keys())
DRY_RUN = os.getenv("DRY_RUN", "true").lower() not in ("0", "false", "no")
HL_MAINNET = os.getenv("HL_MAINNET", "true").lower() not in ("0", "false", "no")
INITIAL_BALANCE = float(os.getenv("INITIAL_PAPER_BALANCE", "1000.0"))

# Singletons
db = FuturesDatabase(db_path=os.getenv("HL_DB_PATH", "hl_bot.db"))
executor = HyperliquidExecutor(dry_run=DRY_RUN, mainnet=HL_MAINNET)
bracket_manager = FuturesBracketOrderManager(dry_run=DRY_RUN, executor=executor, db=db)
auto_trader = AutoFuturesTrader(bracket_manager=bracket_manager, enabled=True, dry_run=DRY_RUN)
kill_switch = KillSwitch(kill_file="KILL")

hl_ws = HyperliquidWSFeed(coins=ACTIVE_COINS)
spot_feed = SpotFeedManager(coins=ACTIVE_COINS, hl_feed=hl_ws)
hysteresis = FuturesSignalHysteresis(entry_z=0.45, hysteresis_band=0.12)

# Shared live state
live_matrix: Dict[str, Dict[str, Any]] = {}
universe_meta: Dict[str, Dict[str, Any]] = {}
top_movers: List[Dict[str, Any]] = []
macro_regime: Dict[str, Any] = {"regime": "CHOP_RANGE", "bias": "NEUTRAL", "size_mult": 0.75, "vol_ratio": 1.0}
chart_history: Dict[str, deque] = {c: deque(maxlen=360) for c in ACTIVE_COINS}
spot_tick_history: Dict[str, deque] = {c: deque(maxlen=60) for c in ACTIVE_COINS}
perp_basis_ema: Dict[str, float] = {}
brain_logs: deque = deque(maxlen=60)

ws_clients: Set[WebSocket] = set()
_shared_http_client: Optional[httpx.AsyncClient] = None


def infer_tick_size(price: float) -> float:
    """Infer Hyperliquid 5-sig-fig price tick size."""
    if price <= 0:
        return 0.01
    if price >= 10000:
        return 1.0
    if price >= 1000:
        return 0.1
    if price >= 100:
        return 0.01
    if price >= 10:
        return 0.001
    if price >= 1:
        return 0.0001
    if price >= 0.1:
        return 0.00001
    return 0.000001


def _log_event(msg: str, coin: str = "SYS", kind: str = "INFO"):
    brain_logs.append({
        "time": time.strftime("%H:%M:%S", time.localtime()),
        "coin": coin,
        "type": kind,
        "text": msg,
    })


def assemble_state_payload() -> Dict[str, Any]:
    stats = db.get_summary_stats(initial_balance=INITIAL_BALANCE)
    # Add unrealized PnL from active brackets
    unrealized = 0.0
    for b in bracket_manager.active_tickets.values():
        m = live_matrix.get(b.symbol, {})
        cur_px = float(m.get("hl_mid") or b.entry_price)
        diff = (cur_px - b.entry_price) if b.side == "LONG" else (b.entry_price - cur_px)
        unrealized += diff * b.filled_size
    stats["unrealized_pnl"] = round(unrealized, 2)
    stats["total_equity"] = round(stats["total_equity"] + unrealized, 2)

    return {
        "timestamp": round(time.time(), 2),
        "mode": "DRY_RUN" if DRY_RUN else "LIVE_MAINNET",
        "dry_run": DRY_RUN,
        "hl_ws_connected": hl_ws.is_fresh("BTC", max_age=5.0),
        "kill_switch": kill_switch.get_status(),
        "macro_regime": macro_regime,
        "auto_trader": {
            "enabled": auto_trader.enabled,
            "min_vol_usd": auto_trader.min_vol_usd,
            "max_concurrent": auto_trader.max_concurrent,
        },
        "portfolio": stats,
        "matrix": live_matrix,
        "top_movers": top_movers,
        "active_brackets": bracket_manager.get_active_tickets(),
        "bracket_history": bracket_manager.get_history_tickets(limit=15),
        "recent_trades": db.get_recent_trades(limit=20),
        "logs": list(brain_logs)[-20:],
    }


async def meta_refresh_loop():
    """Fetch all Hyperliquid perp metadata + UTC midnight prevDayPx + 24h volume every 15s."""
    global _shared_http_client
    hl_info_url = ("https://api.hyperliquid.xyz/info" if HL_MAINNET else "https://api.hyperliquid-testnet.xyz/info")
    while True:
        try:
            client = _shared_http_client
            if client is not None:
                r = await client.post(hl_info_url, json={"type": "metaAndAssetCtxs"}, timeout=5.0)
                if r.status_code == 200:
                    data = r.json()
                    meta_list, ctx_list = data[0]["universe"], data[1]
                    for m, c in zip(meta_list, ctx_list):
                        if m.get("isDelisted"):
                            continue
                        name = m["name"]
                        mid = float(c.get("midPx") or c.get("markPx") or 0.0)
                        prev = float(c.get("prevDayPx") or 0.0)
                        vol = float(c.get("dayNtlVlm") or 0.0)
                        funding = float(c.get("funding") or 0.0)
                        oi = float(c.get("openInterest") or 0.0) * mid
                        universe_meta[name] = {
                            "symbol": name,
                            "sz_decimals": int(m.get("szDecimals", 2)),
                            "max_leverage": int(m.get("maxLeverage", 5)),
                            "prev_day_px": prev,
                            "rest_mid": mid,
                            "day_vol_usd": vol,
                            "funding_hr": funding,
                            "oi_usd": oi,
                        }
        except Exception as e:
            logger.debug(f"[MetaRefresh] Error: {e}")
        await asyncio.sleep(15.0)


async def futures_alpha_loop():
    _log_event("Started Hyperliquid Perp Alpha, Top-20 Mover Scanner & Bracket Watcher.", kind="SYSTEM")
    while True:
        try:
            now = time.time()

            # 1. Rank Top 20 moving coins since UTC midnight (prevDayPx) with >= $500k 24h vol
            movers_scored = []
            for sym, um in list(universe_meta.items()):
                vol = um.get("day_vol_usd", 0.0)
                prev = um.get("prev_day_px", 0.0)
                live_px = hl_ws.get_spot(sym) or um.get("rest_mid", 0.0)
                if live_px > 0 and prev > 0 and vol >= 500_000.0:
                    chg_pct = ((live_px - prev) / prev) * 100.0
                    movers_scored.append((abs(chg_pct), chg_pct, sym, live_px, prev, vol, um))
            movers_scored.sort(reverse=True)
            top20 = movers_scored[:20]

            new_top_movers: List[Dict[str, Any]] = []
            active_symbols: Set[str] = set(ACTIVE_COINS)
            for t in bracket_manager.active_tickets.values():
                active_symbols.add(t.symbol)
            for _, _, sym, _, _, _, _ in top20:
                active_symbols.add(sym)

            # 2. Update matrix & 5m rolling chart history for BTC, ETH, active positions & Top 20
            for coin in active_symbols:
                cfg = COIN_CONFIGS.get(coin, {})
                um = universe_meta.get(coin, {})
                hl_mid = hl_ws.get_spot(coin) or um.get("rest_mid", 0.0) or 0.0
                cf_spot = spot_feed.get_cf_spot(coin, max_age=5.0) if coin in COIN_CONFIGS else 0.0
                if hl_mid <= 0 and cf_spot > 0:
                    hl_mid = cf_spot
                if hl_mid <= 0:
                    continue

                if coin not in spot_tick_history:
                    spot_tick_history[coin] = deque(maxlen=60)
                if coin not in chart_history:
                    chart_history[coin] = deque(maxlen=360)

                spot_tick_history[coin].append((now, hl_mid))
                base_vol = float(cfg.get("vol_15m_dollar") or max(1e-6, hl_mid * 0.004))
                eff_vol_15m, realized_15m = compute_microstructure_clean_vol(
                    tick_history=list(spot_tick_history[coin]),
                    base_vol=base_vol,
                    bucket_seconds=3.0,
                )

                # Perp-vs-Spot Basis & Impulse (when spot composite available)
                basis_dollar = (hl_mid - cf_spot) if cf_spot > 0 else 0.0
                basis_bps = ((basis_dollar / cf_spot) * 10000.0) if cf_spot > 0 else 0.0
                if cf_spot > 0:
                    if coin not in perp_basis_ema:
                        perp_basis_ema[coin] = basis_dollar
                    else:
                        perp_basis_ema[coin] = 0.95 * perp_basis_ema[coin] + 0.05 * basis_dollar
                    basis_imp_bps = ((basis_dollar - perp_basis_ema[coin]) / cf_spot) * 10000.0
                else:
                    basis_imp_bps = 0.0

                max_age_ms = float(cfg.get("max_feed_age_ms", 3000.0))
                is_hl_fresh = hl_ws.is_fresh(coin, max_age_ms=max_age_ms) and hl_ws.get_age_ms(coin) <= max_age_ms
                ofi_z = hl_ws.get_ofi_z(coin) if (is_hl_fresh and coin in COIN_CONFIGS) else 0.0
                spot_tfi = spot_feed.get_spot_tfi(coin, window_s=30.0) if coin in COIN_CONFIGS else 0.0
                book_imb = spot_feed.get_book_imbalance(coin) if coin in COIN_CONFIGS else 0.0

                # 15s vs 180s momentum Z (works for ALL Top 20 movers!)
                momentum_z = 0.0
                ch_pts = list(chart_history[coin])
                if len(ch_pts) >= 6:
                    p_short = [pt[1] for pt in ch_pts if pt[0] >= (now - 15.0) and pt[1] > 0]
                    p_long = [pt[1] for pt in ch_pts if pt[0] >= (now - 180.0) and pt[1] > 0]
                    if p_short and p_long:
                        vol_3m = max(1e-9, eff_vol_15m * math.sqrt(180.0 / 900.0))
                        momentum_z = max(-1.5, min(1.5, (sum(p_short) / len(p_short) - sum(p_long) / len(p_long)) / vol_3m))

                alpha_z = compute_futures_alpha_z(
                    basis_imp_bps=basis_imp_bps,
                    ofi_z=ofi_z,
                    is_hl_fresh=is_hl_fresh,
                    spot_tfi=spot_tfi,
                    book_imb=book_imb,
                    momentum_z=momentum_z,
                    max_z=float(cfg.get("alpha_z_clamp", 1.5)),
                )
                signal = hysteresis.update(coin, alpha_z)

                events = bracket_manager.on_tick(coin, mid_price=hl_mid, current_time=now)
                for ev in events:
                    if ev["status"] == "CLOSED_SL":
                        auto_trader.record_stop_loss(coin, now=now)
                    _log_event(
                        f"{ev['status']}: {coin} @ {ev['exit_price']} | PnL ${ev['pnl_usd']:+.2f}",
                        coin=coin,
                        kind=ev["status"],
                    )

                z_30s, z_3m_vel, is_massive_move = compute_breakout_velocity(ch_pts, now, eff_vol_15m)

                book_pair = hl_ws.prev_books.get(coin)
                best_bid = float(book_pair[0][0][0]) if book_pair and book_pair[0] else hl_mid
                best_ask = float(book_pair[1][0][0]) if book_pair and book_pair[1] else hl_mid

                prev_day_px = um.get("prev_day_px", 0.0)
                chg_24h = ((hl_mid - prev_day_px) / prev_day_px * 100.0) if prev_day_px > 0 else 0.0

                live_matrix[coin] = {
                    "symbol": coin,
                    "hl_mid": hl_mid,
                    "hl_bid": best_bid,
                    "hl_ask": best_ask,
                    "cf_spot": round(cf_spot, 2) if cf_spot > 0 else 0.0,
                    "prev_day_px": prev_day_px,
                    "chg_24h_pct": round(chg_24h, 2),
                    "day_vol_usd": um.get("day_vol_usd", 0.0),
                    "funding_hr": um.get("funding_hr", 0.0),
                    "max_leverage": um.get("max_leverage", cfg.get("max_leverage", 5)),
                    "sz_decimals": um.get("sz_decimals", cfg.get("sz_decimals", 2)),
                    "tick_size": cfg.get("tick_size") or infer_tick_size(hl_mid),
                    "basis_dollar": round(basis_dollar, 2),
                    "basis_bps": round(basis_bps, 2),
                    "basis_imp_bps": round(basis_imp_bps, 2),
                    "ofi_z": round(ofi_z, 2),
                    "spot_tfi": round(spot_tfi, 3),
                    "book_imb": round(book_imb, 3),
                    "momentum_z": round(momentum_z, 3),
                    "z_30s": z_30s,
                    "z_3m": z_3m_vel,
                    "is_massive_move": is_massive_move,
                    "alpha_z": round(alpha_z, 3),
                    "signal": signal,
                    "eff_vol_15m": round(eff_vol_15m, 6 if hl_mid < 1 else 2),
                    "realized_15m": round(realized_15m, 6 if hl_mid < 1 else 2),
                    "is_hl_fresh": is_hl_fresh,
                    "ts": round(now, 2),
                }

                last_pt = chart_history[coin][-1] if chart_history[coin] else None
                if not last_pt or (now - last_pt[0]) >= 0.8:
                    chart_history[coin].append([round(now, 2), hl_mid, round(cf_spot, 2) if cf_spot > 0 else 0.0])

            # 3. Update Global Macro Regime & Run Automated Long/Short Trader
            macro_regime.update(classify_macro_regime(
                live_matrix.get("BTC"),
                live_matrix.get("ETH"),
                btc_base_vol=float(COIN_CONFIGS.get("BTC", {}).get("vol_15m_dollar", 220.0)),
                eth_base_vol=float(COIN_CONFIGS.get("ETH", {}).get("vol_15m_dollar", 12.0)),
            ))
            opened_auto = await auto_trader.evaluate_and_trade(
                live_matrix=live_matrix,
                macro_regime=macro_regime,
                kill_switch_tripped=kill_switch.is_tripped(),
                now=now,
            )
            for ot in opened_auto:
                _log_event(
                    f"AUTO {ot.side} {ot.filled_size} {ot.symbol} @ {ot.entry_price} ({ot.leverage}x) | TP {ot.tp_price} | SL {ot.sl_price}",
                    coin=ot.symbol,
                    kind="AUTO_OPEN",
                )

            # 4. Build Top 20 Movers list
            for rank, (_, chg_pct, sym, live_px, prev, vol, um) in enumerate(top20, 1):
                m_entry = live_matrix.get(sym, {})
                new_top_movers.append({
                    "rank": rank,
                    "symbol": sym,
                    "hl_mid": live_px,
                    "prev_day_px": prev,
                    "chg_24h_pct": round(chg_pct, 2),
                    "day_vol_usd": round(vol, 0),
                    "funding_hr_pct": round(um.get("funding_hr", 0.0) * 100.0, 4),
                    "max_leverage": um.get("max_leverage", 5),
                    "alpha_z": m_entry.get("alpha_z", 0.0),
                    "signal": m_entry.get("signal", "FLAT"),
                    "momentum_z": m_entry.get("momentum_z", 0.0),
                    "z_30s": m_entry.get("z_30s", 0.0),
                    "is_massive_move": m_entry.get("is_massive_move", False),
                    "is_tradable": auto_trader.is_tradable(m_entry),
                })
            top_movers[:] = new_top_movers
        except Exception as e:
            logger.warning(f"[AlphaLoop] Error: {e}")
        await asyncio.sleep(0.5)


async def ws_broadcast_loop():
    last_hash = ""
    while True:
        try:
            if ws_clients:
                payload = assemble_state_payload()
                h = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
                if h != last_hash:
                    last_hash = h
                    msg = json.dumps({"type": "tick_stream", "data": payload})
                    dead = []
                    for ws in list(ws_clients):
                        try:
                            await ws.send_text(msg)
                        except Exception:
                            dead.append(ws)
                    for ws in dead:
                        ws_clients.discard(ws)
        except Exception:
            pass
        await asyncio.sleep(0.25)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _shared_http_client
    _shared_http_client = httpx.AsyncClient(timeout=5.0)
    t_hl = asyncio.create_task(hl_ws.connect_and_listen())
    await spot_feed.start()
    t_meta = asyncio.create_task(meta_refresh_loop())
    t1 = asyncio.create_task(futures_alpha_loop())
    t2 = asyncio.create_task(ws_broadcast_loop())
    yield
    t1.cancel()
    t2.cancel()
    t_meta.cancel()
    t_hl.cancel()
    await spot_feed.stop()
    hl_ws.stop()
    if _shared_http_client:
        await _shared_http_client.aclose()


# Endpoints
async def serve_terminal(request):
    path = os.path.join(os.path.dirname(__file__), "templates", "terminal.html")
    with open(path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


async def get_state(request):
    return JSONResponse(assemble_state_payload())


async def get_chart_history(request):
    cutoff = time.time() - 305.0
    return JSONResponse({c: [pt for pt in list(dq) if pt[0] >= cutoff] for c, dq in chart_history.items()})


async def post_trade_bracket(request):
    if kill_switch.is_tripped():
        return JSONResponse({"status": "error", "message": "Kill switch is TRIPPED"}, status_code=403)
    try:
        body = await request.json()
        raw_sym = str(body.get("symbol", "BTC"))
        # Preserve exact casing if in universe_meta (e.g. kBONK), else uppercase
        symbol = raw_sym if raw_sym in universe_meta or raw_sym in live_matrix else raw_sym.upper()
        if symbol not in COIN_CONFIGS and symbol not in universe_meta and symbol not in live_matrix:
            return JSONResponse({"status": "error", "message": f"Unsupported symbol {symbol}"}, status_code=400)
        cfg = COIN_CONFIGS.get(symbol, {})
        um = universe_meta.get(symbol, {})
        m = live_matrix.get(symbol, {})
        entry_price = float(body.get("entry_price") or m.get("hl_mid") or um.get("rest_mid") or 0.0)
        if entry_price <= 0:
            return JSONResponse({"status": "error", "message": "No live price available yet"}, status_code=400)

        max_lev = int(um.get("max_leverage") or cfg.get("max_leverage") or 5)
        req_lev = max(1, min(max_lev, int(body.get("leverage", cfg.get("default_leverage", min(3, max_lev))))))
        tick_sz = float(cfg.get("tick_size") or m.get("tick_size") or infer_tick_size(entry_price))
        sz_dec = int(um.get("sz_decimals") if "sz_decimals" in um else cfg.get("sz_decimals", 2))

        ticket = calculate_futures_bracket_ticket(
            symbol=symbol,
            side=body.get("side", "LONG"),
            entry_price=entry_price,
            notional_usd=body.get("notional_usd"),
            size=body.get("size"),
            leverage=req_lev,
            tick_size=tick_sz,
            sz_decimals=sz_dec,
            tp_pct=float(body.get("tp_pct", cfg.get("default_tp_pct", 0.60))),
            sl_pct=float(body.get("sl_pct", cfg.get("default_sl_pct", 0.40))),
            tp_price=body.get("tp_price"),
            sl_price=body.get("sl_price"),
            dry_run=bool(body.get("dry_run", DRY_RUN)),
        )
        res = await bracket_manager.execute_one_click_entry(ticket)
        _log_event(
            f"ONE-CLICK {res.side} {res.filled_size} {res.symbol} @ {res.entry_price} ({res.leverage}x) | TP {res.tp_price} | SL {res.sl_price}",
            coin=symbol,
            kind="ORDER",
        )
        code = 200 if res.status == "ACTIVE" else 400
        return JSONResponse({"status": "success" if code == 200 else "rejected", "ticket": res.to_dict()}, status_code=code)
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


async def post_trade_bracket_cancel(request):
    try:
        body = await request.json()
        price_map = {c: m.get("hl_mid", 0.0) for c, m in live_matrix.items()}
        if body.get("all"):
            closed = bracket_manager.cancel_all_brackets(price_map=price_map)
            _log_event(f"FLATTENED {len(closed)} active bracket(s).", kind="FLATTEN")
            return JSONResponse({"status": "success", "cancelled_count": len(closed)})
        tid = body.get("ticket_id")
        if tid:
            t = bracket_manager.active_tickets.get(tid)
            px = price_map.get(t.symbol) if t else None
            res = bracket_manager.cancel_or_flatten_ticket(tid, current_price=px)
            if res:
                _log_event(f"FLATTENED {res.symbol} #{tid} @ {res.exit_price} | PnL ${res.realized_pnl_usd:+.2f}", coin=res.symbol, kind="FLATTEN")
                return JSONResponse({"status": "success", "ticket": res.to_dict()})
            return JSONResponse({"status": "not_found"}, status_code=404)
        return JSONResponse({"status": "error", "message": "ticket_id or all=true required"}, status_code=400)
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


async def post_kill_trip(request):
    kill_switch.trip(reason="Manual trip from dashboard")
    price_map = {c: m.get("hl_mid", 0.0) for c, m in live_matrix.items()}
    bracket_manager.cancel_all_brackets(price_map=price_map)
    _log_event("KILL SWITCH TRIPPED! All positions flattened.", kind="KILL")
    return JSONResponse({"status": "tripped"})


async def post_kill_reset(request):
    kill_switch.reset()
    _log_event("Kill switch RESET and re-armed.", kind="KILL")
    return JSONResponse({"status": "armed"})


async def post_auto_trade_toggle(request):
    try:
        body = await request.json()
        if "enabled" in body:
            auto_trader.enabled = bool(body["enabled"])
        else:
            auto_trader.enabled = not auto_trader.enabled
        _log_event(f"Auto-Trader {'ENABLED' if auto_trader.enabled else 'PAUSED'}.", kind="SYSTEM")
        return JSONResponse({"enabled": auto_trader.enabled})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)


async def sse_stream(request):
    async def gen():
        last_h = ""
        while True:
            if await request.is_disconnected():
                break
            payload = assemble_state_payload()
            h = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
            if h != last_h:
                last_h = h
                yield f"data: {json.dumps(payload)}\n\n"
            await asyncio.sleep(0.25)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


async def health(request):
    return JSONResponse({"status": "healthy", "service": "hyperliquid-futures-bot", "dry_run": DRY_RUN})


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/", serve_terminal, methods=["GET"]),
    Route("/terminal", serve_terminal, methods=["GET"]),
    Route("/api/state", get_state, methods=["GET"]),
    Route("/api/chart/history", get_chart_history, methods=["GET"]),
    Route("/api/stream", sse_stream, methods=["GET"]),
    Route("/api/trade/bracket", post_trade_bracket, methods=["POST"]),
    Route("/api/trade/bracket/cancel", post_trade_bracket_cancel, methods=["POST"]),
    Route("/api/kill-switch/trip", post_kill_trip, methods=["POST"]),
    Route("/api/kill-switch/reset", post_kill_reset, methods=["POST"]),
    Route("/api/auto-trade/toggle", post_auto_trade_toggle, methods=["POST"]),
]

app = FastAPI(
    title="Hyperliquid Perpetual Futures Terminal",
    version="1.0.0",
    routes=routes,
    lifespan=lifespan,
    middleware=[Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])],
)


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        await websocket.send_json({"type": "snapshot", "data": assemble_state_payload()})
        while True:
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        ws_clients.discard(websocket)
    except Exception:
        ws_clients.discard(websocket)


if __name__ == "__main__":
    port = int(os.getenv("SERVER_PORT", "8089"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, log_level="info")
