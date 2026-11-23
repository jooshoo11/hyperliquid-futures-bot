"""
core/bracket_order_manager.py — Hyperliquid Perpetual Futures Bracket (Auto TP/SL + OCO) Manager.

Supports both LONG and SHORT perpetual positions with:
- Exact tick_size and sz_decimals precision rounding
- Strict invariant validation:
  * LONG:  0 < sl_price < entry_price < tp_price
  * SHORT: 0 < tp_price < entry_price < sl_price
- Partial-fill exit scaling (exits never exceed actual filled size)
- Entry rejection / zero-fill disarm cleanup
- OCO exit monitoring (`on_tick`) + manual flatten (`cancel_or_flatten_ticket`, `cancel_all_brackets`)
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("HLBracketManager")

DEFAULT_TAKER_FEE_RATE = 0.00035  # 3.5 bps Hyperliquid taker fee


def round_to_tick(price: float, tick_size: float) -> float:
    if tick_size <= 0:
        return round(price, 2)
    ticks = round(price / tick_size)
    # Avoid floating point representation artifacts
    decimals = max(0, len(str(tick_size).split(".")[1]) if "." in str(tick_size) else 0)
    return round(ticks * tick_size, decimals)


def round_size(size: float, sz_decimals: int) -> float:
    return round(max(0.0, float(size)), max(0, int(sz_decimals)))


@dataclass
class FuturesBracketTicket:
    ticket_id: str
    symbol: str
    side: str  # "LONG" or "SHORT"
    leverage: int
    requested_size: float
    filled_size: float
    entry_price: float
    tp_price: float
    sl_price: float
    tp_pct: float
    sl_pct: float
    notional_usd: float
    est_fee_usd: float
    status: str = "PENDING"  # PENDING, ACTIVE, CLOSED_TP, CLOSED_SL, FLATTENED, REJECTED
    dry_run: bool = True
    entry_order_id: Optional[str] = None
    exit_order_id: Optional[str] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    realized_pnl_usd: float = 0.0
    roe_pct: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    logs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticket_id": self.ticket_id,
            "symbol": self.symbol,
            "side": self.side,
            "leverage": self.leverage,
            "requested_size": self.requested_size,
            "filled_size": self.filled_size,
            "entry_price": self.entry_price,
            "tp_price": self.tp_price,
            "sl_price": self.sl_price,
            "tp_pct": self.tp_pct,
            "sl_pct": self.sl_pct,
            "notional_usd": self.notional_usd,
            "est_fee_usd": self.est_fee_usd,
            "status": self.status,
            "dry_run": self.dry_run,
            "entry_order_id": self.entry_order_id,
            "exit_order_id": self.exit_order_id,
            "exit_price": self.exit_price,
            "exit_reason": self.exit_reason,
            "realized_pnl_usd": self.realized_pnl_usd,
            "roe_pct": self.roe_pct,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "logs": list(self.logs[-10:]),
        }


def calculate_futures_bracket_ticket(
    symbol: str,
    side: str,
    entry_price: float,
    notional_usd: Optional[float] = None,
    size: Optional[float] = None,
    leverage: int = 3,
    tick_size: float = 1.0,
    sz_decimals: int = 5,
    tp_pct: float = 0.60,
    sl_pct: float = 0.40,
    tp_price: Optional[float] = None,
    sl_price: Optional[float] = None,
    dry_run: bool = True,
) -> FuturesBracketTicket:
    sym = symbol.upper()
    s = side.upper()
    if s in ("BUY", "YES"):
        s = "LONG"
    elif s in ("SELL", "NO"):
        s = "SHORT"

    ep = round_to_tick(float(entry_price), tick_size)
    if size is not None and size > 0:
        qty = round_size(float(size), sz_decimals)
    elif notional_usd is not None and notional_usd > 0 and ep > 0:
        qty = round_size(float(notional_usd) / ep, sz_decimals)
    else:
        qty = round_size(100.0 / max(1e-6, ep), sz_decimals)

    notional = round(qty * ep, 2)
    fee_est = round(notional * DEFAULT_TAKER_FEE_RATE * 2.0, 4)

    if tp_price is not None:
        tp_px = round_to_tick(float(tp_price), tick_size)
    else:
        mult = (1.0 + tp_pct / 100.0) if s == "LONG" else (1.0 - tp_pct / 100.0)
        tp_px = round_to_tick(ep * mult, tick_size)

    if sl_price is not None:
        sl_px = round_to_tick(float(sl_price), tick_size)
    else:
        mult = (1.0 - sl_pct / 100.0) if s == "LONG" else (1.0 + sl_pct / 100.0)
        sl_px = round_to_tick(ep * mult, tick_size)

    actual_tp_pct = round(abs(tp_px - ep) / max(1e-9, ep) * 100.0, 3)
    actual_sl_pct = round(abs(sl_px - ep) / max(1e-9, ep) * 100.0, 3)

    tid = f"hlb_{uuid.uuid4().hex[:10]}"
    t = FuturesBracketTicket(
        ticket_id=tid,
        symbol=sym,
        side=s,
        leverage=max(1, min(20, int(leverage))),
        requested_size=qty,
        filled_size=0.0,
        entry_price=ep,
        tp_price=tp_px,
        sl_price=sl_px,
        tp_pct=actual_tp_pct,
        sl_pct=actual_sl_pct,
        notional_usd=notional,
        est_fee_usd=fee_est,
        dry_run=dry_run,
    )
    t.logs.append(f"Ticket created: {s} {qty} {sym} @ {ep} ({leverage}x) | TP {tp_px} | SL {sl_px}")
    return t


def validate_futures_bracket_ticket(ticket: FuturesBracketTicket, min_notional_usd: float = 10.0) -> Tuple[bool, str]:
    if ticket.side not in ("LONG", "SHORT"):
        return False, f"Invalid side {ticket.side} (must be LONG or SHORT)"
    if ticket.requested_size <= 0 or ticket.entry_price <= 0:
        return False, "Size and entry_price must be positive"
    if ticket.notional_usd < min_notional_usd:
        return False, f"Notional ${ticket.notional_usd:.2f} below minimum ${min_notional_usd:.2f}"
    if ticket.side == "LONG":
        if not (0 < ticket.sl_price < ticket.entry_price < ticket.tp_price):
            return False, f"Invalid LONG bounds: SL ({ticket.sl_price}) < Entry ({ticket.entry_price}) < TP ({ticket.tp_price}) required"
    else:
        if not (0 < ticket.tp_price < ticket.entry_price < ticket.sl_price):
            return False, f"Invalid SHORT bounds: TP ({ticket.tp_price}) < Entry ({ticket.entry_price}) < SL ({ticket.sl_price}) required"
    return True, "OK"


class FuturesBracketOrderManager:
    def __init__(self, dry_run: bool = True, executor=None, db=None):
        self.dry_run = dry_run
        self.executor = executor
        self.db = db
        self.active_tickets: Dict[str, FuturesBracketTicket] = {}
        self.history_tickets: List[FuturesBracketTicket] = []

    async def execute_one_click_entry(self, ticket: FuturesBracketTicket) -> FuturesBracketTicket:
        valid, reason = validate_futures_bracket_ticket(ticket)
        if not valid:
            ticket.status = "REJECTED"
            ticket.exit_reason = reason
            ticket.logs.append(f"[REJECTED] {reason}")
            self.history_tickets.append(ticket)
            logger.warning(f"[BracketManager REJECTED] {reason}")
            return ticket

        if self.executor and not ticket.dry_run:
            await self.executor.update_leverage(ticket.symbol, ticket.leverage)
            res = await self.executor.place_market_order(
                symbol=ticket.symbol,
                is_buy=(ticket.side == "LONG"),
                size=ticket.requested_size,
                limit_px=ticket.entry_price,
                reduce_only=False,
                client_order_id=ticket.ticket_id,
            )
            filled = float(res.get("filled_size", 0.0))
            if res.get("status") != "filled" or filled <= 0:
                ticket.status = "REJECTED"
                ticket.exit_reason = res.get("error", "Zero fill / entry rejected")
                ticket.logs.append(f"[ENTRY FAILED] {ticket.exit_reason}")
                self.history_tickets.append(ticket)
                return ticket
            ticket.filled_size = filled
            ticket.entry_price = float(res.get("avg_px", ticket.entry_price))
            ticket.entry_order_id = res.get("order_id")
        else:
            ticket.filled_size = ticket.requested_size
            ticket.entry_order_id = f"sim_{ticket.ticket_id}"

        ticket.status = "ACTIVE"
        ticket.updated_at = time.time()
        msg = (
            f"[ARMED] {ticket.side} {ticket.filled_size} {ticket.symbol} @ {ticket.entry_price} "
            f"| Auto TP: {ticket.tp_price} | Auto SL: {ticket.sl_price} [DRY_RUN={ticket.dry_run}]"
        )
        ticket.logs.append(msg)
        logger.info(msg)
        self.active_tickets[ticket.ticket_id] = ticket
        return ticket

    def on_tick(self, symbol: str, mid_price: float, current_time: Optional[float] = None) -> List[Dict[str, Any]]:
        """Evaluate all active brackets for `symbol` against live `mid_price` and trigger OCO exits."""
        if mid_price <= 0:
            return []
        now = current_time or time.time()
        sym = symbol.upper()
        events: List[Dict[str, Any]] = []

        for tid, t in list(self.active_tickets.items()):
            if t.symbol != sym or t.status != "ACTIVE":
                continue

            triggered = None
            if t.side == "LONG":
                if mid_price >= t.tp_price:
                    triggered = ("CLOSED_TP", "TAKE_PROFIT", mid_price)
                elif mid_price <= t.sl_price:
                    triggered = ("CLOSED_SL", "STOP_LOSS", mid_price)
            else:
                if mid_price <= t.tp_price:
                    triggered = ("CLOSED_TP", "TAKE_PROFIT", mid_price)
                elif mid_price >= t.sl_price:
                    triggered = ("CLOSED_SL", "STOP_LOSS", mid_price)

            if triggered:
                new_status, reason, exit_px = triggered
                self._close_ticket(t, new_status=new_status, reason=reason, exit_px=exit_px, now=now)
                events.append({"ticket_id": tid, "symbol": sym, "status": new_status, "exit_price": exit_px, "pnl_usd": t.realized_pnl_usd})
        return events

    def _close_ticket(self, t: FuturesBracketTicket, new_status: str, reason: str, exit_px: float, now: float):
        diff = (exit_px - t.entry_price) if t.side == "LONG" else (t.entry_price - exit_px)
        gross_pnl = diff * t.filled_size
        fee = (t.entry_price * t.filled_size + exit_px * t.filled_size) * DEFAULT_TAKER_FEE_RATE
        net_pnl = round(gross_pnl - fee, 4)
        margin = max(1e-6, (t.entry_price * t.filled_size) / max(1, t.leverage))
        roe = round((net_pnl / margin) * 100.0, 2)

        t.status = new_status
        t.exit_reason = reason
        t.exit_price = exit_px
        t.realized_pnl_usd = net_pnl
        t.roe_pct = roe
        t.updated_at = now
        t.logs.append(f"[{reason}] Closed {t.filled_size} {t.symbol} @ {exit_px} | PnL: ${net_pnl:+.2f} ({roe:+.1f}% ROE)")
        logger.info(f"[BracketManager {reason}] {t.ticket_id} {t.symbol} @ {exit_px} | Net PnL: ${net_pnl:+.2f}")

        self.active_tickets.pop(t.ticket_id, None)
        self.history_tickets.append(t)

        if self.db is not None:
            self.db.record_trade(
                {
                    "ticket_id": t.ticket_id,
                    "symbol": t.symbol,
                    "side": t.side,
                    "leverage": t.leverage,
                    "size": t.filled_size,
                    "notional_usd": round(t.filled_size * t.entry_price, 2),
                    "entry_price": t.entry_price,
                    "exit_price": exit_px,
                    "tp_price": t.tp_price,
                    "sl_price": t.sl_price,
                    "pnl_usd": net_pnl,
                    "roe_pct": roe,
                    "fee_usd": round(fee, 4),
                    "exit_reason": reason,
                    "status": "CLOSED",
                    "dry_run": t.dry_run,
                    "created_at": t.created_at,
                    "closed_at": now,
                }
            )

    def cancel_or_flatten_ticket(self, ticket_id: str, current_price: Optional[float] = None) -> Optional[FuturesBracketTicket]:
        t = self.active_tickets.get(ticket_id)
        if not t:
            return None
        px = current_price if (current_price and current_price > 0) else t.entry_price
        self._close_ticket(t, new_status="FLATTENED", reason="MANUAL_FLATTEN", exit_px=px, now=time.time())
        return t

    def cancel_all_brackets(self, price_map: Optional[Dict[str, float]] = None) -> List[FuturesBracketTicket]:
        closed: List[FuturesBracketTicket] = []
        pm = price_map or {}
        for tid in list(self.active_tickets.keys()):
            t = self.active_tickets[tid]
            res = self.cancel_or_flatten_ticket(tid, current_price=pm.get(t.symbol))
            if res:
                closed.append(res)
        return closed

    def get_active_tickets(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self.active_tickets.values()]

    def get_history_tickets(self, limit: int = 25) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in reversed(self.history_tickets[-limit:])]
