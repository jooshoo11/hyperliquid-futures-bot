"""
core/auto_trader.py — Regime-Aware Automated Long/Short Perpetual Trader + Massive-Move Breakout Override.

Evaluates tradable liquid Hyperliquid perpetuals (vol >= $5M) each cycle:
  1. Aligns with Macro Market Regime (RISK_ON_BULL, RISK_OFF_BEAR, CHOP_RANGE, VOL_SHOCK)
  2. Allows Massive-Move Breakout Overrides (|z_30s| >= 2.2 and |z_3m| >= 1.5 same sign)
     even during CHOP_RANGE, with scaled risk sizing.
  3. Enforces max concurrent positions (3), 1 position per coin, directional cap (2),
     and 180s cooldown after a stop-loss.
"""

import logging
import time
from typing import Any, Dict, List, Optional

from core.bracket_order_manager import (
    FuturesBracketOrderManager,
    FuturesBracketTicket,
    calculate_futures_bracket_ticket,
)

logger = logging.getLogger("AutoFuturesTrader")


class AutoFuturesTrader:
    def __init__(
        self,
        bracket_manager: FuturesBracketOrderManager,
        enabled: bool = True,
        min_vol_usd: float = 5_000_000.0,
        base_notional_usd: float = 150.0,
        max_concurrent: int = 3,
        max_same_dir: int = 2,
        sl_cooldown_s: float = 180.0,
        dry_run: bool = True,
    ):
        self.bracket_manager = bracket_manager
        self.enabled = enabled
        self.min_vol_usd = min_vol_usd
        self.base_notional_usd = base_notional_usd
        self.max_concurrent = max_concurrent
        self.max_same_dir = max_same_dir
        self.sl_cooldown_s = sl_cooldown_s
        self.dry_run = dry_run
        self._sl_cooldown_until: Dict[str, float] = {}

    def record_stop_loss(self, symbol: str, now: Optional[float] = None):
        ts = now or time.time()
        self._sl_cooldown_until[symbol] = ts + self.sl_cooldown_s

    def is_tradable(self, m: Dict[str, Any]) -> bool:
        if not m or float(m.get("hl_mid", 0.0)) <= 0:
            return False
        sym = m.get("symbol", "")
        # BTC & ETH are always tradable; altcoins require >= min_vol_usd and >= 3x max leverage
        if sym in ("BTC", "ETH"):
            return True
        return float(m.get("day_vol_usd", 0.0)) >= self.min_vol_usd and int(m.get("max_leverage", 0)) >= 3

    async def evaluate_and_trade(
        self,
        live_matrix: Dict[str, Dict[str, Any]],
        macro_regime: Dict[str, Any],
        kill_switch_tripped: bool = False,
        now: Optional[float] = None,
    ) -> List[FuturesBracketTicket]:
        if not self.enabled or kill_switch_tripped:
            return []

        ts = now or time.time()
        active = list(self.bracket_manager.active_tickets.values())
        if len(active) >= self.max_concurrent:
            return []

        active_syms = {t.symbol for t in active}
        long_cnt = sum(1 for t in active if t.side == "LONG")
        short_cnt = sum(1 for t in active if t.side == "SHORT")

        regime = macro_regime.get("regime", "CHOP_RANGE")
        bias = macro_regime.get("bias", "NEUTRAL")
        reg_mult = float(macro_regime.get("size_mult", 0.75))

        opened: List[FuturesBracketTicket] = []

        # Sort candidates by strongest absolute alpha / breakout velocity
        candidates = sorted(
            live_matrix.values(),
            key=lambda m: max(abs(float(m.get("alpha_z", 0.0))), abs(float(m.get("z_30s", 0.0))) * 0.5),
            reverse=True,
        )

        for m in candidates:
            if len(active) + len(opened) >= self.max_concurrent:
                break
            sym = m.get("symbol", "")
            if not sym or sym in active_syms:
                continue
            if ts < self._sl_cooldown_until.get(sym, 0.0):
                continue
            if not self.is_tradable(m):
                continue

            px = float(m.get("hl_mid", 0.0))
            alpha_z = float(m.get("alpha_z", 0.0))
            signal = m.get("signal", "FLAT")
            z_30s = float(m.get("z_30s", 0.0))
            is_massive = bool(m.get("is_massive_move", False))

            chosen_side: Optional[str] = None
            size_scale = reg_mult
            tp_pct = 0.75
            sl_pct = 0.45
            entry_reason = ""

            if is_massive:
                # Massive-Move Breakout Override: catches huge moves even during CHOP_RANGE
                chosen_side = "LONG" if z_30s > 0 else "SHORT"
                size_scale = min(reg_mult, 0.65)
                tp_pct = 1.10
                sl_pct = 0.50
                entry_reason = f"MASSIVE_MOVE_OVERRIDE (z30={z_30s:+.1f})"
            elif signal in ("LONG", "SHORT"):
                if bias == signal:
                    chosen_side = signal
                    entry_reason = f"REGIME_ALIGNED ({regime}, alphaZ={alpha_z:+.2f})"
                elif regime == "CHOP_RANGE" and abs(alpha_z) >= 0.75:
                    chosen_side = signal
                    size_scale = 0.60
                    tp_pct = 0.55
                    sl_pct = 0.35
                    entry_reason = f"CHOP_HIGH_CONVICTION (alphaZ={alpha_z:+.2f})"

            if not chosen_side:
                continue
            if chosen_side == "LONG" and long_cnt >= self.max_same_dir:
                continue
            if chosen_side == "SHORT" and short_cnt >= self.max_same_dir:
                continue

            notional = round(max(25.0, self.base_notional_usd * size_scale), 2)
            lev = min(3, int(m.get("max_leverage", 3)))
            tick_sz = float(m.get("tick_size", 0.01))
            sz_dec = int(m.get("sz_decimals", 2))

            ticket = calculate_futures_bracket_ticket(
                symbol=sym,
                side=chosen_side,
                entry_price=px,
                notional_usd=notional,
                leverage=lev,
                tick_size=tick_sz,
                sz_decimals=sz_dec,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                dry_run=self.dry_run,
            )
            ticket.logs.append(f"[AUTO] {entry_reason}")
            res = await self.bracket_manager.execute_one_click_entry(ticket)
            if res.status == "ACTIVE":
                opened.append(res)
                active_syms.add(sym)
                if chosen_side == "LONG":
                    long_cnt += 1
                else:
                    short_cnt += 1
                logger.info(f"[AutoTrader OPEN] {res.side} {res.filled_size} {sym} @ {res.entry_price} ({entry_reason})")

        return opened
