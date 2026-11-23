"""
core/alpha_engine.py — Multi-Factor Perpetual Futures Alpha & Volatility Engine.

Combines:
  1. Microstructure-cleaned realized volatility (3s sub-sampled EWMA blended with base vol)
  2. Hyperliquid 5-level L2 OFI + Perp-vs-Spot Basis Lead-Lag Impulse (gated on feed freshness)
  3. US Spot Aggressive Trade Flow Imbalance (Coinbase + Kraken + Bitstamp)
  4. Coinbase L1 Top-of-Book Skew & Multi-Horizon Momentum Z
  5. Signal Hysteresis (LONG / SHORT / FLAT) to eliminate boundary flickering
"""

import math
from typing import Dict, List, Optional, Tuple


def compute_microstructure_clean_vol(
    tick_history: List[Tuple[float, float]],
    base_vol: float,
    bucket_seconds: float = 3.0,
    clamp_min_mult: float = 0.6,
    clamp_max_mult: float = 2.2,
    ewma_alpha: float = 0.25,
) -> Tuple[float, float]:
    """
    Sub-sample 1s ticks into `bucket_seconds` buckets to remove bid-ask bounce
    and compute EWMA 15m-scaled dollar volatility blended with `base_vol`.
    Returns (eff_vol_15m, realized_15m).
    """
    base_v = max(1e-6, float(base_vol))
    if not tick_history or len(tick_history) < 4:
        return base_v, base_v

    buckets: List[Tuple[float, float]] = []
    cur_bucket_idx = int(tick_history[0][0] // bucket_seconds)
    cur_last = tick_history[0]
    for ts, px in tick_history:
        if px <= 0:
            continue
        b_idx = int(ts // bucket_seconds)
        if b_idx != cur_bucket_idx:
            buckets.append(cur_last)
            cur_bucket_idx = b_idx
        cur_last = (ts, px)
    buckets.append(cur_last)

    if len(buckets) < 3:
        return base_v, base_v

    ewma_var_per_sec = None
    for i in range(1, len(buckets)):
        dt = max(1.0, buckets[i][0] - buckets[i - 1][0])
        dp = buckets[i][1] - buckets[i - 1][1]
        var_1s = (dp * dp) / dt
        if ewma_var_per_sec is None:
            ewma_var_per_sec = var_1s
        else:
            ewma_var_per_sec = ewma_alpha * var_1s + (1.0 - ewma_alpha) * ewma_var_per_sec

    if ewma_var_per_sec is None or ewma_var_per_sec <= 0:
        return base_v, base_v

    realized_15m = math.sqrt(ewma_var_per_sec * 900.0)
    blended = 0.55 * realized_15m + 0.45 * base_v
    eff_vol = max(base_v * clamp_min_mult, min(base_v * clamp_max_mult, blended))
    return round(eff_vol, 4), round(realized_15m, 4)


def compute_futures_alpha_z(
    basis_imp_bps: float,
    ofi_z: float,
    is_hl_fresh: bool,
    spot_tfi: float = 0.0,
    book_imb: float = 0.0,
    momentum_z: float = 0.0,
    basis_scale: float = 0.04,
    ofi_scale: float = 0.12,
    spot_tfi_scale: float = 0.35,
    book_imb_scale: float = 0.15,
    momentum_scale: float = 0.30,
    max_z: float = 1.5,
) -> float:
    """
    Compute composite directional Alpha Z-score for Hyperliquid futures.
    Positive => bullish (LONG bias), Negative => bearish (SHORT bias).
    """
    hl_component = (
        max(-10.0, min(10.0, basis_imp_bps)) * basis_scale
        + max(-3.0, min(3.0, ofi_z)) * ofi_scale
    ) if is_hl_fresh else 0.0

    spot_component = (
        max(-1.0, min(1.0, spot_tfi)) * spot_tfi_scale
        + max(-1.0, min(1.0, book_imb)) * book_imb_scale
        + max(-1.5, min(1.5, momentum_z)) * momentum_scale
    )
    raw = hl_component + spot_component
    return round(max(-max_z, min(max_z, raw)), 4)


class FuturesSignalHysteresis:
    """
    Prevents 1-second signal flickering between LONG / SHORT / FLAT around threshold.
    """

    def __init__(self, entry_z: float = 0.45, hysteresis_band: float = 0.12):
        self.entry_z = float(entry_z)
        self.hysteresis_band = float(hysteresis_band)
        self._state: Dict[str, str] = {}

    def update(self, symbol: str, alpha_z: float) -> str:
        s = symbol.upper()
        prev = self._state.get(s, "FLAT")
        exit_z = max(0.05, self.entry_z - self.hysteresis_band)

        if prev == "LONG":
            if alpha_z <= -self.entry_z:
                nxt = "SHORT"
            elif alpha_z < exit_z:
                nxt = "FLAT"
            else:
                nxt = "LONG"
        elif prev == "SHORT":
            if alpha_z >= self.entry_z:
                nxt = "LONG"
            elif alpha_z > -exit_z:
                nxt = "FLAT"
            else:
                nxt = "SHORT"
        else:
            if alpha_z >= self.entry_z:
                nxt = "LONG"
            elif alpha_z <= -self.entry_z:
                nxt = "SHORT"
            else:
                nxt = "FLAT"

        self._state[s] = nxt
        return nxt

    def get_state(self, symbol: str) -> str:
        return self._state.get(symbol.upper(), "FLAT")
