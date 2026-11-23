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


def classify_macro_regime(
    btc_metrics: Optional[Dict[str, float]],
    eth_metrics: Optional[Dict[str, float]],
    btc_base_vol: float = 220.0,
    eth_base_vol: float = 12.0,
) -> Dict[str, object]:
    """
    Classify the overall crypto market regime using BTC & ETH as the macro thermometer.
    Returns {regime, bias, size_mult, vol_ratio, avg_mom_z, avg_tfi}.
    """
    samples = [m for m in (btc_metrics, eth_metrics) if m and m.get("hl_mid", 0) > 0]
    if not samples:
        return {"regime": "CHOP_RANGE", "bias": "NEUTRAL", "size_mult": 0.75, "vol_ratio": 1.0, "avg_mom_z": 0.0, "avg_tfi": 0.0}

    avg_mom = sum(float(m.get("momentum_z", 0.0)) for m in samples) / len(samples)
    avg_tfi = sum(float(m.get("spot_tfi", 0.0)) for m in samples) / len(samples)
    avg_alpha = sum(float(m.get("alpha_z", 0.0)) for m in samples) / len(samples)

    vol_ratios = []
    if btc_metrics and btc_metrics.get("eff_vol_15m", 0) > 0:
        vol_ratios.append(float(btc_metrics["eff_vol_15m"]) / max(1e-6, btc_base_vol))
    if eth_metrics and eth_metrics.get("eff_vol_15m", 0) > 0:
        vol_ratios.append(float(eth_metrics["eff_vol_15m"]) / max(1e-6, eth_base_vol))
    vol_ratio = sum(vol_ratios) / len(vol_ratios) if vol_ratios else 1.0

    if vol_ratio >= 1.8:
        return {
            "regime": "VOL_SHOCK",
            "bias": "LONG" if avg_alpha > 0.35 else ("SHORT" if avg_alpha < -0.35 else "NEUTRAL"),
            "size_mult": 0.50,
            "vol_ratio": round(vol_ratio, 2),
            "avg_mom_z": round(avg_mom, 2),
            "avg_tfi": round(avg_tfi, 3),
        }
    if (avg_mom >= 0.45 and avg_tfi >= 0.08) or avg_alpha >= 0.45:
        return {
            "regime": "RISK_ON_BULL",
            "bias": "LONG",
            "size_mult": 1.0,
            "vol_ratio": round(vol_ratio, 2),
            "avg_mom_z": round(avg_mom, 2),
            "avg_tfi": round(avg_tfi, 3),
        }
    if (avg_mom <= -0.45 and avg_tfi <= -0.08) or avg_alpha <= -0.45:
        return {
            "regime": "RISK_OFF_BEAR",
            "bias": "SHORT",
            "size_mult": 1.0,
            "vol_ratio": round(vol_ratio, 2),
            "avg_mom_z": round(avg_mom, 2),
            "avg_tfi": round(avg_tfi, 3),
        }
    return {
        "regime": "CHOP_RANGE",
        "bias": "NEUTRAL",
        "size_mult": 0.75,
        "vol_ratio": round(vol_ratio, 2),
        "avg_mom_z": round(avg_mom, 2),
        "avg_tfi": round(avg_tfi, 3),
    }


def compute_breakout_velocity(
    chart_pts: List[List[float]],
    now: float,
    eff_vol_15m: float,
) -> Tuple[float, float, bool]:
    """
    Detect massive idiosyncratic moves independent of macro regime.
    Returns (z_30s, z_3m, is_massive_move).
    """
    if not chart_pts or len(chart_pts) < 4 or eff_vol_15m <= 0:
        return 0.0, 0.0, False

    cur_px = float(chart_pts[-1][1])
    if cur_px <= 0:
        return 0.0, 0.0, False

    px_30s = None
    px_3m = None
    for pt in chart_pts:
        ts, px = float(pt[0]), float(pt[1])
        if px <= 0:
            continue
        if px_30s is None and ts >= (now - 35.0):
            px_30s = px
        if px_3m is None and ts >= (now - 185.0):
            px_3m = px

    vol_30s = max(1e-9, eff_vol_15m * math.sqrt(30.0 / 900.0))
    vol_3m = max(1e-9, eff_vol_15m * math.sqrt(180.0 / 900.0))

    z_30s = ((cur_px - px_30s) / vol_30s) if px_30s else 0.0
    z_3m = ((cur_px - px_3m) / vol_3m) if px_3m else 0.0

    is_massive = (abs(z_30s) >= 2.2) and (abs(z_3m) >= 1.5) and ((z_30s * z_3m) > 0)
    return round(z_30s, 2), round(z_3m, 2), is_massive
