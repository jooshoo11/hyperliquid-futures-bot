"""Unit and integration tests for Hyperliquid Perpetual Futures Bot."""

import pytest
from starlette.testclient import TestClient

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
    validate_futures_bracket_ticket,
)
from core.database import FuturesDatabase


def test_alpha_engine_staleness_and_hysteresis():
    # Stale HL feed gates out HL OFI/basis, leaving only spot alpha
    z_stale = compute_futures_alpha_z(
        basis_imp_bps=8.0, ofi_z=2.5, is_hl_fresh=False, spot_tfi=0.0, book_imb=0.0, momentum_z=0.0
    )
    assert z_stale == 0.0

    # Fresh HL + Spot alignment produces strong LONG bias
    z_fresh = compute_futures_alpha_z(
        basis_imp_bps=5.0, ofi_z=2.0, is_hl_fresh=True, spot_tfi=0.6, book_imb=0.4, momentum_z=0.8
    )
    assert z_fresh > 0.5

    # Hysteresis prevents flicker near 0.45 entry threshold
    h = FuturesSignalHysteresis(entry_z=0.45, hysteresis_band=0.12)
    assert h.update("BTC", 0.50) == "LONG"
    assert h.update("BTC", 0.38) == "LONG"  # stays LONG above 0.33
    assert h.update("BTC", 0.25) == "FLAT"


def test_microstructure_clean_vol():
    ticks = [(1000.0 + i, 60000.0 + ((-1) ** i) * 5.0) for i in range(30)]
    eff, _ = compute_microstructure_clean_vol(ticks, base_vol=220.0, bucket_seconds=3.0)
    assert 220.0 * 0.6 <= eff <= 220.0 * 2.2


def test_long_and_short_bracket_validation_and_oco(tmp_path):
    db = FuturesDatabase(db_path=str(tmp_path / "test_hl.db"))
    mgr = FuturesBracketOrderManager(dry_run=True, db=db)

    # Valid LONG
    t_long = calculate_futures_bracket_ticket(
        symbol="BTC", side="LONG", entry_price=60000.0, notional_usd=300.0, leverage=3,
        tick_size=1.0, sz_decimals=5, tp_pct=1.0, sl_pct=0.5, dry_run=True
    )
    ok, _ = validate_futures_bracket_ticket(t_long)
    assert ok is True
    assert t_long.sl_price == 59700.0
    assert t_long.tp_price == 60600.0

    # Invalid inverted SHORT (tp > entry)
    t_bad = calculate_futures_bracket_ticket(
        symbol="ETH", side="SHORT", entry_price=2000.0, notional_usd=200.0,
        tick_size=0.1, sz_decimals=4, tp_price=2050.0, sl_price=1950.0, dry_run=True
    )
    ok_bad, _ = validate_futures_bracket_ticket(t_bad)
    assert ok_bad is False


@pytest.mark.asyncio
async def test_bracket_oco_tp_sl_and_flatten(tmp_path):
    db = FuturesDatabase(db_path=str(tmp_path / "test_oco.db"))
    mgr = FuturesBracketOrderManager(dry_run=True, db=db)

    # Arm SHORT and trigger TP
    t_short = calculate_futures_bracket_ticket(
        symbol="ETH", side="SHORT", entry_price=2000.0, notional_usd=200.0, leverage=3,
        tick_size=0.1, sz_decimals=4, tp_pct=1.0, sl_pct=0.5, dry_run=True
    )
    await mgr.execute_one_click_entry(t_short)
    assert t_short.status == "ACTIVE"

    evs = mgr.on_tick("ETH", mid_price=1979.0)
    assert len(evs) == 1
    assert evs[0]["status"] == "CLOSED_TP"
    assert evs[0]["pnl_usd"] > 0
    assert len(mgr.active_tickets) == 0

    stats = db.get_summary_stats(initial_balance=1000.0)
    assert stats["total_trades"] == 1
    assert stats["wins"] == 1


def test_fastapi_endpoints():
    from app import app, live_matrix
    live_matrix["BTC"] = {"symbol": "BTC", "hl_mid": 61000.0}
    client = TestClient(app)

    r_h = client.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["service"] == "hyperliquid-futures-bot"

    r_buy = client.post("/api/trade/bracket", json={"symbol": "BTC", "side": "LONG", "notional_usd": 150, "leverage": 3})
    assert r_buy.status_code == 200
    tid = r_buy.json()["ticket"]["ticket_id"]

    r_flat = client.post("/api/trade/bracket/cancel", json={"ticket_id": tid})
    assert r_flat.status_code == 200


@pytest.mark.asyncio
async def test_macro_regime_and_massive_move_override(tmp_path):
    # 1. Macro Regime classification
    bull = classify_macro_regime(
        {"hl_mid": 60000, "momentum_z": 0.8, "spot_tfi": 0.25, "alpha_z": 0.6, "eff_vol_15m": 220},
        {"hl_mid": 1800, "momentum_z": 0.6, "spot_tfi": 0.20, "alpha_z": 0.5, "eff_vol_15m": 12},
    )
    assert bull["regime"] == "RISK_ON_BULL"
    assert bull["bias"] == "LONG"

    bear = classify_macro_regime(
        {"hl_mid": 60000, "momentum_z": -0.7, "spot_tfi": -0.25, "alpha_z": -0.6, "eff_vol_15m": 220},
        {"hl_mid": 1800, "momentum_z": -0.6, "spot_tfi": -0.15, "alpha_z": -0.5, "eff_vol_15m": 12},
    )
    assert bear["regime"] == "RISK_OFF_BEAR"
    assert bear["bias"] == "SHORT"

    shock = classify_macro_regime(
        {"hl_mid": 60000, "momentum_z": 0.1, "spot_tfi": 0.0, "alpha_z": 0.0, "eff_vol_15m": 450},
        {"hl_mid": 1800, "momentum_z": 0.1, "spot_tfi": 0.0, "alpha_z": 0.0, "eff_vol_15m": 25},
    )
    assert shock["regime"] == "VOL_SHOCK"
    assert shock["size_mult"] == 0.5

    # 2. Breakout velocity detection
    now = 1000.0
    pts = [[now - 180, 10.0, 0.0], [now - 90, 10.02, 0.0], [now - 30, 10.05, 0.0], [now, 10.35, 0.0]]
    z30, z3m, is_massive = compute_breakout_velocity(pts, now=now, eff_vol_15m=0.20)
    assert z30 >= 2.2
    assert z3m >= 1.5
    assert is_massive is True

    # 3. AutoFuturesTrader: CHOP_RANGE blocks weak alt, allows massive-move override, filters illiquid <$5M
    db = FuturesDatabase(db_path=str(tmp_path / "auto.db"))
    mgr = FuturesBracketOrderManager(dry_run=True, db=db)
    auto = AutoFuturesTrader(bracket_manager=mgr, enabled=True, min_vol_usd=5_000_000.0, dry_run=True)

    chop = {"regime": "CHOP_RANGE", "bias": "NEUTRAL", "size_mult": 0.75}
    matrix = {
        "ILLIQ": {"symbol": "ILLIQ", "hl_mid": 1.0, "day_vol_usd": 600_000, "max_leverage": 5, "z_30s": 3.5, "is_massive_move": True, "alpha_z": 0.9, "signal": "LONG"},
        "JUP": {"symbol": "JUP", "hl_mid": 0.25, "day_vol_usd": 12_000_000, "max_leverage": 10, "z_30s": -3.1, "is_massive_move": True, "alpha_z": -0.6, "signal": "SHORT", "tick_size": 0.00001, "sz_decimals": 0},
    }
    opened = await auto.evaluate_and_trade(matrix, chop, now=now)
    assert len(opened) == 1
    assert opened[0].symbol == "JUP"
    assert opened[0].side == "SHORT"
