"""Unit and integration tests for Hyperliquid Perpetual Futures Bot."""

import pytest
from starlette.testclient import TestClient

from core.alpha_engine import (
    FuturesSignalHysteresis,
    compute_futures_alpha_z,
    compute_microstructure_clean_vol,
)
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
