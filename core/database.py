"""
core/database.py — WAL-mode SQLite Audit & Trade Store for Hyperliquid Futures Bot.
"""

import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional


class FuturesDatabase:
    def __init__(self, db_path: str = "hl_bot.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self):
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticket_id TEXT UNIQUE,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        leverage INTEGER DEFAULT 3,
                        size REAL NOT NULL,
                        notional_usd REAL NOT NULL,
                        entry_price REAL NOT NULL,
                        exit_price REAL,
                        tp_price REAL,
                        sl_price REAL,
                        pnl_usd REAL DEFAULT 0.0,
                        roe_pct REAL DEFAULT 0.0,
                        fee_usd REAL DEFAULT 0.0,
                        exit_reason TEXT,
                        alpha_z REAL DEFAULT 0.0,
                        spot_tfi REAL DEFAULT 0.0,
                        ofi_z REAL DEFAULT 0.0,
                        basis_bps REAL DEFAULT 0.0,
                        status TEXT NOT NULL,
                        dry_run INTEGER DEFAULT 1,
                        created_at REAL NOT NULL,
                        closed_at REAL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status)")
                conn.commit()
            finally:
                conn.close()

    def record_trade(self, trade: Dict[str, Any]):
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO trades (
                        ticket_id, symbol, side, leverage, size, notional_usd,
                        entry_price, exit_price, tp_price, sl_price,
                        pnl_usd, roe_pct, fee_usd, exit_reason,
                        alpha_z, spot_tfi, ofi_z, basis_bps,
                        status, dry_run, created_at, closed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trade.get("ticket_id"),
                        trade.get("symbol"),
                        trade.get("side"),
                        int(trade.get("leverage", 3)),
                        float(trade.get("size", 0.0)),
                        float(trade.get("notional_usd", 0.0)),
                        float(trade.get("entry_price", 0.0)),
                        trade.get("exit_price"),
                        trade.get("tp_price"),
                        trade.get("sl_price"),
                        float(trade.get("pnl_usd", 0.0)),
                        float(trade.get("roe_pct", 0.0)),
                        float(trade.get("fee_usd", 0.0)),
                        trade.get("exit_reason"),
                        float(trade.get("alpha_z", 0.0)),
                        float(trade.get("spot_tfi", 0.0)),
                        float(trade.get("ofi_z", 0.0)),
                        float(trade.get("basis_bps", 0.0)),
                        trade.get("status", "CLOSED"),
                        1 if trade.get("dry_run", True) else 0,
                        float(trade.get("created_at", time.time())),
                        trade.get("closed_at"),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def get_recent_trades(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM trades ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_summary_stats(self, initial_balance: float = 1000.0) -> Dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT symbol, pnl_usd, notional_usd FROM trades WHERE status='CLOSED'"
                ).fetchall()
                total_trades = len(rows)
                wins = sum(1 for r in rows if (r["pnl_usd"] or 0.0) > 0)
                total_pnl = sum(float(r["pnl_usd"] or 0.0) for r in rows)
                total_vol = sum(float(r["notional_usd"] or 0.0) for r in rows)
                wr = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
                return {
                    "initial_balance": round(initial_balance, 2),
                    "total_equity": round(initial_balance + total_pnl, 2),
                    "total_pnl": round(total_pnl, 2),
                    "total_return_pct": round((total_pnl / max(1e-6, initial_balance)) * 100.0, 2),
                    "total_trades": total_trades,
                    "wins": wins,
                    "losses": total_trades - wins,
                    "win_rate_pct": round(wr, 1),
                    "total_volume_usd": round(total_vol, 2),
                }
            finally:
                conn.close()
