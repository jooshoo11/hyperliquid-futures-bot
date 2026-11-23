"""
core/hl_executor.py — Hyperliquid Perpetual Futures Execution & Account Client.

Safety:
- DRY_RUN=True by default (simulates fills cleanly without touching live funds).
- Uses `hyperliquid-python-sdk` + `eth_account` for EIP-712 signed order execution
  when `DRY_RUN=False` and `HL_PRIVATE_KEY` is configured.
"""

import logging
import os
import time
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger("HLExecutor")

HL_MAINNET_API = "https://api.hyperliquid.xyz"
HL_TESTNET_API = "https://api.hyperliquid-testnet.xyz"


class HyperliquidExecutor:
    def __init__(
        self,
        dry_run: bool = True,
        mainnet: bool = True,
        account_address: Optional[str] = None,
        private_key: Optional[str] = None,
    ):
        self.dry_run = dry_run
        self.base_url = HL_MAINNET_API if mainnet else HL_TESTNET_API
        self.account_address = account_address or os.getenv("HL_ACCOUNT_ADDRESS", "")
        self.private_key = private_key or os.getenv("HL_PRIVATE_KEY", "")
        self._exchange = None
        self._info = None

        if not self.dry_run and self.private_key:
            self._init_live_sdk()
        else:
            logger.info("[HLExecutor] Initialized in DRY_RUN=%s mode", self.dry_run)

    def _init_live_sdk(self):
        try:
            from eth_account import Account
            from hyperliquid.exchange import Exchange
            from hyperliquid.info import Info

            wallet = Account.from_key(self.private_key)
            addr = self.account_address or wallet.address
            self.account_address = addr
            self._info = Info(self.base_url, skip_ws=True)
            self._exchange = Exchange(wallet, self.base_url, account_address=addr)
            logger.info(f"[HLExecutor] Live Hyperliquid SDK armed for {addr[:8]}...")
        except Exception as e:
            logger.error(f"[HLExecutor] Failed to init live SDK, forcing DRY_RUN=True: {e}")
            self.dry_run = True

    @property
    def is_live_armed(self) -> bool:
        return (not self.dry_run) and (self._exchange is not None)

    async def fetch_account_summary(self, client: httpx.AsyncClient) -> Optional[Dict[str, Any]]:
        if not self.account_address:
            return None
        try:
            r = await client.post(
                f"{self.base_url}/info",
                json={"type": "clearinghouseState", "user": self.account_address},
                timeout=3.0,
            )
            if r.status_code == 200:
                return r.json()
        except Exception as e:
            logger.debug(f"[HLExecutor] clearinghouseState error: {e}")
        return None

    async def update_leverage(self, symbol: str, leverage: int, is_cross: bool = True) -> Dict[str, Any]:
        if self.dry_run or not self._exchange:
            return {"status": "dry_run", "symbol": symbol, "leverage": leverage}
        try:
            res = self._exchange.update_leverage(leverage, symbol, is_cross=is_cross)
            return {"status": "ok", "response": res}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def place_market_order(
        self,
        symbol: str,
        is_buy: bool,
        size: float,
        limit_px: float,
        reduce_only: bool = False,
        client_order_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute an IOC limit order (acts as slippage-bounded market order on Hyperliquid).
        """
        if self.dry_run or not self._exchange:
            oid = client_order_id or f"sim_{symbol}_{int(time.time() * 1000)}"
            return {
                "status": "filled",
                "order_id": oid,
                "filled_size": float(size),
                "avg_px": float(limit_px),
                "dry_run": True,
            }

        try:
            # Apply 0.15% IOC slippage buffer for marketability
            slip_px = limit_px * (1.0015 if is_buy else 0.9985)
            res = self._exchange.order(
                symbol,
                is_buy,
                size,
                slip_px,
                {"limit": {"tif": "Ioc"}},
                reduce_only=reduce_only,
            )
            statuses = (res or {}).get("response", {}).get("data", {}).get("statuses", [])
            if statuses and "filled" in statuses[0]:
                fill = statuses[0]["filled"]
                return {
                    "status": "filled",
                    "order_id": str(fill.get("oid", "")),
                    "filled_size": float(fill.get("totalSz", size)),
                    "avg_px": float(fill.get("avgPx", limit_px)),
                    "dry_run": False,
                }
            return {"status": "rejected", "error": str(statuses or res), "filled_size": 0.0}
        except Exception as e:
            logger.error(f"[HLExecutor] Order error: {e}")
            return {"status": "error", "error": str(e), "filled_size": 0.0}
