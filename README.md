# Hyperliquid Perpetual Futures Bot

Low-latency perpetual futures trading terminal and multi-factor alpha engine for **Hyperliquid** (`BTC-USD`, `ETH-USD`), built with US-accessible spot & order-flow feeds.

## Features
- **Hyperliquid WebSocket Engine**: Sub-second `allMids`, 5-level `l2Book` OFI (`OFI_Z`), and live top-of-book quotes.
- **US-Accessible Spot Composite**: Coinbase + Kraken + Bitstamp WebSockets with Spot Aggressive Trade Flow Imbalance (`spot_tfi`), Coinbase L1 book skew, and Perp-vs-Spot Basis impulse.
- **One-Click LONG / SHORT Brackets (Auto TP / SL + OCO)**: Deterministic tick/size rounding, strict invariant validation, partial-fill scaling, and OCO exit watcher.
- **Pro Web Terminal**: 4 Hz WebSocket streaming, `SPLIT | BTC | ETH` Focus Mode, and live 10M Rolling Trajectory + 5M Forecast Cone charts.
- **Safety First**: `DRY_RUN=true` by default with an emergency Kill-Switch (`KILL` file + API trip/reset).

## Quick Start
```bash
# Run unit & API tests
pytest -v

# Start server (default port 8089, DRY_RUN=true)
python3 -m uvicorn app:app --host 0.0.0.0 --port 8089
```
Open `http://localhost:8089/terminal`.
