# Oteador

[![CI](https://github.com/CuevazaArt/Oteador/actions/workflows/ci.yml/badge.svg)](https://github.com/CuevazaArt/Oteador/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
![Typer](https://img.shields.io/badge/CLI-Typer-009688)
![Polars](https://img.shields.io/badge/data-Polars%20%2B%20Parquet-CD792C)
![Status](https://img.shields.io/badge/status-pre--alpha%20research%20tool-orange)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Histogram supervisor for adaptive trading research on Binance Spot.**

🇪🇸 **Resumen:** herramienta de investigación en Python que caracteriza cómo oscila el precio de un símbolo de Binance (espectro de potencia e histograma de `(close − MA) / MA`) a partir de datos históricos públicos. Pre-alpha; no envía órdenes.

## What it is

`oteador` is designed to run one *scout* process per exchange symbol. Today the scout characterizes the empirical distribution of `(close − MA) / MA` over historical data (bulk-downloaded from [data.binance.vision](https://data.binance.vision)) and identifies the symbol's oscillation regime. The long-term idea is to use the live percentiles of that distribution as entry and exit thresholds for a mean-reversion strategy, which is **planned, not implemented**.

## Project status

**Pre-alpha, research tool.** It only reads public historical data; it does not place orders or use API keys. What works today:

- ✅ Installable package skeleton (`src/oteador`, `pip install -e .`).
- ✅ Bulk Binance Vision downloader (monthly klines) with cache and SHA-256 verification.
- ✅ Simple moving average and `close − MA` residual.
- ✅ Spectral characterizer (Welch PSD) with dominant period and top-k modes.
- ✅ Offline ratio histogram: mean, std, skew, kurtosis and percentiles.
- ✅ CLI: `oteador characterize SYMBOL`.
- ✅ GitHub Actions CI: `ruff`, `ruff format`, `mypy --strict` and `pytest` on Python 3.11 and 3.12.

Planned next:

- 🔜 Regime detector (Hurst / ADX) to tell oscillation from trend.
- 🔜 Optuna sweep over `(timeframe, ma_window)` with walk-forward validation.
- 🔜 Binance WebSocket client and online histogram estimator (t-digest).
- 🔜 Execution state machine (`FLAT → BUY_PENDING → LONG → SELL_PENDING → FLAT`), limit-then-market policy, risk layer and paper trading on testnet.

## Tech stack

Python 3.11+ · Typer (CLI) · Polars · NumPy · SciPy (Welch PSD) · Parquet output · pytest · ruff · mypy (strict) · GitHub Actions.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
# source .venv/bin/activate      # Linux/macOS

pip install -e ".[dev]"

# Characterize 3 months of BTCUSDT at 1m with MA(6): downloads, reports and writes a parquet file
oteador characterize BTCUSDT --interval 1m --months 3 --ma 6
```

Typical output (Spanish labels, as printed by the tool):

```
=== BTCUSDT @ 1m (3 meses) ===
Velas analizadas: 128,160
Ventana MA:       6

Espectro del residuo (close - MA):
  periodo dominante: 10240.0s (≈ 170.7 velas)
  fracción de potencia del modo dominante: 0.90%
  ...

Histograma del ratio (close - MA) / MA:
  n=128,155  media=-0.000000  std=0.000935
  skew=+0.445  kurtosis_excess=+16.497
  percentiles:
    p  1.0 = -0.002723
    p  5.0 = -0.001363
    ...
    p 95.0 = +0.001333
    p 99.0 = +0.002716
```

The output parquet (`data/characterization/<SYMBOL>-<interval>-ma<window>.parquet`) contains OHLCV plus `sma_<window>`, `residual` and `ratio` for further analysis. The figures above are descriptive statistics of historical prices, not a trading result.

## Development

```bash
pytest
ruff check src tests
ruff format --check src tests
mypy src
```

Layout:

```
src/oteador/
├── cli.py                          # Typer CLI: version, characterize
├── data/vision.py                  # Binance Vision downloader
├── features/
│   ├── moving_average.py           # sma, residual, price_ma_ratio
│   └── histogram.py                # RatioHistogram (offline percentiles)
└── studies/
    ├── spectral.py                 # Welch PSD, dominant period, top-k modes
    └── characterization.py         # Orchestration + report
```

## License

MIT.
