# Oteador

[![CI](https://github.com/CuevazaArt/Oteador/actions/workflows/ci.yml/badge.svg)](https://github.com/CuevazaArt/Oteador/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **English summary.** Oteador is a research toolkit (Python, CLI) that downloads public
> Binance Spot monthly klines, characterizes a symbol (spectral analysis, Hurst-exponent regime
> detection, distribution of the price-to-moving-average ratio) and backtests two long-only
> strategies with Optuna + walk-forward cross-validation. It is offline and read-only: it only
> downloads public historical data and never touches an exchange account. Status: pre-alpha;
> the real-time supervisor is on the roadmap, not implemented.

Toolkit de investigación para estudiar el comportamiento de un símbolo de Binance Spot
**antes** de arriesgar capital: lo caracteriza con estadística y análisis espectral, y evalúa
estrategias con validación walk-forward para no engañarse con un backtest optimista.

> **Alcance.** Todo es offline: solo descarga datos históricos públicos
> ([data.binance.vision](https://data.binance.vision)). No usa claves de API, no abre
> conexiones a cuentas y no opera. Esto no es una recomendación de inversión.

## Qué problema resuelve

Elegir una media móvil o un umbral "a ojo" para un par de trading casi siempre termina en
sobreajuste. Oteador responde primero a preguntas previas:

1. ¿Cómo se distribuye la desviación del precio respecto a su media móvil en este símbolo?
2. ¿Oscila con un periodo dominante o tiende? (espectro de potencia + exponente de Hurst)
3. Si pruebo una estrategia, ¿sobrevive fuera de muestra, con comisiones, en varios tramos
   consecutivos del tiempo?

## Funcionalidades (verificadas en el código)

- **Descarga bulk con caché** de klines mensuales desde Binance Vision, con verificación
  SHA-256 contra el archivo `.CHECKSUM` y soporte para CSV con y sin cabecera
  (`src/oteador/data/vision.py`).
- **Caracterización** (`oteador characterize`): ratio `(close − MA) / MA`, histograma
  (media, desviación, asimetría, curtosis, percentiles), PSD por método de Welch con periodo
  dominante y top‑k modos, régimen por exponente de Hurst (R/S) y reporte sobre velas
  Heikin‑Ashi y cruce de medias sobre `HA_Open`. Guarda un Parquet con OHLCV + indicadores.
- **Estrategia 1 — reversión por percentiles** (`oteador study`): entrada long cuando el
  ratio cae bajo un percentil rodante, salida por percentil alto con ganancia neta mínima o
  por tiempo máximo.
- **Estrategia 2 — Heikin‑Ashi cross** (`oteador ha-study`): seguimiento de tendencia por
  cruce de dos medias móviles sobre `HA_Open`, con holding mínimo para evitar *whipsaws*.
- **Optimización con Optuna** (semilla fija, almacenamiento opcional en SQLite) y
  **walk‑forward CV**: el score es el Sharpe medio fuera de muestra entre folds, con
  penalización dura a configuraciones con pocos trades.
- Backtester propio en NumPy con comisiones por lado, métricas (Sharpe anualizado, max
  drawdown, win rate, trades forzados) y validación estricta de parámetros.

## Arquitectura

```mermaid
flowchart LR
    BV[("data.binance.vision<br/>klines mensuales")] --> DL["data/vision.py<br/>VisionDownloader<br/>caché + SHA-256"]
    DL --> DF[("DataFrame polars<br/>OHLCV")]
    DF --> FE["features/<br/>moving_average · histogram · heikin_ashi"]
    FE --> CH["studies/characterization.py<br/>spectral (Welch) · regime (Hurst)"]
    CH --> CLI1["CLI: characterize"]
    DF --> BT["backtest.py<br/>reversión por percentiles"]
    DF --> HA["strategies/ha_cross.py<br/>cruce de MAs sobre HA_Open"]
    FE -. "heikin_ashi" .-> HA
    BT --> ST1["studies/optuna_study.py<br/>Optuna + walk-forward"]
    HA --> ST2["studies/ha_cross_study.py<br/>Optuna + walk-forward"]
    ST1 --> CLI2["CLI: study"]
    ST2 --> CLI3["CLI: ha-study"]
    BT -. "compute_metrics" .-> HA
```

## Stack

Python 3.11+ · [polars](https://pola.rs) · NumPy · SciPy · [Optuna](https://optuna.org) ·
httpx · structlog · [Typer](https://typer.tiangolo.com) · hatchling ·
pytest · ruff · mypy (`--strict`).

## Instalación y uso

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Caracterizar 3 meses de BTCUSDT en 1m con MA(6) (descarga + reporte + Parquet)
oteador characterize BTCUSDT --interval 1m --months 3 --ma 6

# Optuna walk-forward sobre la reversión por percentiles
oteador study BTCUSDT --interval 1m --months 6 --n-trials 50 --n-folds 5

# Optuna walk-forward sobre el cruce Heikin-Ashi (recomendado 1h o más)
oteador ha-study BTCUSDT --interval 1h --months 12 --n-trials 100
```

Los datos se cachean en `data/vision/` y las salidas en `data/characterization/` y
`optuna_studies/` (ignorados por git). Usa `--help` en cada comando para ver todas las
opciones.

## Pruebas y calidad

```bash
pytest                          # 55 pruebas; la descarga se prueba con transporte HTTP simulado
ruff check src tests
ruff format --check src tests
mypy src
```

El CI (GitHub Actions) ejecuta ruff, `ruff format --check`, `mypy` y `pytest` con cobertura
en Python 3.11 y 3.12.

## Decisiones de diseño y trade-offs

- **Causalidad por construcción.** Ratio y percentiles se calculan solo con datos pasados
  (medias y cuantiles rodantes). Calcularlos una vez sobre toda la serie y luego recortar por
  fold es seguro y evita recalcular en cada trial.
- **Walk‑forward en lugar de un único split.** Se descarta el fold 0 (sin historia para los
  percentiles rodantes) y se promedia el Sharpe de los demás. Es más honesto que un backtest
  completo, a costa de más cómputo y de exigir series largas.
- **Penalización dura** (`PENALTY_SCORE`) a configuraciones con menos de N trades por fold:
  evita que Optuna premie parámetros que "ganan" con dos operaciones afortunadas.
- **Spot long‑only.** No hay posiciones cortas; simplifica el modelo y coincide con el
  mercado spot.
- **Simulador bar a bar en NumPy** sin numba: suficiente para decenas de miles de velas por
  trial y con menos dependencias; no es el camino más rápido.
- **Descarga mensual con checksum.** Más barato y reproducible que la API REST, pero solo
  incluye meses cerrados (el mes en curso se excluye).
- **Límites conocidos del modelo.** Las operaciones se ejecutan al cierre de la vela que
  genera la señal y solo se modelan comisiones: no hay deslizamiento, latencia ni
  profundidad de libro. Los resultados de un backtest son una hipótesis, no una promesa.

## Roadmap

- [x] Descarga, caracterización espectral, histograma y régimen (Hurst).
- [x] Backtester, walk‑forward y estudios Optuna para dos estrategias.
- [ ] Cliente WebSocket de Binance y estimador online del histograma (p. ej. t‑digest).
- [ ] Máquina de estados de ejecución con capa de riesgo y paper‑trading en testnet.
- [ ] Modelo de costos más realista (deslizamiento y latencia).

## Qué aprendí

- Que un buen Sharpe en el histórico completo casi nunca es el que sobrevive fuera de
  muestra; separar folds y penalizar la falta de trades cambia qué parámetros "ganan".
- A tipar un código numérico con `mypy --strict` (polars/NumPy/SciPy) sin perder legibilidad.
- A diseñar un pipeline de datos reproducible: caché, checksums y semillas fijas.
- A dejar los supuestos del modelo por escrito (comisiones, ejecución al cierre) para no
  confundir una simulación con la realidad.

## Estructura

```
src/oteador/
├── cli.py                    # Typer: version, characterize, study, ha-study
├── backtest.py               # Reversión por percentiles + métricas
├── data/vision.py            # Descargador Binance Vision
├── features/                 # moving_average, histogram, heikin_ashi
├── strategies/ha_cross.py    # Cruce de MAs sobre HA_Open
└── studies/                  # characterization, spectral, regime, optuna_study, ha_cross_study
tests/                        # pytest
```

## Autor

Juan Cuevaz — [Mos Ex Machina](https://github.com/CuevazaArt).

## Licencia

MIT — ver [LICENSE](LICENSE).
