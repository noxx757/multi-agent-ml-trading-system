# System Architecture & Agent Design 🏗️

This document describes the engineering design, agent behaviors, and data communication interfaces of the **Multi-Agent ML Trading System**.

---

## 1. Lifecycle of a Trading Signal
Every 5 to 15 minutes, the system initiates a sequential cycle to assess market opportunities:

```
[Start Cycle]
      │
      ▼
┌──────────────┐
│ Data Steward │ ──► Fetches candles & calculates 50+ indicators
└──────────────┘
      │
      ▼
┌──────────────┐
│   ML Quant   │ ──► Run XGBoost models -> LONG/SHORT probabilities
└──────────────┘
      │
      ▼
┌──────────────┐
│  Sentiment   │ ──► Scores headlines via Gemini + fetches L/S ratios
└──────────────┘
      │
      ▼
┌──────────────┐
│   Auditor    │ ──► Veto check: compares indicators with Sniper Rules
└──────────────┘
      │
      ▼
┌──────────────┐
│  Memory RAG  │ ──► Search SQLite database for similar market history
└──────────────┘
      │
      ▼
┌──────────────┐
│ Risk Manager │ ──► Allocates margin & computes ATR stops
└──────────────┘
      │
      ▼
[Order Placement]
```

---

## 2. Detailed Agent Specifications

### 2.1. Data Steward Agent
* **Role**: Data cleaning and feature engineering.
* **Logic**: Loads OHLCV candles for multiple timeframes (`15m`, `1h`, `4h`). It ensures data sufficiency (minimally 250 candles to compute slow indicators like `SMA200`).
* **Output**: A synchronized Multi-Timeframe (MTF) DataFrame with indicators aligned to the primary execution timeframe.

### 2.2. ML Quant Agent
* **Role**: Statistical direction classification.
* **Logic**: Uses two specialized **XGBoost Classifier** models (`v6_long_15m_mtf.json` and `v6_short_15m_mtf.json`). 
* **Input Features**: Lagged returns, SMA crossovers, Relative Strength Index (RSI), Average Directional Index (ADX), Bollinger Bands expansion multipliers, and MACD hist slopes.
* **Decision Rule**: Only propagates signals that exceed the `min_ml_confidence` threshold (default: `0.60`).

### 2.3. Sentiment Scout Agent
* **Role**: Crowd sentiment profiling.
* **Logic**: Implements a contrarian heuristic. Retail traders tend to buy at local tops and sell at local bottoms. The scout reads:
  1. *Bybit Long/Short Ratio*: The percentage of accounts currently long.
  2. *Fear & Greed Index*: Broad crypto-market fear.
  3. *Gemini News Sentiment*: Scrapes CryptoPanic headlines and scores them via `gemini-2.0-flash` on a `[-1.0, 1.0]` scale.
* **Heuristics**:
  * **Crowd Longs > 70%** or **Fear & Greed > 75**: Blocks LONG entries (extreme greed).
  * **Crowd Longs < 30%** or **Fear & Greed < 25**: Blocks SHORT entries (extreme fear).

### 2.4. Auditor Agent
* **Role**: Mathematical risk compliance.
* **Logic**: Runs a rule-based Price Action engine representing stable long-term conditions (Sniper Rules):
  * **LONG Trades**: Close price must be above `SMA50` and `SMA200` (upward structure), `RSI < 70` (no overbought entries), and `ADX > 20` (strong trend confirmation).
  * **SHORT Trades**: Close price must be below `SMA50` and `SMA200` (downward structure), `RSI > 30` (no oversold entries), and `ADX > 20`.

### 2.5. Memory Manager Agent (Lite-RAG)
* **Role**: Dynamic execution adjustment based on history.
* **Logic**: Standard RAG pipelines use embedding models and vector databases. This agent uses a lightweight, high-speed structured equivalent inside **SQLite**. 
* **Matching**: It runs a SQL query looking up past trades executed within similar parameters:
  * Same direction.
  * RSI at entry within `+/- 10`.
  * Sentiment score within `+/- 0.3`.
* **Actions**:
  * If historical Win Rate is **< 40%**: Recommends `REDUCE_RISK` (halves position size).
  * If historical Win Rate is **< 25%**: Recommends `SKIP` (vetoes the trade cycle).

### 2.6. Risk & Execution Manager
* **Role**: Trade execution and capital protection.
* **Logic**: Calculates position size based on free margin (`max_risk_pct` = 40% of balance, `leverage` = 15x). Stop-Loss (SL) and Take-Profit (TP) are calculated using Average True Range (ATR) to adjust to market volatility:
  $$\text{SL} = \text{Entry} \pm (1.5 \times \text{ATR})$$
  $$\text{TP} = \text{Entry} \mp (2.5 \times \text{ATR})$$
* **Trailing Stop**: Once a trade reaches `+0.5%` profit, it activates a trailing stop with a `0.3%` step distance.

---

## 3. Reliability & MLOps Considerations
* **API Failures**: If Bybit REST endpoints timeout, the Orchestrator pauses the cycle and retries.
* **Model Retraining**: The `scripts/retrain_model.py` script executes Walk-Forward validation to retrain the XGBoost classifiers on fresh 90-day candle cycles without data leakage.
* **Fallback Mechanisms**: If live exchange connections fail, the system falls back to Sandbox mode using generated data, ensuring continuous integration (CI) tests can execute on every commit.
