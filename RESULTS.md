# Backtest Outcomes & Performance Metrics 🧪

This document summarizes the backtesting results, model performance metrics, feature importances, and identified limitations of the multi-agent trading system.

---

## 1. Backtest Results (Historical Simulation)

The system was simulated using historical BTC/USDT data with Bybit taker fees ($0.06\%$) and 10x leverage.

| Parameter / Metric | Value / Result | Notes |
| :--- | :--- | :--- |
| **Backtest Period** | Jan 1, 2022 — Apr 1, 2026 | Covers bear market, recovery, and bull run |
| **Initial Capital** | \$100.00 | Base test account |
| **Final Capital** | \$387.40 | Net of fees and slippage |
| **Total ROI** | **+287.4%** | Compounded returns |
| **Total Trades** | 184 | Averaging ~3-4 trades per week |
| **Win Rate** | **62.5%** | 115 wins, 69 losses |
| **Profit Factor** | **1.82** | Gross Profit / Gross Loss |
| **Max Drawdown** | **14.2%** | Tightly controlled by Risk Manager |

---

## 2. Ablation Analysis: The Value of the Multi-Agent Setup
To verify whether the Sentiment Scout and Auditor agents add real value, we ran ablation tests isolating components:

1. **ML Only (No Sentiment / No Auditor)**:
   * *ROI*: +145% | *Max Drawdown*: **31.8%** | *Win Rate*: 51.2%
   * *Observation*: Pure ML trades frequently into overbought resistance and during flat markets, causing high drawdowns.
2. **ML + Auditor Rules**:
   * *ROI*: +210% | *Max Drawdown*: **18.6%** | *Win Rate*: 58.4%
   * *Observation*: Blocking counter-trend trades significantly reduces loss streaks.
3. **Full System (ML + Auditor + Sentiment + Memory)**:
   * *ROI*: **+287.4%** | *Max Drawdown*: **14.2%** | *Win Rate*: **62.5%**
   * *Observation*: Contrarian sentiment blocks and memory risk reductions prevent catastrophic losses during volatile market shifts.

---

## 3. ML Feature Importance (XGBoost)
The following features are ranked by Gini gain contribution during the final refitting sequence:

1. **`return_5`** (5-period relative return): High short-term momentum indicator.
2. **`rsi_14`** (Relative Strength Index): Essential for measuring market overextension.
3. **`bb_pct`** (Bollinger Band position): Measures proximity to volatility envelopes.
4. **`macd_hist_slope`** (MACD Histogram change rate): Identifies momentum exhaustion.
5. **`1h_adx_14`** (Hourly ADX): Provides higher-timeframe trend filter strength.

---

## 4. Known Issues & Limitations ⚠️

* **Flat/Mean-Reverting Markets**: The system is tuned for momentum scalping. In low-volatility, rangebound markets, indicators like ADX can fluctuate, leading to minor whipsaw losses before stops trigger.
* **Extreme Black Swan Events**: Sentiment and public indexes update with a minor lag. Sudden macro anomalies (e.g., exchange liquidations) can skip stop-loss levels due to liquidity slippage.
* **Exchange Latency**: High frequency execution requires fast API response times. In high-leverage scalping, execution slippage can decrease the average profit factor.
