# Multi-Agent ML Trading System 🚀🤖

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![Google Gemini API](https://img.shields.io/badge/LLM-Gemini_Flash-green.svg)](https://ai.google.dev/)

An advanced **multi-agent quantitative trading system** that leverages machine learning predictive models, news sentiment analysis powered by Large Language Models (LLMs), structural market filters, and an execution memory module (Lite-RAG). 

The system runs autonomously as a coordinated "Digital Hedge Fund", assigning discrete roles to specialized agents to validate trading opportunities, calculate strict risk constraints, and execute orders.

---

## 📊 Core Architecture Flow
```mermaid
graph TD
    MarketData[Exchange Market Data] --> DataSteward[Data Steward Agent]
    DataSteward --> |Calculates Lags, Indicators & Features| MLQuant[ML Quant Agent]
    DataSteward --> |Price Structure & Moving Averages| Auditor[Auditor Agent]
    
    SentimentScout[Sentiment Scout Agent] --> |Aggregates F&G, L/S Ratio & Gemini News Scores| Orchestrator[Orchestrator Agent]
    MLQuant --> |Direction Confidence Scores| Orchestrator
    
    Orchestrator --> |Asks for Validation| Auditor
    Auditor --> |Approves / Blocks| Orchestrator
    
    Orchestrator --> |Queries Past Outcomes| MemoryManager[Memory Manager Agent SQLite]
    MemoryManager --> |Historical Context & Recommendation| Orchestrator
    
    Orchestrator --> |Decision & Multipliers| RiskManager[Risk Manager Agent]
    RiskManager --> |Computes Sizes & Trailing Stops| LiveExchange[Bybit Swap Execution]
    RiskManager --> |Broadcasts Actions| TelegramNotifier[Telegram Channel Alerts]
```

---

## 🛠️ The 5 Specialized Agents

1. **Data Steward**: Ingests candles, checks data integrity, and calculates 50+ Multi-Timeframe (MTF) indicators (RSI, ADX, Bollinger Bands, ATR, Lags).
2. **ML Quant**: Runs Walk-Forward trained **XGBoost** classifiers for directional movements on 15m intervals to output prediction probability scores.
3. **Sentiment Scout**: Aggregates the Fear & Greed index, trader Long/Short account ratios, and scores real-time financial headlines using **Gemini 2.0 Flash**. Blocks trades if the crowd is excessively biased (contrarian strategy).
4. **Auditor**: A strict compliance agent implementing structural price action rules (e.g. no longs below SMA200). Can veto any ML/Orchestrator signal.
5. **Risk Manager**: Uses ATR-based volatility parameters to calculate stop loss and take profit targets. Scales allocation relative to account equity and adjusts trailing targets.
6. **Memory Manager**: Maintains a SQLite transaction history database to look up performance in matching historical RSI/Sentiment conditions (Lite-RAG) to dynamically override or adapt risk levels.

---

## ⚡ Quick Start

### 1. Installation
Clone the repository and install required dependencies:
```bash
git clone https://github.com/your-username/multi-agent-ml-trading-system.git
cd multi-agent-ml-trading-system
pip install -r requirements.txt
```

### 2. Configuration
Copy the `.env.example` file and configure your credentials:
```bash
cp .env.example .env
```
*Note: If no API keys are provided in `.env`, the system automatically defaults to **Sandbox Mode** using synthetic market generators so you can inspect the execution flow immediately.*

### 3. Run Pipeline Simulation
Execute a single complete multi-agent cycle:
```bash
python scripts/simulate_run.py
```

### 4. Run Backtesting Analysis
Run the historical backtesting framework on historical data:
```bash
python scripts/backtest_hedge_fund.py
```

---

## 📈 Key Portfolio Highlights

* **Multi-Agent Orchestration**: Modular agent separation allows independent updates (e.g., swapping XGBoost for a PyTorch LSTM, or updating Gemini prompts) without breaking the execution flow.
* **LLM News Scoring**: Uses Google Gemini to digest news feeds in real-time, converting qualitative headlines into quantitative market weights.
* **No-Leak MLOps**: Historical features are created offline using lookahead constraints, validating accuracy with temporal splitting (Walk-Forward validation) to prevent data leakage.
* **Local Database RAG**: Logs trade outcomes alongside indicator features, allowing live decision updates based on historical database lookups.
* **Zero-Setup Sandbox**: Runs synthetic price-action curves out of the box if exchange API keys are absent, proving code portability and ease of testing.

---

## 📄 Documentation Index
* 🏗️ **Detailed Agent Specs**: [ARCHITECTURE.md](ARCHITECTURE.md)
* 🧪 **Backtest & Performance Metrics**: [RESULTS.md](RESULTS.md)
* 🗺️ **Roadmap & Planned Features**: [ROADMAP.md](ROADMAP.md)

---

## ⚖️ License
This project is open-source under the terms of the [MIT License](LICENSE).
