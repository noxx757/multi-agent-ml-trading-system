# Development Roadmap & Future Work 🗺️

This document outlines the past developmental phases of the Multi-Agent Trading System and details the roadmap for future enhancements.

---

## 📅 Completed Milestones

### Phase 1: Core Connectivity & Data Ingestion
- [x] Connected to Bybit exchange using `ccxt`.
- [x] Implemented Data Steward module for real-time and historical candle fetching.
- [x] Integrated base technical indicators (RSI, ATR, ADX, SMA, Bollinger Bands).

### Phase 2: Machine Learning Foundation
- [x] Programmed offline training pipelines with temporal splits to prevent data leakage.
- [x] Trained long and short direction binary classifiers using `xgboost`.
- [x] Built the `MLQuant` inference engine with multi-timeframe feature alignment.

### Phase 3: Sentiment & LLM Orchestration
- [x] Created `SentimentScout` to aggregate public Fear & Greed indices.
- [x] Integrated `google-generativeai` and `google-genai` clients using **Gemini 2.0 Flash**.
- [x] Added automated prompt-engineering to score news headlines on a normalized scale.
- [x] Built contrarian trade blockers to prevent entering trades at crowd extremes.

### Phase 4: Compliance & Memory RAG
- [x] Developed the `Auditor` compliance agent enforcing Price Action (Sniper Rules).
- [x] Set up a local transaction database in `SQLite` to log executions and feature states.
- [x] Built a structured RAG engine querying database history to reduce risk or skip cycles during poor market conditions.

---

## 🚀 Future Roadmap

### Phase 5: Production Hardening & MLOps
- [ ] **Docker Containers**: Package the orchestrator and scripts into a lightweight Docker image for server deployment.
- [ ] **MLflow Tracking**: Integrate MLflow to version datasets, parameters, and model weights during retraining.
- [ ] **Unit & Integration Tests**: Write comprehensive test suites using `pytest` to validate feature math and mock API timeouts.

### Phase 6: Core Strategy Extensions
- [ ] **Multi-Asset Scalping**: Extend features to support parallel scanning on Ethereum (ETH), Solana (SOL), and other high-liquidity altcoins.
- [ ] **True Vector Embeddings**: Swap SQLite query matching for a local vector database (e.g. ChromaDB) using market feature embeddings to search similar market regimes.
- [ ] **Deep Reinforcement Learning (DRL)**: Research DRL agents (PPO / DDPG) to dynamically manage position margins and exit timing.
