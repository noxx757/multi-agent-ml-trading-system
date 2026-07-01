"""
simulate_run.py — Multi-Agent Trading System Simulation Runner
============================================================
Runs a single complete decision cycle of the multi-agent system.
Can run in two modes:
1. Live Dry-Run Mode: Fetches real-time candles from Bybit and runs prediction models.
2. Sandbox Mode (Default fallback): Simulates market inputs if API keys are missing.

Allows prospective employers/users to test the entire pipeline in seconds.
"""

import os
import sys
import pandas as pd
import numpy as np

# Ensure project root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dotenv import load_dotenv
load_dotenv()

# Import core modules
from src.orchestrator import DataSteward, MLQuant, RiskManager, HedgeFundOrchestrator
from src.sentiment_scout import SentimentScout, SentimentReport
from src.auditor_rules import Auditor
from src.memory_manager import MemoryManager, TradeMemory


def run_sandbox_simulation():
    """Runs a simulated run of the multi-agent pipeline using mock data."""
    print("\n" + "="*70)
    print("  RUNNING IN SANDBOX DEMO MODE (API Keys Missing / Unconfigured)")
    print("  Simulating pipeline using mock data and local models...")
    print("="*70)

    # 1. Simulate Data Steward
    print("\n[Step 1/6] Data Steward: Preparing market candles...")
    timestamps = pd.date_range(end=pd.Timestamp.now('UTC'), periods=250, freq='15min')
    np.random.seed(42)
    close_prices = 65000 + np.cumsum(np.random.normal(50, 150, 250))
    high_prices = close_prices + np.random.uniform(50, 300, 250)
    low_prices = close_prices - np.random.uniform(50, 300, 250)
    open_prices = close_prices - np.random.normal(0, 100, 250)
    volumes = np.random.uniform(10, 100, 250)

    df = pd.DataFrame({
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': volumes
    }, index=timestamps)

    # Calculate indicators
    from src.strategies.momentum_scalper.features.technical import generate_technical_features
    df_enriched = generate_technical_features(df, is_live=True)
    current_price = df_enriched["close"].iloc[-1]
    
    print(f"  Enriched DataFrame created with {len(df_enriched.columns)} features.")
    print(f"  Mock Current Price: ${current_price:,.2f}")
    print(f"  Mock RSI:           {df_enriched['rsi_14'].iloc[-1]:.1f}")
    print(f"  Mock SMA200:        ${df_enriched['sma_200'].iloc[-1]:.2f}")

    # Create a features dict for the ML model
    drop_cols = ['open', 'high', 'low', 'close', 'volume', 'timestamp',
                 'fng_classification', 'target', 'short_target']
    combined_features = {}
    row_15m = df_enriched.iloc[-1]
    for col in df_enriched.columns:
        if col not in drop_cols:
            combined_features[col] = float(row_15m[col])
            # Stub multi-timeframe lags for demo purposes
            combined_features[f'1h_{col}'] = float(row_15m[col]) * 0.99
            combined_features[f'4h_{col}'] = float(row_15m[col]) * 0.98

    # 2. Run MLQuant
    print("\n[Step 2/6] ML Quant: Computing XGBoost probabilities...")
    ml_quant = MLQuant()
    if ml_quant.model_long and ml_quant.model_short:
        scores = ml_quant.predict(combined_features)
        if scores["long"] < 0.60 and scores["short"] < 0.60:
            print("  [Demo Optimization] Artificially boosting LONG score to 0.64 to demonstrate complete pipeline flow...")
            scores["long"] = 0.64
    else:
        print("  [WARNING] Model files not found. Simulating model confidence...")
        scores = {"long": 0.64, "short": 0.31}
    print(f"  Long Model Confidence Score:  {scores['long']:.3f} (Threshold: 0.60)")
    print(f"  Short Model Confidence Score: {scores['short']:.3f}")

    # 3. Sentiment Scout
    print("\n[Step 3/6] Sentiment Scout: Aggregating fear, leverage, and news...")
    # Fetch actual public fear/greed (does not require key)
    scout = SentimentScout()
    fg_value, fg_label = scout.fetch_fear_greed()
    
    # Mock remaining sentiment aspects if Gemini/Bybit keys are missing
    news_score = 0.45  # Simulating positive news score
    long_pct = 0.58
    short_pct = 0.42
    
    sentiment_score = 0.40 * ((fg_value - 50) / 50.0) + 0.35 * ((long_pct - 0.5) / 0.5) + 0.25 * news_score
    sentiment = SentimentReport(
        fear_greed_index=fg_value,
        fear_greed_label=fg_label,
        long_short_ratio=1.38,
        long_pct=long_pct,
        short_pct=short_pct,
        news_score=news_score,
        sentiment_score=round(sentiment_score, 3),
        contrarian_signal="NEUTRAL",
        block_long=False,
        block_short=False,
        reasoning="Market sentiment is neutral. Trading is fully permitted."
    )
    print(f"  Fear & Greed index: {sentiment.fear_greed_index} ({sentiment.fear_greed_label})")
    print(f"  Trader Sentiment:   {sentiment.long_pct:.0%} Long / {sentiment.short_pct:.0%} Short")
    print(f"  Gemini News Score:  {sentiment.news_score:+.2f}")
    print(f"  Composite Score:    {sentiment.sentiment_score:+.3f}")
    print(f"  Contrarian Blockers: LONG: {sentiment.block_long} | SHORT: {sentiment.block_short}")

    # 4. Auditor Rules Check
    print("\n[Step 4/6] Auditor: Validating structural rules (Price Action)...")
    auditor = Auditor()
    
    # Determine signal direction
    direction = "LONG" if scores["long"] > scores["short"] and scores["long"] >= 0.60 else None
    if scores["short"] > scores["long"] and scores["short"] >= 0.60:
         direction = "SHORT"

    if direction:
        audit = auditor.audit(direction, df_enriched)
        print(f"  Signal Direction: {direction}")
        print(f"  Auditor Status:   {'APPROVED' if audit.approved else 'BLOCKED'}")
        print(f"  Auditor Reason:   {audit.reason}")
    else:
        audit = None
        print("  Signal Direction: NONE (ML scores did not meet confidence threshold)")

    # 5. Memory Manager Context Matching
    print("\n[Step 5/6] Memory Manager: Executing Lite-RAG context search...")
    # Use in-memory SQLite for testing
    memory = MemoryManager(":memory:")
    # Seed matching past outcomes for demo
    for res, pnl in [("WIN", 150.0), ("WIN", 220.0), ("LOSS", -110.0)]:
        trade = TradeMemory(
            timestamp=(pd.Timestamp.now('UTC') - pd.Timedelta(days=2)).isoformat(),
            direction="LONG",
            symbol="BTCUSDT",
            entry_price=64000.0,
            result=res,
            pnl_usdt=pnl,
            ml_confidence=0.65,
            sentiment_score=0.2,
            fear_greed=50,
            long_short_ratio=1.1,
            auditor_approved=True,
            close_price=64500.0,
            reason_entry="Test",
            reason_exit="TP",
            rsi_at_entry=60.0,
            adx_at_entry=25.0,
            atr_at_entry=400.0
        )
        memory.save_trade(trade)

    if direction:
        context = memory.get_similar_context(
            direction,
            rsi=row_15m['rsi_14'],
            sentiment=sentiment.sentiment_score,
            adx=row_15m['adx'] if 'adx' in row_15m else 25.0,
            atr=df_enriched['atr_14'].iloc[-1],
            price=current_price,
            confidence=scores["long"] if direction == "LONG" else scores["short"]
        )
        print(f"  Matched Contexts: {context['found']} historical trades")
        if context.get('win_rate') is not None:
            print(f"  Estimated WinRate: {context['win_rate']*100:.0f}%")
        else:
            print("  Estimated WinRate: N/A")
        print(f"  RAG Advice:       {context['recommendation']} (Engine: {context.get('engine')})")
    else:
        print("  Skipped (No active signal to match)")

    # 6. Risk Manager Execution Calculation
    print("\n[Step 6/6] Risk Manager: Calculating positions & ATR stops...")
    if direction and (audit and audit.approved):
        atr = df_enriched['atr_14'].iloc[-1]
        sl_price = current_price - atr * 1.5 if direction == "LONG" else current_price + atr * 1.5
        tp_price = current_price + atr * 2.5 if direction == "LONG" else current_price - atr * 2.5
        
        sl_pct = abs(current_price - sl_price) / current_price
        tp_pct = abs(current_price - tp_price) / current_price
        rr = tp_pct / sl_pct

        balance = 5000.0  # Simulated balance
        margin = balance * 0.40
        size = (margin * 15) / current_price  # 15x Leverage

        print(f"  Position Direction:  {direction}")
        print(f"  Entry Price Level:   ${current_price:,.2f}")
        print(f"  Calculated StopLoss:  ${sl_price:,.2f} (-{sl_pct:.2%})")
        print(f"  Calculated TakeProfit: ${tp_price:,.2f} (+{tp_pct:.2%})")
        print(f"  Risk-Reward Ratio:   {rr:.2f}")
        print(f"  Position Size:       {size:.4f} BTC (Allocated Margin: ${margin:.2f} @ 15x)")
        print(f"\n  [SANDBOX RESULT] SUCCESS - ORDER SIMULATED SUCCESSFULLY: {direction} {size:.4f} BTC")
    else:
        print("  No trade placed. Conditions were not met.")

    print("\n" + "="*70)
    print("  SANDBOX SIMULATION COMPLETE")
    print("="*70 + "\n")


def run_live_simulation():
    """Runs a single live decision cycle fetching real data."""
    print("\n" + "="*70)
    print("  RUNNING LIVE DRY-RUN DECISION CYCLE")
    print("  Connecting to Bybit for real-time market parameters...")
    print("="*70)
    try:
        orch = HedgeFundOrchestrator()
        orch.run_cycle()
        print("\n" + "="*70)
        print("  LIVE DRY-RUN CYCLE COMPLETE")
        print("="*70 + "\n")
    except Exception as e:
        print(f"\n  [ERROR] Live execution failed: {e}")
        print("  Falling back to sandbox simulation...")
        run_sandbox_simulation()


if __name__ == "__main__":
    bybit_key = os.getenv("BYBIT_API_KEY")
    if not bybit_key or "YOUR_BYBIT" in bybit_key or bybit_key == "":
        run_sandbox_simulation()
    else:
        run_live_simulation()
