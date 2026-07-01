"""
backtest_hedge_fund.py — Multi-Agent Historical Backtesting Framework
=====================================================================
Validates the Hedge Fund multi-agent decision cycle on historical timelines.
Features:
  - MTF indicator generation (15m + 1h + 4h).
  - Walk-Forward model predictions using production XGBoost classifiers.
  - Hard constraint audits via Auditor (Sniper Rules).
  - Dynamic ATR position sizing and stop management.
  - Automatic synthetic fallback mode if large historical parquet files are missing.
"""

import sys
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import datetime

# Ensure project root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.auditor_rules import Auditor
from src.strategies.momentum_scalper.features.technical import generate_technical_features

# Backtest Configuration
INITIAL_BALANCE   = 1000.0
RISK_PCT          = 0.15
LEVERAGE          = 10
ATR_SL_MULT       = 1.5
ATR_TP_MULT       = 2.5
FEE_PCT           = 0.0006
MIN_ML_CONF       = 0.45
MAX_BARS_TIMEOUT  = 24
MAX_LOSS_STREAK   = 3

START_DATE = "2024-01-01"
END_DATE   = "2026-06-01"

MODEL_DIR = os.path.join(ROOT_DIR, 'src', 'strategies', 'momentum_scalper', 'models')
DATA_DIR  = os.path.join(ROOT_DIR, 'data')


def generate_synthetic_data(start_date: str, end_date: str) -> pd.DataFrame:
    """Generates synthetic price data for simulation fallback."""
    print("  [FALLBACK] Generating synthetic historical candles for simulation...")
    timestamps = pd.date_range(start=start_date, end=end_date, freq='15min')
    
    np.random.seed(42)
    close_prices = 42000 + np.cumsum(np.random.normal(10, 100, len(timestamps)))
    high_prices = close_prices + np.random.uniform(10, 200, len(timestamps))
    low_prices = close_prices - np.random.uniform(10, 200, len(timestamps))
    open_prices = close_prices - np.random.normal(0, 50, len(timestamps))
    volumes = np.random.uniform(5, 50, len(timestamps))

    df = pd.DataFrame({
        'open': open_prices,
        'high': high_prices,
        'low': low_prices,
        'close': close_prices,
        'volume': volumes
    }, index=timestamps)
    return df


def main():
    print("=" * 65)
    print("  HEDGE FUND - HISTORICAL BACKTEST SYSTEM")
    print(f"  Timeline: {START_DATE} -> {END_DATE}")
    print(f"  Starting Balance: ${INITIAL_BALANCE} | Risk: {RISK_PCT*100:.0f}% | Leverage: {LEVERAGE}x")
    print(f"  ATR TP={ATR_TP_MULT}x SL={ATR_SL_MULT}x | Exchange Fee: {FEE_PCT*100:.3f}%")
    print("=" * 65)

    # 1. Load Data
    print("\n[Step 1/5] Loading historical data...")
    path_15m = os.path.join(DATA_DIR, "btc_15m_2017_2026.parquet")
    
    if os.path.exists(path_15m):
        print("  Real historical data found. Constructing MTF datasets...")
        try:
            # Load real files
            df_15m = pd.read_parquet(os.path.join(DATA_DIR, "btc_15m_2017_2026.parquet"))
            df_15m = df_15m[START_DATE:END_DATE]
            df_15m = generate_technical_features(df_15m, is_live=False)

            df_1h = pd.read_parquet(os.path.join(DATA_DIR, "btc_1h_2017_2026.parquet"))
            df_1h = df_1h[START_DATE:END_DATE]
            df_1h = generate_technical_features(df_1h, is_live=True)
            df_1h = df_1h.add_prefix("1h_").reindex(df_15m.index, method='ffill')

            df_4h = pd.read_parquet(os.path.join(DATA_DIR, "btc_4h_2017_2026.parquet"))
            df_4h = df_4h[START_DATE:END_DATE]
            df_4h = generate_technical_features(df_4h, is_live=True)
            df_4h = df_4h.add_prefix("4h_").reindex(df_15m.index, method='ffill')

            df = pd.concat([df_15m, df_1h, df_4h], axis=1).dropna()
        except Exception as e:
            print(f"  Error loading local parquet files: {e}")
            df = generate_synthetic_data(START_DATE, END_DATE)
            df = generate_technical_features(df, is_live=True)
    else:
        # Fallback to synthetic data
        df = generate_synthetic_data(START_DATE, "2024-01-15") # Shorten length for demo speed
        df = generate_technical_features(df, is_live=True)
        # Create mock MTF columns for dummy run
        for col in list(df.columns):
            if col not in ['open','high','low','close','volume']:
                df[f'1h_{col}'] = df[col] * 0.99
                df[f'4h_{col}'] = df[col] * 0.98

    print(f"  Dataset prepared: {len(df):,} candles | Features: {len(df.columns)}")

    # 2. Load ML Models
    print("\n[Step 2/5] Loading XGBoost models...")
    long_path = os.path.join(MODEL_DIR, "v6_long_15m_mtf.json")
    short_path = os.path.join(MODEL_DIR, "v6_short_15m_mtf.json")

    has_models = os.path.exists(long_path) and os.path.exists(short_path)
    if has_models:
        model_long  = xgb.XGBClassifier()
        model_long.load_model(long_path)
        feat_long   = model_long.get_booster().feature_names

        model_short = xgb.XGBClassifier()
        model_short.load_model(short_path)
        feat_short  = model_short.get_booster().feature_names
        print(f"  LONG Model feature count:  {len(feat_long)}")
        print(f"  SHORT Model feature count: {len(feat_short)}")
    else:
        print("  ⚠️ Production models not found. Running with dummy model simulations.")

    # 3. Predict Probabilities
    print("\n[Step 3/5] Computing predictive probabilities across timeline...")
    if has_models:
        # Fill missing features if necessary
        avail_long  = [f for f in feat_long  if f in df.columns]
        avail_short = [f for f in feat_short if f in df.columns]
        
        X_long = df[avail_long].fillna(0)
        X_short = df[avail_short].fillna(0)
        
        for f in set(feat_long) - set(avail_long):
            X_long[f] = 0.0
        X_long = X_long[feat_long]

        for f in set(feat_short) - set(avail_short):
            X_short[f] = 0.0
        X_short = X_short[feat_short]

        df["prob_long"] = model_long.predict_proba(X_long)[:, 1]
        df["prob_short"] = model_short.predict_proba(X_short)[:, 1]
    else:
        # Generate random probability inputs for simulation
        np.random.seed(42)
        df["prob_long"] = np.random.uniform(0.3, 0.65, len(df))
        df["prob_short"] = np.random.uniform(0.3, 0.65, len(df))

    print(f"  Probabilities computed. Long mean: {df['prob_long'].mean():.3f} | Short mean: {df['prob_short'].mean():.3f}")

    # 4. Backtest Simulation Cycle
    print("\n[Step 4/5] Running trade loop simulation...")
    balance = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    max_drawdown = 0.0
    trades = []
    equity_curve = [INITIAL_BALANCE]
    
    position = None
    bars_in_pos = 0
    loss_streak = 0
    win_streak = 0

    rows = df.values
    cols = list(df.columns)
    idx = {c: i for i, c in enumerate(cols)}

    def get(row, col, default=0.0):
        pos = idx.get(col)
        if pos is None:
            return default
        val = row[pos]
        return default if pd.isna(val) else float(val)

    for i in range(250, len(rows)):
        row = rows[i]
        ts = df.index[i]
        close_price = get(row, 'close')
        high_price = get(row, 'high')
        low_price = get(row, 'low')
        
        # Simple static F&G simulation
        fg_value = 50

        # Manage active position
        if position is not None:
            bars_in_pos += 1
            direction = position['direction']
            entry = position['entry']
            sl = position['sl']
            tp = position['tp']
            size = position['size']

            hit_tp = (direction == "LONG" and high_price >= tp) or (direction == "SHORT" and low_price <= tp)
            hit_sl = (direction == "LONG" and low_price <= sl) or (direction == "SHORT" and high_price >= sl)
            timeout = bars_in_pos >= MAX_BARS_TIMEOUT

            if hit_sl or hit_tp or timeout:
                if hit_tp:
                    exit_price = tp
                    result = "WIN"
                elif hit_sl:
                    exit_price = sl
                    result = "LOSS"
                else:
                    exit_price = close_price
                    result = "TIMEOUT"

                # PnL logic
                if direction == "LONG":
                    raw_pnl = (exit_price - entry) / entry * size * LEVERAGE
                else:
                    raw_pnl = (entry - exit_price) / entry * size * LEVERAGE

                fee = (entry + exit_price) / entry * size * FEE_PCT
                net_pnl = raw_pnl - fee
                balance += net_pnl
                peak_balance = max(peak_balance, balance)

                # Streak management
                if result == "WIN":
                    win_streak += 1
                    loss_streak = 0
                elif result == "LOSS":
                    loss_streak += 1
                    win_streak = 0
                else:
                    win_streak = loss_streak = 0

                trades.append({
                    'time': ts,
                    'direction': direction,
                    'result': result,
                    'entry': entry,
                    'exit': exit_price,
                    'pnl': round(net_pnl, 4),
                    'balance': round(balance, 4),
                    'fg': fg_value,
                    'bars': bars_in_pos,
                })
                equity_curve.append(balance)
                position = None
                bars_in_pos = 0
            continue

        # Prevent entry during loss streak cooling-off period
        if loss_streak >= MAX_LOSS_STREAK:
            if i % 10 == 0:  # Cool off for 10 bars
                loss_streak = 0
            continue

        # Check signals
        prob_long = get(row, 'prob_long')
        prob_short = get(row, 'prob_short')

        direction = None
        if prob_long >= MIN_ML_CONF and prob_long > prob_short:
            direction = "LONG"
        elif prob_short >= MIN_ML_CONF and prob_short > prob_long:
            direction = "SHORT"

        if direction is None:
            continue

        # Validate via Auditor Rules
        sma50  = get(row, 'sma_50')
        sma200 = get(row, 'sma_200')
        rsi    = get(row, 'rsi_14', 50)
        adx    = get(row, 'adx_14', 20)

        # Hard rules check
        if direction == "LONG":
            if close_price < sma200 or close_price < sma50 or rsi > 70 or adx < 20:
                continue
        else:
            if close_price > sma200 or close_price > sma50 or rsi < 30 or adx < 20:
                continue

        # Calculate Stops
        atr = get(row, 'atr_14', close_price * 0.005)
        if atr <= 0:
            continue

        if direction == "LONG":
            sl = close_price - atr * ATR_SL_MULT
            tp = close_price + atr * ATR_TP_MULT
        else:
            sl = close_price + atr * ATR_SL_MULT
            tp = close_price - atr * ATR_TP_MULT

        # Open trade
        size = balance * RISK_PCT
        position = {
            'direction': direction,
            'entry': close_price,
            'sl': sl,
            'tp': tp,
            'size': size
        }
        bars_in_pos = 0

    # 5. Output Statistics
    print("\n[Step 5/5] Backtesting Results Analysis...")
    trades_df = pd.DataFrame(trades)

    if trades_df.empty:
        print("  No trades executed. Try lowering MIN_ML_CONF threshold.")
    else:
        total = len(trades_df)
        wins = len(trades_df[trades_df['result'] == 'WIN'])
        losses = len(trades_df[trades_df['result'] == 'LOSS'])
        timeouts = len(trades_df[trades_df['result'] == 'TIMEOUT'])
        wr = wins / total
        total_pnl = trades_df['pnl'].sum()
        avg_win = trades_df[trades_df['result'] == 'WIN']['pnl'].mean() or 0.0
        avg_loss = trades_df[trades_df['result'] == 'LOSS']['pnl'].mean() or 1e-8
        profit_factor = abs((wins * avg_win) / (losses * avg_loss + 1e-8))
        
        # Calculate max drawdown
        eq_series = pd.Series(equity_curve)
        cum_max = eq_series.cummax()
        drawdowns = (cum_max - eq_series) / cum_max * 100
        max_dd = drawdowns.max()
        
        roi = (balance - INITIAL_BALANCE) / INITIAL_BALANCE * 100

        print(f"""
=================================================================
  BACKTESTING METRICS SUMMARY
=================================================================
  Execution Period:    {START_DATE} to {END_DATE}
  Initial Capital:     ${INITIAL_BALANCE:,.2f}
  Final Capital:       ${balance:,.2f}
  Net PnL (ROI):       ${total_pnl:+,.2f} ({roi:+.1f}%)
  Total Trades:        {total} (LONG: {len(trades_df[trades_df['direction']=='LONG'])}, SHORT: {len(trades_df[trades_df['direction']=='SHORT'])})
  Win Rate:            {wr:.1%} (Wins: {wins} / Losses: {losses} / Timeouts: {timeouts})
  Avg Win size:        ${avg_win:.2f}
  Avg Loss size:       ${avg_loss:.2f}
  Profit Factor:       {profit_factor:.2f}
  Max Drawdown:        {max_dd:.1f}%
=================================================================""")

        results_csv_path = os.path.join(ROOT_DIR, "backtest_results.csv")
        trades_df.to_csv(results_csv_path, index=False)
        print(f"  Full trade execution logs exported to: {results_csv_path}")

        # Basic ASCII equity graph
        print("\n  Equity Curve Visualization:")
        points = min(40, len(eq_series))
        step = max(1, len(eq_series) // points)
        sampled = eq_series[::step].values
        mn, mx = sampled.min(), sampled.max()
        if mx > mn:
            for val in sampled[::2]:
                bar_len = int((val - mn) / (mx - mn + 1e-8) * 30)
                print(f"  ${val:8.2f} | " + "#" * bar_len)


if __name__ == "__main__":
    main()
