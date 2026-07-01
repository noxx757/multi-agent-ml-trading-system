"""
retrain_model.py — Walk-Forward Model Retraining
===============================================
Downloads the latest 90 days of BTC/USDT historical data (15m, 1h, 4h) via CCXT,
constructs Multi-Timeframe (MTF) features, executes a Walk-Forward validation,
and trains final models, saving them directly to the production directory.
"""

import sys
import os
import time
import json
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score
from datetime import datetime, timedelta

# Ensure project root is in path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from dotenv import load_dotenv
load_dotenv()

import ccxt
from src.strategies.momentum_scalper.features.technical import (
    generate_technical_features, calc_atr
)

# Connect to exchange (Binance is used for public market history without API keys)
exchange = ccxt.binance()

def fetch_all_candles(symbol: str, timeframe: str, days: int = 90) -> pd.DataFrame:
    """Downloads candles for N days in chunks of 200 bars."""
    all_candles = []
    since = exchange.parse8601((datetime.utcnow() - timedelta(days=days)).isoformat())
    
    while True:
        try:
            candles = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=200)
            if not candles:
                break
            all_candles.extend(candles)
            since = candles[-1][0] + 1
            if len(candles) < 200:
                break
            time.sleep(0.2)
        except Exception as e:
            print(f"Error fetching candles: {e}. Retrying...")
            time.sleep(1)
    
    df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    df = df[~df.index.duplicated(keep='last')]
    return df


def main():
    print("=" * 60)
    print("  RETRAIN ML MODEL — Walk-Forward on Exchange Data")
    print("=" * 60)

    # 1. Download data
    print("\n[Step 1/5] Fetching historical candles (90 days)...")
    try:
        print("  Downloading 15m candles...")
        df_15m_raw = fetch_all_candles("BTC/USDT", "15m", days=90)
        print(f"  Downloaded: {len(df_15m_raw)} bars")

        print("  Downloading 1h candles...")
        df_1h_raw = fetch_all_candles("BTC/USDT", "1h", days=90)
        print(f"  Downloaded: {len(df_1h_raw)} bars")

        print("  Downloading 4h candles...")
        df_4h_raw = fetch_all_candles("BTC/USDT", "4h", days=90)
        print(f"  Downloaded: {len(df_4h_raw)} bars")
    except Exception as e:
        print(f"Failed to fetch market data: {e}")
        return

    # 2. Build Technical Features
    print("\n[Step 2/5] Engineering technical indicators...")
    df_15m = generate_technical_features(df_15m_raw.copy(), is_live=False)
    df_1h  = generate_technical_features(df_1h_raw.copy(), is_live=True)
    df_4h  = generate_technical_features(df_4h_raw.copy(), is_live=True)

    print(f"  15m features: {len(df_15m.columns)} | rows: {len(df_15m)}")
    print(f"  1h features:  {len(df_1h.columns)} | rows: {len(df_1h)}")
    print(f"  4h features:  {len(df_4h.columns)} | rows: {len(df_4h)}")

    # 3. Assemble MTF Dataset
    print("\n[Step 3/5] Constructing Multi-Timeframe (MTF) dataset...")
    drop_cols = ['open', 'high', 'low', 'close', 'volume', 'timestamp',
                 'fng_classification', 'target', 'short_target']

    rows = []
    targets_long = []
    targets_short = []

    for idx in df_15m.index:
        row = {}
        
        # 15m base features
        r15 = df_15m.loc[idx]
        for col in df_15m.columns:
            if col not in drop_cols:
                row[col] = float(r15[col]) if not pd.isna(r15[col]) else 0.0
        
        # 1h indicators (nearest historical bar relative to 15m index)
        mask_1h = df_1h.index <= idx
        if mask_1h.any():
            r1h = df_1h.loc[mask_1h].iloc[-1]
            for col in df_1h.columns:
                if col not in drop_cols:
                    row[f'1h_{col}'] = float(r1h[col]) if not pd.isna(r1h[col]) else 0.0
        
        # 4h indicators
        mask_4h = df_4h.index <= idx
        if mask_4h.any():
            r4h = df_4h.loc[mask_4h].iloc[-1]
            for col in df_4h.columns:
                if col not in drop_cols:
                    row[f'4h_{col}'] = float(r4h[col]) if not pd.isna(r4h[col]) else 0.0
        
        rows.append(row)
        targets_long.append(int(r15['target']) if 'target' in r15.index and not pd.isna(r15['target']) else np.nan)
        targets_short.append(int(r15['short_target']) if 'short_target' in r15.index and not pd.isna(r15['short_target']) else np.nan)

    dataset = pd.DataFrame(rows, index=df_15m.index)
    dataset['target_long'] = targets_long
    dataset['target_short'] = targets_short
    dataset.dropna(inplace=True)

    feature_cols = [c for c in dataset.columns if c not in ['target_long', 'target_short']]
    print(f"  MTF Dataset: {len(dataset)} samples | {len(feature_cols)} features")
    print(f"  Long distribution:  {dataset['target_long'].value_counts().to_dict()}")
    print(f"  Short distribution: {dataset['target_short'].value_counts().to_dict()}")

    # 4. Walk-Forward Cross-Validation
    print("\n[Step 4/5] Running Walk-Forward validation folds...")
    n = len(dataset)
    window_size = n // 4

    xgb_params = {
        'max_depth': 5,
        'min_child_weight': 10,
        'subsample': 0.7,
        'colsample_bytree': 0.7,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'learning_rate': 0.05,
        'n_estimators': 300,
        'eval_metric': 'logloss',
        'use_label_encoder': False,
        'random_state': 42,
        'early_stopping_rounds': 30,
    }

    results_long = []
    results_short = []

    for fold in range(3):
        train_start = 0
        train_end = window_size * (fold + 1)
        test_start = train_end
        test_end = min(train_end + window_size, n)
        
        if test_end <= test_start:
            break
        
        X_train = dataset.iloc[train_start:train_end][feature_cols]
        X_test = dataset.iloc[test_start:test_end][feature_cols]
        
        # Train LONG Model
        y_train_l = dataset.iloc[train_start:train_end]['target_long']
        y_test_l = dataset.iloc[test_start:test_end]['target_long']
        
        model_l = xgb.XGBClassifier(**xgb_params)
        model_l.fit(X_train, y_train_l, eval_set=[(X_test, y_test_l)], verbose=False)
        pred_l = model_l.predict(X_test)
        acc_l = accuracy_score(y_test_l, pred_l)
        results_long.append(acc_l)
        
        # Train SHORT Model
        y_train_s = dataset.iloc[train_start:train_end]['target_short']
        y_test_s = dataset.iloc[test_start:test_end]['target_short']
        
        model_s = xgb.XGBClassifier(**xgb_params)
        model_s.fit(X_train, y_train_s, eval_set=[(X_test, y_test_s)], verbose=False)
        pred_s = model_s.predict(X_test)
        acc_s = accuracy_score(y_test_s, pred_s)
        results_short.append(acc_s)
        
        print(f"  Fold {fold+1} -> Long Acc={acc_l:.3f} | Short Acc={acc_s:.3f}")

    avg_long = np.mean(results_long)
    avg_short = np.mean(results_short)
    print(f"\n  Average Long Validation Accuracy:  {avg_long:.1%}")
    print(f"  Average Short Validation Accuracy: {avg_short:.1%}")

    # 5. Full Dataset Refitting & Serialization
    print("\n[Step 5/5] Fitting final model on complete dataset and saving...")
    X_all = dataset[feature_cols]
    y_long_all = dataset['target_long']
    y_short_all = dataset['target_short']

    final_params = {k: v for k, v in xgb_params.items() if k != 'early_stopping_rounds'}

    final_long = xgb.XGBClassifier(**final_params)
    final_long.fit(X_all, y_long_all, verbose=False)

    final_short = xgb.XGBClassifier(**final_params)
    final_short.fit(X_all, y_short_all, verbose=False)

    # Save models in strategies folder
    target_model_dir = os.path.join(ROOT_DIR, 'src', 'strategies', 'momentum_scalper', 'models')
    os.makedirs(target_model_dir, exist_ok=True)

    long_path = os.path.join(target_model_dir, 'v6_long_15m_mtf.json')
    short_path = os.path.join(target_model_dir, 'v6_short_15m_mtf.json')
    features_path = os.path.join(target_model_dir, 'v6_feature_names.json')

    final_long.save_model(long_path)
    final_short.save_model(short_path)

    with open(features_path, 'w') as f:
        json.dump(feature_cols, f)

    print(f"  Long model saved:  {long_path}")
    print(f"  Short model saved: {short_path}")
    print(f"  Feature column list saved: {features_path}")

    # Inference sanity check
    last_row = X_all.iloc[-1:]
    prob_l = final_long.predict_proba(last_row)[0][1]
    prob_s = final_short.predict_proba(last_row)[0][1]
    print(f"\n  Sanity Check Predictions (last candle):")
    print(f"  Long probability:  {prob_l:.3f}")
    print(f"  Short probability: {prob_s:.3f}")

    print("\n" + "=" * 60)
    print("  MODEL TRAINING SEQUENCE COMPLETE")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
