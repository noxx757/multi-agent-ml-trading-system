"""
technical.py — Technical Feature Engineering
===========================================
Implements vector calculations for technical indicators (RSI, EMA, Bollinger, ATR, ADX, Stochastic RSI).
Designed for offline model training and real-time inference.
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger('feature_eng')


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculates Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))


def calc_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
    """Calculates Moving Average Convergence Divergence (MACD)."""
    exp1 = series.ewm(span=fast, adjust=False).mean()
    exp2 = series.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    return macd, signal_line, hist


def calc_stoch_rsi(series: pd.Series, rsi_period: int = 14, stoch_period: int = 14, k_smooth: int = 3, d_smooth: int = 3) -> tuple:
    """Calculates Stochastic RSI."""
    rsi = calc_rsi(series, rsi_period)
    stoch_rsi = (rsi - rsi.rolling(stoch_period).min()) / \
                (rsi.rolling(stoch_period).max() - rsi.rolling(stoch_period).min() + 1e-8)
    k = stoch_rsi.rolling(k_smooth).mean() * 100
    d = k.rolling(d_smooth).mean()
    return k, d


def calc_bollinger(series: pd.Series, window: int = 20, num_std: int = 2) -> tuple:
    """Calculates Bollinger Bands (upper, rolling mean, lower)."""
    rolling_mean = series.rolling(window=window).mean()
    rolling_std = series.rolling(window=window).std()
    upper_band = rolling_mean + (rolling_std * num_std)
    lower_band = rolling_mean - (rolling_std * num_std)
    return upper_band, rolling_mean, lower_band


def calc_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Calculates Average True Range (ATR)."""
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    return true_range.rolling(window).mean()


def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculates Average Directional Index (ADX) to determine trend strength."""
    high_diff = df['high'].diff()
    low_diff = df['low'].diff()
    
    pos_dm = np.where((high_diff > 0) & (high_diff > -low_diff), high_diff, 0)
    neg_dm = np.where((low_diff < 0) & (-low_diff > high_diff), -low_diff, 0)
    
    atr = calc_atr(df, period)
    atr = np.where(atr == 0, 1e-8, atr)
    
    pos_di = 100 * (pd.Series(pos_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / atr)
    neg_di = 100 * (pd.Series(neg_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / atr)
    
    dx = 100 * np.abs(pos_di - neg_di) / (pos_di + neg_di + 1e-8)
    adx = dx.ewm(alpha=1/period, adjust=False).mean()
    return adx


def detect_cycle(df: pd.DataFrame) -> np.ndarray:
    """
    Detects macro halving cycle drawdowns (e.g. 75-85% correction from 500-candle highs).
    Returns binary flags (1 if in bottom drawdown phase, else 0).
    """
    if len(df) < 1000:
        return np.zeros(len(df))
        
    period = 48000 if len(df) > 48000 else len(df)
    rolling_max = df['high'].rolling(window=period, min_periods=1000).max()
    drawdown = (df['close'] - rolling_max) / (rolling_max + 1e-8)
    is_bottom = (drawdown <= -0.75) & (drawdown >= -0.85)
    return is_bottom.astype(int)


def calculate_lookahead_target(df: pd.DataFrame, tp_pct: float = 3.0, sl_pct: float = 1.5, timeout: int = 48) -> np.ndarray:
    """
    Calculates target labels offline based on lookahead outcomes (win/loss before timeout).
    For training models without leakage.
    """
    targets = np.full(len(df), np.nan)
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    
    for i in range(len(df)):
        if i > len(df) - timeout - 1:
            break
            
        entry_price = closes[i]
        tp_price = entry_price * (1 + tp_pct / 100.0)
        sl_price = entry_price * (1 - sl_pct / 100.0)
        
        target = 0
        for j in range(1, timeout + 1):
            fut_high = highs[i + j]
            fut_low = lows[i + j]
            
            # Stop loss checked first (conservative)
            if fut_low <= sl_price:
                target = 0
                break
                
            if fut_high >= tp_price:
                target = 1
                break
                
        targets[i] = target
        
    return targets


def generate_technical_features(df: pd.DataFrame, is_live: bool = False) -> pd.DataFrame:
    """Computes technical indicator feature matrix."""
    new_df = df.copy()
    
    # 1. Return rates
    new_df['return_1'] = new_df['close'].pct_change(1)
    new_df['return_3'] = new_df['close'].pct_change(3)
    new_df['return_5'] = new_df['close'].pct_change(5)
    
    # 2. Moving averages
    for window in [9, 21, 50, 200]:
        new_df[f'sma_{window}'] = new_df['close'].rolling(window=window).mean()
        new_df[f'ema_{window}'] = new_df['close'].ewm(span=window, adjust=False).mean()
        
    # 3. RSI
    new_df['rsi_14'] = calc_rsi(new_df['close'], period=14)
    
    # 4. MACD
    macd, signal, hist = calc_macd(new_df['close'])
    new_df['macd'] = macd
    new_df['macd_signal'] = signal
    new_df['macd_hist'] = hist
    
    # 5. Bollinger Bands
    up, mid, low = calc_bollinger(new_df['close'])
    new_df['bb_up'] = up
    new_df['bb_mid'] = mid
    new_df['bb_low'] = low
    new_df['bb_width'] = (up - low) / (mid + 1e-8)
    new_df['bb_pct'] = (new_df['close'] - low) / (up - low + 1e-8)
    
    # 6. Average True Range
    new_df['atr_14'] = calc_atr(new_df)
    new_df['volatility_20'] = new_df['return_1'].rolling(20).std()
    
    # 7. Volume anomalies
    new_df['vol_sma_20'] = new_df['volume'].rolling(20).mean()
    new_df['vol_anomaly'] = new_df['volume'] / (new_df['vol_sma_20'] + 1e-8)
    
    # 8. ADX (trend strength)
    new_df['adx_14'] = calc_adx(new_df, period=14)

    # 9. Stochastic RSI
    stoch_k, stoch_d = calc_stoch_rsi(new_df['close'])
    new_df['stoch_rsi_k'] = stoch_k
    new_df['stoch_rsi_d'] = stoch_d

    # 10. MACD Histogram Slope
    new_df['macd_hist_slope'] = new_df['macd_hist'].diff()

    # 11. Cycle flags
    new_df['cycle_drop_flag'] = detect_cycle(new_df)
    
    if not is_live:
        new_df['target'] = calculate_lookahead_target(new_df, tp_pct=1.2, sl_pct=0.6, timeout=48)
        new_df['short_target'] = calculate_lookahead_target(
            new_df.assign(
                high=new_df['low'] * 2 - new_df['high'],  
                low=new_df['high'] * 2 - new_df['low'],
                close=new_df['close']
            ),
            tp_pct=1.2, sl_pct=0.6, timeout=48
        )
        new_df.dropna(subset=['target', 'short_target'], inplace=True)
        
    new_df.dropna(inplace=True)
    return new_df
