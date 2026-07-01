import pytest
import pandas as pd
import numpy as np
from src.strategies.momentum_scalper.features.technical import calc_rsi, calc_atr, calc_adx, generate_technical_features

def test_calc_rsi():
    # Construct a price series that goes up monotonically
    prices = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25])
    rsi = calc_rsi(prices, period=5)
    
    # RSI should be high because prices only increased
    assert rsi.iloc[-1] > 90
    assert rsi.isna().sum() == 4  # NaNs in the beginning due to rolling window

def test_calc_atr():
    # Construct a DataFrame with constant high-low ranges
    df = pd.DataFrame({
        'high': [100, 102, 102, 103, 102],
        'low': [98, 98, 98, 99, 98],
        'close': [99, 100, 101, 100, 99]
    })
    atr = calc_atr(df, window=2)
    
    # All true ranges are around 4.0
    assert atr.iloc[-1] == pytest.approx(4.0)

def test_calc_adx():
    # Constant uptrend
    df = pd.DataFrame({
        'high': [100 + i for i in range(30)],
        'low': [98 + i for i in range(30)],
        'close': [99 + i for i in range(30)]
    })
    adx = calc_adx(df, period=14)
    
    # ADX should be calculated
    assert not pd.isna(adx.iloc[-1])
    assert adx.iloc[-1] > 0

def test_generate_technical_features():
    # Dummy data
    timestamps = pd.date_range(start="2026-01-01", periods=250, freq='15min')
    df = pd.DataFrame({
        'open': np.random.uniform(50000, 50500, 250),
        'high': np.random.uniform(50500, 51000, 250),
        'low': np.random.uniform(49500, 50000, 250),
        'close': np.random.uniform(50000, 50500, 250),
        'volume': np.random.uniform(10, 100, 250)
    }, index=timestamps)
    
    enriched = generate_technical_features(df, is_live=True)
    
    # Key columns must exist
    assert 'rsi_14' in enriched.columns
    assert 'sma_200' in enriched.columns
    assert 'adx_14' in enriched.columns
    assert 'atr_14' in enriched.columns
