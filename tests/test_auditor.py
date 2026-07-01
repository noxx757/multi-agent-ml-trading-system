import pytest
import pandas as pd
from src.auditor_rules import Auditor

def test_auditor_long_approval():
    auditor = Auditor()
    
    # Mock data satisfying all Sniper LONG conditions:
    # 1. Close > SMA50 AND Close > SMA200
    # 2. RSI < 70
    # 3. ADX > 20
    # 4. Bollinger Band Width > 1% (0.01)
    test_df = pd.DataFrame([{
        'close': 80000.0,
        'sma_50': 78000.0,
        'sma_200': 75000.0,
        'rsi_14': 55.0,
        'adx': 25.0,
        'bb_up': 82000.0,
        'bb_low': 77000.0,
    }])
    
    result = auditor.audit("LONG", test_df)
    assert result.approved is True
    assert "All Sniper LONG conditions met" in result.reason

def test_auditor_long_rejection():
    auditor = Auditor()
    
    # Violates SMA200 rule (price below SMA200)
    test_df = pd.DataFrame([{
        'close': 70000.0,
        'sma_50': 72000.0,
        'sma_200': 75000.0,
        'rsi_14': 45.0,
        'adx': 25.0,
        'bb_up': 72000.0,
        'bb_low': 68000.0,
    }])
    
    result = auditor.audit("LONG", test_df)
    assert result.approved is False
    assert "BLOCK: Price is below SMA200" in result.reason

def test_auditor_short_approval():
    auditor = Auditor()
    
    # Mock data satisfying all Sniper SHORT conditions:
    # 1. Close < SMA50 AND Close < SMA200
    # 2. RSI > 30
    # 3. ADX > 20
    # 4. Bollinger Band Width > 1% (0.01)
    test_df = pd.DataFrame([{
        'close': 60000.0,
        'sma_50': 62000.0,
        'sma_200': 65000.0,
        'rsi_14': 45.0,
        'adx': 25.0,
        'bb_up': 62000.0,
        'bb_low': 58000.0,
    }])
    
    result = auditor.audit("SHORT", test_df)
    assert result.approved is True
    assert "All Sniper SHORT conditions met" in result.reason
