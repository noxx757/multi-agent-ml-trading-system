import pytest
import os
from datetime import datetime
from src.memory_manager import MemoryManager, TradeMemory, CHROMA_AVAILABLE

def test_memory_sqlite_logging():
    # Use in-memory SQLite for testing
    mem = MemoryManager(db_path=":memory:")
    
    trade = TradeMemory(
        timestamp=datetime.utcnow().isoformat(),
        direction="LONG",
        symbol="BTC/USDT",
        entry_price=60000.0,
        result="WIN",
        pnl_usdt=150.0,
        ml_confidence=0.68,
        sentiment_score=0.2,
        fear_greed=55,
        long_short_ratio=1.2,
        auditor_approved=True,
        close_price=61000.0,
        reason_entry="Test trigger",
        reason_exit="TP",
        rsi_at_entry=55.0,
        adx_at_entry=24.0,
        atr_at_entry=600.0
    )
    
    # Save trade to SQLite
    mem.save_trade(trade)
    
    # Check streak calculation
    streak = mem.get_recent_loss_streak("BTC/USDT")
    assert streak == 0  # Since it's a WIN trade

def test_memory_streak_calculation():
    from datetime import timedelta
    mem = MemoryManager(db_path=":memory:")
    
    # Insert 3 losses and 1 win with deterministic increasing timestamps
    base_time = datetime.utcnow()
    for i, (result, pnl) in enumerate([("LOSS", -50), ("LOSS", -60), ("LOSS", -40), ("WIN", 100)]):
        trade = TradeMemory(
            timestamp=(base_time + timedelta(seconds=i)).isoformat(),
            direction="LONG",
            symbol="BTC/USDT",
            entry_price=60000.0,
            result=result,
            pnl_usdt=pnl,
            ml_confidence=0.65,
            sentiment_score=0.1,
            fear_greed=50,
            long_short_ratio=1.0,
            auditor_approved=True,
            close_price=59500.0,
            reason_entry="test",
            reason_exit="exit",
            rsi_at_entry=50.0,
            adx_at_entry=20.0,
            atr_at_entry=500.0
        )
        mem.save_trade(trade)
        
    # Streak should be 0 because the last one was a WIN
    assert mem.get_recent_loss_streak("BTC/USDT") == 0
    
    # Insert one more loss at T+4s
    trade.timestamp = (base_time + timedelta(seconds=4)).isoformat()
    trade.result = "LOSS"
    trade.pnl_usdt = -50.0
    mem.save_trade(trade)
    
    # Streak should now be 1
    assert mem.get_recent_loss_streak("BTC/USDT") == 1

def test_chromadb_fallback_and_search():
    # Verify memory manager handles ChromaDB correctly
    mem = MemoryManager(db_path=":memory:")
    
    # Query should run successfully on empty database or fallback to SQLite
    context = mem.get_similar_context(
        direction="LONG",
        rsi=52.0,
        sentiment=0.1,
        adx=22.0,
        atr=500.0,
        price=60000.0,
        confidence=0.62
    )
    
    # Standard SQLite/Chroma return format
    assert "found" in context
    assert "win_rate" in context
    assert "recommendation" in context
    assert "engine" in context
