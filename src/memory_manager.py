"""
memory_manager.py — Long-term System Memory (Dual SQLite & ChromaDB Vector RAG Engine)
====================================================================================
Stores details of historical executions and associated market features.
Uses ChromaDB for vector similarity searches to locate past market states,
with a automatic graceful fallback to SQLite range queries if ChromaDB is unavailable.

Storage:
  - SQLite: structured execution logs and streak analytics.
  - ChromaDB: local vector database storing market state coordinates.
"""

import sqlite3
import os
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from typing import Optional

# Graceful ChromaDB import fallback
try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trading_memory.db")


@dataclass
class TradeMemory:
    """Represents a single trade memory record"""
    timestamp: str
    direction: str          # LONG / SHORT
    symbol: str
    entry_price: float
    result: str             # WIN / LOSS / TIMEOUT / PENDING
    pnl_usdt: float
    ml_confidence: float
    sentiment_score: float
    fear_greed: int
    long_short_ratio: float
    auditor_approved: bool
    close_price: float
    reason_entry: str       # Description of entry trigger
    reason_exit: str        # Description of exit trigger
    
    # Key technical indicators at entry
    rsi_at_entry: float
    adx_at_entry: float
    atr_at_entry: float


class MemoryManager:
    """
    RAG-based long-term execution memory manager.
    Coordinates local SQLite transaction logging and ChromaDB cosine vector search.
    """

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_db()

        # Initialize ChromaDB Vector collection if available
        self.chroma_client = None
        self.collection = None
        
        if CHROMA_AVAILABLE:
            try:
                # Initialize persistent storage in the project root
                chroma_path = os.path.join(os.path.dirname(self.db_path), "chroma_db")
                self.chroma_client = chromadb.PersistentClient(path=chroma_path)
                self.collection = self.chroma_client.get_or_create_collection(
                    name="trades_collection",
                    metadata={"hnsw:space": "cosine"}
                )
                print("[MEMORY] ChromaDB Vector store initialized successfully.")
            except Exception as e:
                print(f"[MEMORY] Failed to initialize ChromaDB collection: {e}. Falling back to SQLite only.")
                self.chroma_client = None
                self.collection = None

    def _init_db(self):
        """Initializes SQLite database schema if not exists"""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                direction TEXT,
                symbol TEXT,
                entry_price REAL,
                result TEXT,
                pnl_usdt REAL,
                ml_confidence REAL,
                sentiment_score REAL,
                fear_greed INTEGER,
                long_short_ratio REAL,
                auditor_approved INTEGER,
                close_price REAL,
                reason_entry TEXT,
                reason_exit TEXT,
                rsi_at_entry REAL,
                adx_at_entry REAL,
                atr_at_entry REAL
            )
        """)
        self.conn.commit()

    def _compute_embedding(self, trade: TradeMemory) -> list[float]:
        """Computes a normalized 5-dimensional market state embedding vector."""
        rsi_norm = (trade.rsi_at_entry / 100.0) if trade.rsi_at_entry is not None else 0.5
        adx_norm = (trade.adx_at_entry / 100.0) if trade.adx_at_entry is not None else 0.2
        sentiment = trade.sentiment_score if trade.sentiment_score is not None else 0.0
        vol = (trade.atr_at_entry / trade.entry_price) if (trade.entry_price and trade.entry_price > 0) else 0.0
        conf = trade.ml_confidence if trade.ml_confidence is not None else 0.5
        
        return [
            float(rsi_norm),
            float(adx_norm),
            float(sentiment),
            float(vol),
            float(conf)
        ]

    def save_trade(self, trade: TradeMemory):
        """Saves or updates a trade record in both SQLite and ChromaDB."""
        # 1. Save to SQLite
        data = asdict(trade)
        data['auditor_approved'] = int(data['auditor_approved'])
        cols = ", ".join(data.keys())
        placeholders = ", ".join(["?" for _ in data])
        
        self.conn.execute(
            f"INSERT INTO trades ({cols}) VALUES ({placeholders})",
            list(data.values())
        )
        self.conn.commit()
        print(f"[MEMORY] SQLite trade logged: {trade.direction} | Result: {trade.result} | PnL: {trade.pnl_usdt:+.2f}$")

        # 2. Save/Upsert to ChromaDB
        if self.collection is not None:
            try:
                trade_id = f"{trade.timestamp}_{trade.direction}"
                embedding = self._compute_embedding(trade)
                metadata = {
                    "result": trade.result,
                    "pnl_usdt": float(trade.pnl_usdt),
                    "direction": trade.direction,
                    "timestamp": trade.timestamp
                }
                self.collection.upsert(
                    ids=[trade_id],
                    embeddings=[embedding],
                    metadatas=[metadata]
                )
                print(f"[MEMORY] ChromaDB Vector upserted: ID={trade_id}")
            except Exception as e:
                print(f"[MEMORY] Failed to upsert vector into ChromaDB: {e}")

    def get_recent_loss_streak(self, symbol: str = "BTC/USDT", days: int = 7) -> int:
        """Retrieves consecutive loss count within the last N days from SQLite."""
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
        rows = self.conn.execute(
            """SELECT result FROM trades 
               WHERE symbol=? AND timestamp > ? 
               ORDER BY timestamp DESC LIMIT 10""",
            (symbol, cutoff)
        ).fetchall()

        streak = 0
        for row in rows:
            if row[0] == "LOSS":
                streak += 1
            else:
                break
        return streak

    def get_similar_context(self, direction: str, rsi: float, sentiment: float,
                            adx: float = 25.0, atr: float = 100.0, price: float = 60000.0,
                            confidence: float = 0.60, lookback_days: int = 14) -> dict:
        """
        Retrieves matching historical contexts.
        Attempts ChromaDB vector similarity search first, falling back to SQLite if needed.
        """
        # --- PATH A: ChromaDB Vector Similarity Search ---
        if self.collection is not None and self.collection.count() > 0:
            try:
                query_vector = [
                    float(rsi / 100.0),
                    float(adx / 100.0),
                    float(sentiment),
                    float(atr / price) if price > 0 else 0.0,
                    float(confidence)
                ]
                
                results = self.collection.query(
                    query_embeddings=[query_vector],
                    n_results=min(5, self.collection.count()),
                    where={"direction": direction}
                )

                metadatas = results.get('metadatas', [[]])[0]
                # Filter out PENDING trades to prevent performance skewing
                completed_metadatas = [m for m in metadatas if m.get("result") != "PENDING"]
                
                if completed_metadatas:
                    total = len(completed_metadatas)
                    wins = sum(1 for m in completed_metadatas if m.get("result") == "WIN")
                    avg_pnl = sum(m.get("pnl_usdt", 0.0) for m in completed_metadatas) / total
                    win_rate = wins / total

                    recommendation = "PROCEED"
                    if win_rate < 0.4 and total >= 3:
                        recommendation = "REDUCE_RISK"
                    if win_rate < 0.25 and total >= 3:
                        recommendation = "SKIP"

                    return {
                        "found": total,
                        "win_rate": round(win_rate, 2),
                        "avg_pnl": round(avg_pnl, 2),
                        "wins": wins,
                        "losses": total - wins,
                        "recommendation": recommendation,
                        "engine": "ChromaDB"
                    }
            except Exception as e:
                print(f"[MEMORY] ChromaDB similarity search failed: {e}. Falling back to SQLite...")

        # --- PATH B: SQLite Heuristic Range Matching Fallback ---
        cutoff = (datetime.utcnow() - timedelta(days=lookback_days)).isoformat()
        rows = self.conn.execute(
            """SELECT result, pnl_usdt, ml_confidence, fear_greed
               FROM trades 
               WHERE direction=? 
                 AND result != 'PENDING'
                 AND timestamp > ?
                 AND rsi_at_entry BETWEEN ? AND ?
                 AND sentiment_score BETWEEN ? AND ?""",
            (direction, cutoff,
             rsi - 10, rsi + 10,
             sentiment - 0.3, sentiment + 0.3)
        ).fetchall()

        if not rows:
            return {"found": 0, "win_rate": None, "avg_pnl": None, "recommendation": "NO_DATA", "engine": "SQLite"}

        total = len(rows)
        wins = sum(1 for r in rows if r[0] == "WIN")
        avg_pnl = sum(r[1] for r in rows) / total
        win_rate = wins / total

        recommendation = "PROCEED"
        if win_rate < 0.4 and total >= 3:
            recommendation = "REDUCE_RISK"
        if win_rate < 0.25 and total >= 3:
            recommendation = "SKIP"

        return {
            "found": total,
            "win_rate": round(win_rate, 2),
            "avg_pnl": round(avg_pnl, 2),
            "wins": wins,
            "losses": total - wins,
            "recommendation": recommendation,
            "engine": "SQLite"
        }

    def get_summary(self, days: int = 7) -> str:
        """Generates performance summary for Orchestrator monitoring"""
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
        rows = self.conn.execute(
            """SELECT direction, result, pnl_usdt FROM trades 
               WHERE timestamp > ? ORDER BY timestamp DESC""",
            (cutoff,)
        ).fetchall()

        if not rows:
            return f"[MEMORY] No trade logs available for the last {days} days."

        total = len(rows)
        wins = sum(1 for r in rows if r[1] == "WIN")
        total_pnl = sum(r[2] for r in rows)
        loss_streak = self.get_recent_loss_streak()

        return (
            f"[MEMORY SUMMARY ({days}d)] "
            f"Trades: {total} | WR: {wins/total:.0%} | "
            f"PnL: {total_pnl:+.2f}$ | "
            f"Consecutive Losses: {loss_streak}"
        )


# ============================================================
#  Self-test logic
# ============================================================
if __name__ == "__main__":
    # Tests clean in-memory initialization
    mem = MemoryManager(":memory:")
    
    # Save a series of test records
    for res, pnl in [("WIN", 120.0), ("LOSS", -80.0), ("LOSS", -90.0)]:
        trade = TradeMemory(
            timestamp=datetime.utcnow().isoformat(),
            direction="LONG",
            symbol="BTC/USDT",
            entry_price=64000.0,
            result=res,
            pnl_usdt=pnl,
            ml_confidence=0.65,
            sentiment_score=0.2,
            fear_greed=55,
            long_short_ratio=1.1,
            auditor_approved=True,
            close_price=64500.0,
            reason_entry="Test Sniper Entry",
            reason_exit="Target Trigger",
            rsi_at_entry=60.0,
            adx_at_entry=24.0,
            atr_at_entry=500.0
        )
        mem.save_trade(trade)

    print(f"\nRecent Loss Streak: {mem.get_recent_loss_streak('BTC/USDT')}")
    print(f"Context Query: {mem.get_similar_context('LONG', rsi=62.0, sentiment=0.1)}")
    print(f"Summary: {mem.get_summary()}\n")
