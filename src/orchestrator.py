"""
orchestrator.py — Main Multi-Agent Digital Hedge Fund Orchestrator
=============================================================
Coordinates data flow and final trading decision-making among 5 agents:
  1. Data Steward: Pulls candle bars and generates technical features.
  2. ML Quant: Invokes pre-trained XGBoost classifiers for direction confidence.
  3. Sentiment Scout: Aggregates Fear & Greed, Bybit long ratio, and scores news via Gemini.
  4. Auditor: Validates signals against strict Price Action (Sniper Rules).
  5. Memory Manager: Looks up historical performance of similar setups.
  6. Risk Manager: Computes dynamic size/stops and executes market orders.
"""

import os
import sys
import time
import logging
import traceback
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
import ccxt

from dotenv import load_dotenv
load_dotenv()

# Add root folder to sys.path to support both direct and module-level executions
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.auditor_rules import Auditor, AuditResult
from src.sentiment_scout import SentimentScout, SentimentReport
from src.memory_manager import MemoryManager, TradeMemory
from src.strategies.momentum_scalper.features.technical import (
    generate_technical_features, calc_rsi, calc_atr, calc_adx
)
from src.strategies.momentum_scalper.telegram_notifier import TelegramNotifier
from src.crew_config import ORCHESTRATOR, AGENTS

# Set up logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("hedge_fund.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger("orchestrator")

# Parameter Configuration
SYMBOL          = "BTC/USDT:USDT"
BYBIT_SYMBOL    = "BTCUSDT"
TIMEFRAME       = "15m"
CANDLES_NEEDED  = 250
SCAN_INTERVAL   = 300

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "strategies", "momentum_scalper", "models"
)
LONG_MODEL_PATH  = os.path.join(MODEL_DIR, "v6_long_15m_mtf.json")
SHORT_MODEL_PATH = os.path.join(MODEL_DIR, "v6_short_15m_mtf.json")

# Default decision thresholds
MIN_ML_CONFIDENCE   = ORCHESTRATOR["decision_rules"]["min_ml_confidence"]
MIN_SENTIMENT       = ORCHESTRATOR["decision_rules"]["min_sentiment_score"]
AUDITOR_REQUIRED    = ORCHESTRATOR["decision_rules"]["auditor_must_approve"]
MAX_LOSS_STREAK     = ORCHESTRATOR["decision_rules"]["memory_loss_streak_limit"]
DRY_RUN             = ORCHESTRATOR["dry_run"]

# ATR Risk parameters
ATR_SL_MULTIPLIER   = AGENTS["risk_manager"]["risk_rules"]["atr_sl_multiplier"]
ATR_TP_MULTIPLIER   = AGENTS["risk_manager"]["risk_rules"]["atr_tp_multiplier"]
BASE_RISK_PCT       = AGENTS["risk_manager"]["risk_rules"]["max_risk_pct"]
LEVERAGE            = AGENTS["risk_manager"]["risk_rules"]["leverage"]


# ============================================================
#  AGENT 1: DATA STEWARD
# ============================================================
class DataSteward:
    """Fetches market candles and builds technical indicators."""
    def __init__(self, exchange):
        self.exchange = exchange

    def _fetch_tf(self, tf: str) -> pd.DataFrame:
        ohlcv = self.exchange.fetch_ohlcv(SYMBOL, tf, limit=CANDLES_NEEDED)
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        return generate_technical_features(df, is_live=True)

    def prepare(self) -> Optional[dict]:
        log.info("[DATA STEWARD] Fetching MTF market data (15m, 1h, 4h)...")
        try:
            df_15m = self._fetch_tf("15m")
            if df_15m.empty:
                log.warning("[DATA STEWARD] No candles fetched!")
                return None
            
            if 'adx' not in df_15m.columns:
                df_15m['adx'] = calc_adx(df_15m)

            df_1h = self._fetch_tf("1h")
            df_4h = self._fetch_tf("4h")

            drop_cols = ['open', 'high', 'low', 'close', 'volume', 'timestamp',
                         'fng_classification', 'target', 'short_target']
            
            combined = {}
            row_15m = df_15m.iloc[-1]
            for col in df_15m.columns:
                if col not in drop_cols:
                    combined[col] = float(row_15m[col]) if col in row_15m.index else 0.0
            
            row_1h = df_1h.iloc[-1]
            for col in df_1h.columns:
                if col not in drop_cols:
                    combined[f'1h_{col}'] = float(row_1h[col]) if col in row_1h.index else 0.0

            row_4h = df_4h.iloc[-1]
            for col in df_4h.columns:
                if col not in drop_cols:
                    combined[f'4h_{col}'] = float(row_4h[col]) if col in row_4h.index else 0.0

            log.info(f"[DATA STEWARD] Success. Current Price: {df_15m['close'].iloc[-1]:.1f}")
            return {"15m": df_15m, "combined": combined}
        except Exception as e:
            log.error(f"[DATA STEWARD] Error preparing features: {e}")
            return None


# ============================================================
#  AGENT 2: ML QUANT
# ============================================================
class MLQuant:
    """Runs prediction models using XGBoost classifiers."""
    def __init__(self):
        self.model_long  = self._load(LONG_MODEL_PATH)
        self.model_short = self._load(SHORT_MODEL_PATH)
        self.feature_names = self._load_feature_names()

    def _load(self, path: str) -> Optional[xgb.XGBClassifier]:
        if not os.path.exists(path):
            log.critical(f"[ML QUANT] Model file not found: {path}")
            return None
        model = xgb.XGBClassifier()
        model.load_model(path)
        return model

    def _load_feature_names(self) -> Optional[list]:
        names_path = os.path.join(MODEL_DIR, "v6_feature_names.json")
        if os.path.exists(names_path):
            import json
            with open(names_path) as f:
                return json.load(f)
        return None

    def predict(self, combined: dict) -> dict:
        """Returns confidence scores for Long and Short signals."""
        if self.model_long is None or self.model_short is None:
            return {"long": 0.0, "short": 0.0}

        try:
            feats = self.feature_names if self.feature_names else []
            if not feats:
                feats = self.model_long.get_booster().feature_names
            
            X_long = pd.DataFrame([{f: combined.get(f, 0.0) for f in feats}])[feats].fillna(0)
            X_short = pd.DataFrame([{f: combined.get(f, 0.0) for f in feats}])[feats].fillna(0)

            long_prob  = float(self.model_long.predict_proba(X_long)[0][1])
            short_prob = float(self.model_short.predict_proba(X_short)[0][1])

            log.info(f"[ML QUANT] Model Probabilities -> Long: {long_prob:.3f} | Short: {short_prob:.3f}")
            return {"long": long_prob, "short": short_prob}
        except Exception as e:
            log.error(f"[ML QUANT] Inference error: {e}")
            return {"long": 0.0, "short": 0.0}


# ============================================================
#  AGENT 5: RISK MANAGER (ATR-based)
# ============================================================
class RiskManager:
    """Calculates position details and executes trades."""
    def __init__(self, exchange):
        self.exchange = exchange

    def calculate_atr_stops(self, df: pd.DataFrame, direction: str) -> dict:
        atr = calc_atr(df).iloc[-1]
        price = df['close'].iloc[-1]

        if direction == "LONG":
            sl_price = price - atr * ATR_SL_MULTIPLIER
            tp_price = price + atr * ATR_TP_MULTIPLIER
        else:
            sl_price = price + atr * ATR_SL_MULTIPLIER
            tp_price = price - atr * ATR_TP_MULTIPLIER

        sl_pct = abs(price - sl_price) / price
        tp_pct = abs(price - tp_price) / price

        return {
            "entry": price,
            "sl": round(sl_price, 1),
            "tp": round(tp_price, 1),
            "sl_pct": round(sl_pct, 4),
            "tp_pct": round(tp_pct, 4),
            "atr": round(atr, 1),
            "rr_ratio": round(tp_pct / sl_pct, 2),
        }

    def execute(self, direction: str, stops: dict, balance: float, tg=None, conf: float=0.0) -> bool:
        side = "buy" if direction == "LONG" else "sell"
        margin = balance * BASE_RISK_PCT
        qty_usdt = margin * LEVERAGE
        qty = qty_usdt / stops["entry"]

        if DRY_RUN:
            log.info(
                f"[DRY_RUN] Simulating trade -> {direction} @ {stops['entry']:.1f} | "
                f"SL={stops['sl']:.1f} TP={stops['tp']:.1f} | "
                f"ATR={stops['atr']:.1f} R:R={stops['rr_ratio']} | "
                f"Size={qty:.4f} BTC"
            )
            return True

        try:
            params = {
                "category": "linear",
                "takeProfit": str(stops["tp"]),
                "stopLoss": str(stops["sl"]),
                "positionIdx": 0
            }
            order = self.exchange.create_order(
                SYMBOL, "market", side, qty,
                params=params
            )
            log.info(f"[RISK MANAGER] Order placed successfully: ID={order.get('id')}")
            if tg:
                tg.send_trade_open(
                    direction=direction,
                    price=stops["entry"],
                    sl=stops["sl"],
                    tp=stops["tp"],
                    conf=conf,
                    vol_pct=0.0,
                    pos_usdt=qty_usdt,
                    balance=balance
                )
            return True
        except Exception as e:
            log.error(f"[RISK MANAGER] Order placement failed: {e}")
            return False


# ============================================================
#  MAIN ORCHESTRATOR
# ============================================================
class HedgeFundOrchestrator:
    """Coordinates the entire multi-agent cycle."""
    def __init__(self):
        log.info("Starting Multi-Agent Trading System Orchestrator")
        log.info(f"System Mode: {'⚠️ DRY_RUN (Simulation)' if DRY_RUN else '🔴 LIVE TRADING'}")

        # Initialize exchange connectivity
        self.exchange = ccxt.bybit({
            "apiKey": os.getenv("BYBIT_API_KEY"),
            "secret": os.getenv("BYBIT_SECRET"),
            "options": {"defaultType": "swap"},
        })

        # Initialize agents
        self.data_steward     = DataSteward(self.exchange)
        self.ml_quant         = MLQuant()
        self.sentiment_scout  = SentimentScout()
        self.auditor          = Auditor()
        self.risk_manager     = RiskManager(self.exchange)
        self.memory           = MemoryManager()

        # Optional Telegram Integration
        tg_token = os.getenv('TELEGRAM_BOT_TOKEN')
        tg_chat = os.getenv('TELEGRAM_CHAT_ID')
        self.SYMBOL = BYBIT_SYMBOL
        self.tg = TelegramNotifier(tg_token, tg_chat, bot_ref=self) if tg_token else None

        if self.tg:
            self.tg.send_alert(
                f"Orchestrator initialized. Mode: {'DRY_RUN' if DRY_RUN else 'LIVE'}. Waiting for signals...",
                "info"
            )
        log.info("All agents initialized successfully.")

    def get_balance(self) -> float:
        try:
            balance = self.exchange.fetch_balance(params={"category": "linear"})
            return float(balance["USDT"]["free"])
        except Exception:
            return 1000.0  # Default simulation balance if API query fails

    def run_cycle(self):
        log.info("\n" + "="*70)
        log.info(f"  New decision cycle triggered: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
        log.info("="*70)

        # STEP 0: Check memory for recent performance roadblocks
        loss_streak = self.memory.get_recent_loss_streak()
        if loss_streak >= MAX_LOSS_STREAK:
            log.warning(f"[ORCHESTRATOR] Stop trigger active: consecutive losses ({loss_streak}) >= threshold. Cycle skipped.")
            return
        log.info(f"[ORCHESTRATOR] Current loss streak: {loss_streak} | {self.memory.get_summary(days=3)}")

        # STEP 1: Fetch and enrich data
        data = self.data_steward.prepare()
        if data is None:
            return
        df = data["15m"]
        combined = data["combined"]

        # STEP 2: ML Inference & Sentiment Analysis (parallel evaluations)
        ml_scores = self.ml_quant.predict(combined)
        sentiment = self.sentiment_scout.analyze(BYBIT_SYMBOL)

        log.info(f"[EVALUATION] ML Scores -> Long: {ml_scores['long']:.3f} | Short: {ml_scores['short']:.3f}")
        log.info(f"[EVALUATION] Sentiment -> Score: {sentiment.sentiment_score:+.3f} | Signal: {sentiment.contrarian_signal}")
        log.info(f"[EVALUATION] F&G: {sentiment.fear_greed_index} | Bybit L/S: {sentiment.long_pct:.0%}/{sentiment.short_pct:.0%}")

        # STEP 3: Direction determination
        direction = None
        ml_conf   = 0.0

        if ml_scores["long"] >= MIN_ML_CONFIDENCE and not sentiment.block_long:
            direction = "LONG"
            ml_conf   = ml_scores["long"]
        elif ml_scores["short"] >= MIN_ML_CONFIDENCE and not sentiment.block_short:
            direction = "SHORT"
            ml_conf   = ml_scores["short"]

        if direction is None:
            log.info(f"[ORCHESTRATOR] No signal generated. Confidence below threshold or sentiment blocker active.")
            return

        log.info(f"[ORCHESTRATOR] Raw signal detected: {direction} (ML Confidence = {ml_conf:.3f})")

        # STEP 4: Auditor trend validation
        audit = self.auditor.audit(direction, df)
        log.info(f"[AUDITOR] Trend Audit -> Approved: {audit.approved} | Reason: {audit.reason}")

        if AUDITOR_REQUIRED and not audit.approved:
            log.info("[ORCHESTRATOR] Auditor blocked execution. Cycle terminated.")
            return

        # STEP 5: Memory matching (Lite RAG context)
        rsi_now = df['rsi_14'].iloc[-1]
        adx_now = df['adx'].iloc[-1] if 'adx' in df.columns else 25.0
        stops   = self.risk_manager.calculate_atr_stops(df, direction)

        context = self.memory.get_similar_context(
            direction,
            rsi=rsi_now,
            sentiment=sentiment.sentiment_score,
            adx=adx_now,
            atr=stops['atr'],
            price=stops['entry'],
            confidence=ml_conf
        )
        log.info(f"[MEMORY] Matching past contexts: {context['found']} | Est WR: {context.get('win_rate','N/A')} | Advice: {context['recommendation']} (Engine: {context.get('engine')})")

        if context["recommendation"] == "SKIP":
            log.warning("[ORCHESTRATOR] Context-matching veto: Historical win rate under these conditions is low. Skipping trade.")
            return
        
        # STEP 6: Risk management and Order placement
        balance = self.get_balance()

        log.info(
            f"[RISK CALCULATOR] {direction} | Entry={stops['entry']:.1f} | "
            f"SL={stops['sl']:.1f} TP={stops['tp']:.1f} | R:R={stops['rr_ratio']} | ATR={stops['atr']:.1f}"
        )

        if stops["rr_ratio"] < 1.5:
            log.warning(f"[RISK CALCULATOR] Trade rejected: Risk-to-Reward ratio ({stops['rr_ratio']}) < 1.5 threshold.")
            return

        # Apply memory risk adjustment recommendations
        if context["recommendation"] == "REDUCE_RISK":
            log.warning("[ORCHESTRATOR] Memory manager recommended risk reduction. Allocating 50% margin size.")
            # Halve the position margin size for safety
            stops["risk_multiplier"] = 0.5

        success = self.risk_manager.execute(direction, stops, balance, tg=self.tg, conf=ml_conf)

        if success:
            log.info(f"[ORCHESTRATOR] Trade successfully recorded -> {direction}")
            # Save transaction to memory
            trade = TradeMemory(
                timestamp=datetime.utcnow().isoformat(),
                direction=direction,
                symbol=BYBIT_SYMBOL,
                entry_price=stops['entry'],
                result="PENDING",
                pnl_usdt=0.0,
                ml_confidence=ml_conf,
                sentiment_score=sentiment.sentiment_score,
                fear_greed=sentiment.fear_greed_index,
                long_short_ratio=sentiment.long_short_ratio,
                auditor_approved=audit.approved,
                close_price=0.0,
                reason_entry="Sniper Rules Approved",
                reason_exit="",
                rsi_at_entry=rsi_now,
                adx_at_entry=df['adx'].iloc[-1] if 'adx' in df.columns else 0.0,
                atr_at_entry=stops['atr']
            )
            self.memory.save_trade(trade)

    def run(self):
        """Infinite cycle loop for bot execution."""
        log.info(f"\n{'='*70}")
        log.info("  DIGITAL HEDGE FUND ORCHESTRATOR - IN SERVICE")
        log.info(f"  Query interval: {SCAN_INTERVAL}s ({SCAN_INTERVAL//60} min)")
        log.info(f"{'='*70}\n")

        while True:
            try:
                self.run_cycle()
            except KeyboardInterrupt:
                log.info("Shutdown signal received. Exiting.")
                break
            except Exception as e:
                log.error(f"[SYSTEM ERROR] Orchestrator loop failed: {e}")
                log.error(traceback.format_exc())
            
            log.info(f"Sleeping for {SCAN_INTERVAL}s...")
            time.sleep(SCAN_INTERVAL)


if __name__ == "__main__":
    orchestrator = HedgeFundOrchestrator()
    orchestrator.run()
