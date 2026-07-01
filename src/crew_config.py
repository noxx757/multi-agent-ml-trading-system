"""
crew_config.py — Configuration for the 5 agents of the "Digital Hedge Fund"
==================================================================

Defines roles, goals, and constraints of each agent.
This file serves as the constitution of the multi-agent system.
"""

AGENTS = {

    "data_steward": {
        "role": "Data Steward (Data Engineer)",
        "goal": (
            "Every 15 minutes, fetch actual BTC/USDT OHLCV data from Bybit, "
            "calculate 50+ technical indicators, and forward the cleaned DataFrame "
            "to downstream agents."
        ),
        "backstory": (
            "You are a meticulous data engineer. You never miss missing values "
            "and always verify data sufficiency before calculating indicators "
            "(requires at least 200 candles for SMA200)."
        ),
        "tools": ["fetch_ohlcv", "calculate_indicators"],
        "output": "enriched_dataframe",  # Pandas DataFrame with indicators
    },

    "ml_quant": {
        "role": "ML Quant (Mathematical Predictor)",
        "goal": (
            "Receive the enriched DataFrame from Data Steward, run pre-trained "
            "XGBoost classifiers for Long and Short directions, and return "
            "Confidence Scores between 0.0 and 1.0 for each."
        ),
        "backstory": (
            "You are a quantitative statistician who relies strictly on probabilities. "
            "Your decision is purely data-driven. If confidence is below 0.5, "
            "you signal a do-not-trade state."
        ),
        "tools": ["load_xgb_model", "predict_proba"],
        "output": {
            "long_confidence": "float [0.0 - 1.0]",
            "short_confidence": "float [0.0 - 1.0]",
        },
        "models": {
            "long": "v6_long_15m_mtf.json",
            "short": "v6_short_15m_mtf.json",
        },
        "threshold": 0.60,  # Minimum confidence threshold
    },

    "sentiment_scout": {
        "role": "Sentiment Scout (Market Sentiment Intelligence)",
        "goal": (
            "Scan the Fear & Greed Index, Bybit Long/Short Account Ratio, and "
            "news headlines. Output an aggregated Sentiment Score between -1.0 "
            "(extremely bearish panic) and +1.0 (extremely bullish euphoria) using "
            "contrarian logic: extreme crowd agreement acts as a warning indicator."
        ),
        "backstory": (
            "You are a market crowd psychologist. You know that retail crowds often "
            "fail at extreme peaks. When 90% of accounts are long, you look for "
            "signs of exhaustion."
        ),
        "tools": ["fetch_fear_greed", "fetch_long_short_ratio", "score_news_llm"],
        "output": {
            "sentiment_score": "float [-1.0 to +1.0]",
            "fear_greed_index": "int [0-100]",
            "long_short_ratio": "float",
            "contrarian_signal": "str ['BUY_DIP', 'SELL_PUMP', 'NEUTRAL']",
        },
        "contrarian_rules": {
            "extreme_greed_block_long": 80,   # F&G > 80: block longs
            "extreme_fear_block_short": 20,   # F&G < 20: block shorts
            "crowd_long_threshold": 0.75,     # 75%+ long: block longs / target short
            "crowd_short_threshold": 0.25,    # 25%- long: block shorts / target long
        },
    },

    "auditor": {
        "role": "Auditor (Risk & Trend Controller)",
        "goal": (
            "Perform final structural trend validations based on robust Price Action "
            "rules derived from long-term pattern mining. Block any trade that "
            "violates basic structural safety constraints, even if models are confident."
        ),
        "backstory": (
            "You are a strict risk officer. You look purely at market structure. "
            "Taking a long position while price is trading below the SMA200 during a "
            "macro downtrend is something you will block automatically."
        ),
        "tools": ["check_sniper_rules"],
        "output": {
            "approved": "bool",
            "reason": "str",  # Reason for approval/blocking
        },
        "rules_file": "auditor_rules.py",
    },

    "risk_manager": {
        "role": "Risk & Execution Manager (Portfolio Protection)",
        "goal": (
            "Calculate optimal position size based on free margin and dynamic ATR-based "
            "stops. Place orders and manage trailing stops dynamically as market "
            "volatility shifts."
        ),
        "backstory": (
            "You are a disciplined risk control officer. You know position sizing is "
            "more important than entry precision. You ensure leverage and margins "
            "are tightly managed to prevent large capital drawdowns."
        ),
        "tools": ["calculate_atr_stops", "open_order", "update_trailing_stop"],
        "risk_rules": {
            "max_risk_pct": 0.40,          # 40% margin allocation
            "leverage": 15,                # 15x leverage
            "atr_sl_multiplier": 1.5,      # SL = 1.5 * ATR
            "atr_tp_multiplier": 2.5,      # TP = 2.5 * ATR (R:R > 1.5)
            "trailing_trigger_pct": 0.005, # Activate trailing stop at 0.5% profit
            "trailing_distance_pct": 0.003, # Trailing step of 0.3%
            "max_bars_timeout": 24,        # Force close position after 6 hours (24 candles)
        },
    },
}

ORCHESTRATOR = {
    "model": "gemini-2.0-flash",
    "decision_rules": {
        "min_ml_confidence": 0.60,       # ML confidence threshold
        "min_sentiment_score": -0.3,     # Sentiment baseline threshold
        "auditor_must_approve": True,    # Strict Auditor validation
        "memory_loss_streak_limit": 3,   # Stop trading after 3 consecutive losses
    },
    "dry_run": True,                     # Default to dry-run for safety
}
