"""
sentiment_scout.py — Sentiment Intelligence Agent
=================================================
Analyzes:
  1. Fear & Greed Index (alternative.me API)
  2. Long/Short Account Ratio (Bybit API)
  3. News Headlines (scored via Gemini 2.0 Flash)

Applies contrarian sentiment filters:
  - Excessive crowd greed (F&G > 75 or Long Ratio > 70%) -> restricts LONG trades.
  - Extreme crowd fear (F&G < 25 or Long Ratio < 30%) -> restricts SHORT trades.
"""

import requests
import os
import json
from dataclasses import dataclass
from typing import Optional

try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    try:
        import google.generativeai as genai
        GEMINI_AVAILABLE = True
    except ImportError:
        GEMINI_AVAILABLE = False


@dataclass
class SentimentReport:
    fear_greed_index: int          # 0-100
    fear_greed_label: str          # Extreme Fear, Fear, Neutral, Greed, Extreme Greed
    long_short_ratio: float        # Ratio of Longs vs Shorts
    long_pct: float                # % of traders in long
    short_pct: float               # % of traders in short
    news_score: float              # -1.0 (bearish) to +1.0 (bullish) from Gemini
    sentiment_score: float         # Aggregated sentiment index
    contrarian_signal: str         # BUY_DIP / SELL_PUMP / NEUTRAL
    block_long: bool               # Prevent going long
    block_short: bool              # Prevent going short
    reasoning: str                 # Explanation of the results reasoning


class SentimentScout:
    """
    Scouts market sentiment and scores news using Google's Gemini models.
    Blocks directional trades based on crowd sentiment extremes.
    """

    def __init__(self, gemini_api_key: Optional[str] = None):
        self.api_key = gemini_api_key or os.getenv("GOOGLE_API_KEY")
        if GEMINI_AVAILABLE and self.api_key:
            try:
                # Support both new google.genai and legacy google.generativeai SDKs
                if hasattr(genai, 'configure'):
                    genai.configure(api_key=self.api_key)
                    self.llm = genai.GenerativeModel("gemini-2.0-flash")
                else:
                    # new google-genai client
                    self.llm = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"[SENTIMENT] Failed to initialize Gemini client: {e}")
                self.llm = None
        else:
            self.llm = None

        # Contrarian thresholds
        self.extreme_greed_threshold = 75
        self.extreme_fear_threshold = 25
        self.crowd_long_threshold = 0.70
        self.crowd_short_threshold = 0.30

    def fetch_fear_greed(self) -> tuple[int, str]:
        """Fetches Fear & Greed Index from alternative.me API"""
        try:
            resp = requests.get(
                "https://api.alternative.me/fng/?limit=1",
                timeout=10
            )
            data = resp.json()["data"][0]
            value = int(data["value"])
            label = data["value_classification"]
            return value, label
        except Exception as e:
            print(f"[SENTIMENT] F&G Fetch Error: {e}")
            return 50, "Neutral"  # Fallback

    def fetch_long_short_ratio(self, symbol: str = "BTCUSDT") -> tuple[float, float, float]:
        """
        Fetches Long/Short Account Ratio from Bybit API.
        Returns: (ratio, buy_ratio, sell_ratio)
        """
        try:
            url = "https://api.bybit.com/v5/market/account-ratio"
            params = {
                "category": "linear",
                "symbol": symbol,
                "period": "1h",
                "limit": 1,
            }
            resp = requests.get(url, params=params, timeout=10)
            data = resp.json()

            if data.get("retCode") == 0 and data["result"]["list"]:
                item = data["result"]["list"][0]
                buy_ratio = float(item["buyRatio"])
                sell_ratio = float(item["sellRatio"])
                ratio = buy_ratio / sell_ratio if sell_ratio > 0 else 1.0
                return ratio, buy_ratio, sell_ratio
        except Exception as e:
            print(f"[SENTIMENT] Bybit L/S Ratio Fetch Error: {e}")

        return 1.0, 0.5, 0.5  # Fallback (50% / 50%)

    def fetch_news_headlines(self) -> list[str]:
        """Fetches crypto news headlines from CryptoPanic RSS feed"""
        try:
            resp = requests.get(
                "https://cryptopanic.com/api/v1/posts/?auth_token=&filter=important&currencies=BTC",
                timeout=10
            )
            if resp.status_code == 200:
                posts = resp.json().get("results", [])[:5]
                return [p.get("title", "") for p in posts]
        except Exception as e:
            print(f"[SENTIMENT] CryptoPanic News Fetch Error: {e}")
        return []

    def score_news_with_llm(self, headlines: list[str]) -> float:
        """
        Calculates sentiment weight of news headlines using Gemini 2.0 Flash.
        Returns float between -1.0 (extremely bearish) and +1.0 (extremely bullish).
        """
        if not self.llm or not headlines:
            return 0.0  # Neutral fallback

        headlines_text = "\n".join(f"- {h}" for h in headlines)
        prompt = f"""You are a quantitative cryptocurrency analyst.

Evaluate the following Bitcoin news headlines and return a SINGLE float score between -1.0 and +1.0:
-1.0 = Highly bearish (e.g. regulatory crackdowns, structural hacks, bankruptcies)
0.0 = Neutral or balanced
+1.0 = Highly bullish (e.g. institutional adoption, technological breakthroughs)

Headlines:
{headlines_text}

Reply ONLY with the float value, without any additional explanations. Example: -0.35"""

        try:
            if hasattr(self.llm, 'generate_content'):
                # google-generativeai SDK
                response = self.llm.generate_content(prompt)
                score_str = response.text.strip()
            else:
                # new google-genai SDK
                response = self.llm.models.generate_content(
                    model='gemini-2.0-flash',
                    contents=prompt
                )
                score_str = response.text.strip()
                
            score = float(score_str)
            return max(-1.0, min(1.0, score))
        except Exception as e:
            print(f"[SENTIMENT] LLM news scoring failed: {e}")
            return 0.0

    def analyze(self, symbol: str = "BTCUSDT") -> SentimentReport:
        """Runs the complete sentiment scoring pipeline."""
        print("[SENTIMENT] Running sentiment analysis pipeline...")

        # 1. Fetch metrics
        fg_value, fg_label = self.fetch_fear_greed()
        ls_ratio, long_pct, short_pct = self.fetch_long_short_ratio(symbol)
        headlines = self.fetch_news_headlines()
        news_score = self.score_news_with_llm(headlines)

        # 2. Normalize indicators to [-1.0, 1.0] scale
        fg_normalized = (fg_value - 50) / 50.0
        ls_normalized = (long_pct - 0.5) / 0.5

        # 3. Calculate weighted composite sentiment score
        # 40% Fear & Greed + 35% Bybit Long/Short + 25% Gemini News Score
        sentiment_score = (0.40 * fg_normalized +
                           0.35 * ls_normalized +
                           0.25 * news_score)
        sentiment_score = max(-1.0, min(1.0, sentiment_score))

        # 4. Process contrarian trade blockers
        block_long = False
        block_short = False
        contrarian_signal = "NEUTRAL"
        reasoning_parts = []

        if fg_value >= self.extreme_greed_threshold:
            block_long = True
            contrarian_signal = "SELL_PUMP"
            reasoning_parts.append(f"Fear & Greed Index is {fg_value} (Extreme Greed) -> Long blocked")

        if fg_value <= self.extreme_fear_threshold:
            block_short = True
            contrarian_signal = "BUY_DIP"
            reasoning_parts.append(f"Fear & Greed Index is {fg_value} (Extreme Fear) -> Short blocked")

        if long_pct >= self.crowd_long_threshold:
            block_long = True
            contrarian_signal = "SELL_PUMP"
            reasoning_parts.append(f"Crowd longs too high at {long_pct:.0%} -> Overheated longs blocked")

        if long_pct <= self.crowd_short_threshold:
            block_short = True
            contrarian_signal = "BUY_DIP"
            reasoning_parts.append(f"Crowd shorts too high at {short_pct:.0%} -> Overheated shorts blocked")

        if not reasoning_parts:
            reasoning_parts.append("Market sentiment is neutral. Trading is fully permitted.")

        return SentimentReport(
            fear_greed_index=fg_value,
            fear_greed_label=fg_label,
            long_short_ratio=ls_ratio,
            long_pct=long_pct,
            short_pct=short_pct,
            news_score=news_score,
            sentiment_score=round(sentiment_score, 3),
            contrarian_signal=contrarian_signal,
            block_long=block_long,
            block_short=block_short,
            reasoning=" | ".join(reasoning_parts)
        )


# ============================================================
#  Self-test logic
# ============================================================
if __name__ == "__main__":
    scout = SentimentScout()
    report = scout.analyze()
    print(f"\n{'='*50}\n SENTIMENT SCOUT REPORT\n{'='*50}")
    print(f"Fear & Greed Index:  {report.fear_greed_index} ({report.fear_greed_label})")
    print(f"Bybit L/S Ratio:     {report.long_pct:.1%} Long / {report.short_pct:.1%} Short")
    print(f"News Score (Gemini): {report.news_score:+.2f}")
    print(f"Composite Score:     {report.sentiment_score:+.3f}")
    print(f"Contrarian Signal:   {report.contrarian_signal}")
    print(f"Block LONG:          {report.block_long}")
    print(f"Block SHORT:         {report.block_short}")
    print(f"Reasoning:           {report.reasoning}\n")
