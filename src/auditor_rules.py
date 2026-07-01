"""
auditor_rules.py — Auditor Agent (Trend & Structure Controller)
======================================================
Implements strict Price Action rules based on historical pattern mining.
These rules act as a hard constraint and cannot be overridden by ML or sentiment scores.
If a rule is violated, the trade is BLOCKED.

Sniper Trade Rules:
  LONG:  Price > SMA50 AND Price > SMA200 AND RSI < 70 AND ADX > 20
  SHORT: Price < SMA50 AND Price < SMA200 AND RSI > 30 AND ADX > 20
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass

@dataclass
class AuditResult:
    approved: bool
    reason: str
    confidence_penalty: float  # 0.0 = no penalty, 1.0 = total block


class Auditor:
    """
    Final risk controller. Verifies signals against long-term trend filters.
    Returns AuditResult with approval status and description of reasons.
    """

    def __init__(self):
        self.adx_min = 20           # Trend strength must be strong
        self.rsi_long_max = 70      # Long: must not be overbought
        self.rsi_short_min = 30     # Short: must not be oversold
        self.bb_width_min = 0.01    # Bollinger Width > 1% (volatility check)

    def audit_long(self, df: pd.DataFrame) -> AuditResult:
        """
        Validates constraints for a LONG trade.
        All rules must evaluate to True simultaneously.
        """
        row = df.iloc[-1]
        checks = []
        reasons = []

        # === RULE 1: Uptrend Verification (Price above SMA50 and SMA200) ===
        if row['close'] > row.get('sma_50', 0):
            checks.append(True)
        else:
            checks.append(False)
            reasons.append("BLOCK: Price is below SMA50 - no active short-term uptrend")

        if row['close'] > row.get('sma_200', 0):
            checks.append(True)
        else:
            checks.append(False)
            reasons.append("BLOCK: Price is below SMA200 - global downtrend present")

        # === RULE 2: RSI Overbought Check ===
        rsi = row.get('rsi_14', 50)
        if rsi < self.rsi_long_max:
            checks.append(True)
        else:
            checks.append(False)
            reasons.append(f"BLOCK: RSI={rsi:.1f} > {self.rsi_long_max} (Overbought)")

        # === RULE 3: Trend Strength (ADX) ===
        adx = row.get('adx', 0)
        if adx > self.adx_min:
            checks.append(True)
        else:
            checks.append(False)
            reasons.append(f"BLOCK: ADX={adx:.1f} < {self.adx_min} (Insufficient trend/flat market)")

        # === RULE 4: Bollinger Band Width (Volatility) ===
        bb_up = row.get('bb_up', 0)
        bb_low = row.get('bb_low', 0)
        bb_width = (bb_up - bb_low) / row['close'] if row['close'] > 0 else 0
        if bb_width > self.bb_width_min:
            checks.append(True)
        else:
            checks.append(False)
            reasons.append(f"BLOCK: Bollinger Width={bb_width:.3f} (Squeezed market, low volatility)")

        # === FINAL DECISION ===
        if all(checks):
            return AuditResult(
                approved=True,
                reason="✅ All Sniper LONG conditions met",
                confidence_penalty=0.0
            )
        else:
            return AuditResult(
                approved=False,
                reason=" | ".join(reasons),
                confidence_penalty=1.0
            )

    def audit_short(self, df: pd.DataFrame) -> AuditResult:
        """
        Validates constraints for a SHORT trade.
        All rules must evaluate to True simultaneously.
        """
        row = df.iloc[-1]
        checks = []
        reasons = []

        # === RULE 1: Downtrend Verification (Price below SMA50 and SMA200) ===
        if row['close'] < row.get('sma_50', float('inf')):
            checks.append(True)
        else:
            checks.append(False)
            reasons.append("BLOCK: Price is above SMA50 - no active short-term downtrend")

        if row['close'] < row.get('sma_200', float('inf')):
            checks.append(True)
        else:
            checks.append(False)
            reasons.append("BLOCK: Price is above SMA200 - global uptrend present")

        # === RULE 2: RSI Oversold Check ===
        rsi = row.get('rsi_14', 50)
        if rsi > self.rsi_short_min:
            checks.append(True)
        else:
            checks.append(False)
            reasons.append(f"BLOCK: RSI={rsi:.1f} < {self.rsi_short_min} (Oversold)")

        # === RULE 3: Trend Strength (ADX) ===
        adx = row.get('adx', 0)
        if adx > self.adx_min:
            checks.append(True)
        else:
            checks.append(False)
            reasons.append(f"BLOCK: ADX={adx:.1f} < {self.adx_min} (Insufficient trend)")

        # === RULE 4: Bollinger Band Width (Volatility) ===
        bb_up = row.get('bb_up', 0)
        bb_low = row.get('bb_low', 0)
        bb_width = (bb_up - bb_low) / row['close'] if row['close'] > 0 else 0
        if bb_width > self.bb_width_min:
            checks.append(True)
        else:
            checks.append(False)
            reasons.append(f"BLOCK: Bollinger Width={bb_width:.3f} (Squeezed market)")

        # === FINAL DECISION ===
        if all(checks):
            return AuditResult(
                approved=True,
                reason="✅ All Sniper SHORT conditions met",
                confidence_penalty=0.0
            )
        else:
            return AuditResult(
                approved=False,
                reason=" | ".join(reasons),
                confidence_penalty=1.0
            )

    def audit(self, direction: str, df: pd.DataFrame) -> AuditResult:
        """Single entrypoint for auditing trades. direction: 'LONG' or 'SHORT'"""
        if direction.upper() == "LONG":
            return self.audit_long(df)
        elif direction.upper() == "SHORT":
            return self.audit_short(df)
        else:
            return AuditResult(
                approved=False,
                reason=f"BLOCK: Unknown direction '{direction}'",
                confidence_penalty=1.0
            )


# ============================================================
#  Self-test logic
# ============================================================
if __name__ == "__main__":
    test_data = {
        'close': [78000],
        'sma_50': [76000],
        'sma_200': [72000],
        'rsi_14': [55],
        'adx': [25],
        'bb_up': [79500],
        'bb_low': [76500],
    }
    df_test = pd.DataFrame(test_data)
    auditor = Auditor()

    long_result = auditor.audit("LONG", df_test)
    print(f"\n[LONG] Approved: {long_result.approved} | Reason: {long_result.reason}")

    short_result = auditor.audit("SHORT", df_test)
    print(f"[SHORT] Approved: {short_result.approved} | Reason: {short_result.reason}\n")
