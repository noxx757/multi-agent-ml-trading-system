"""
telegram_notifier.py — Telegram Notifications Sender
====================================================
Broadcasts trade updates (open/close notifications, balance warnings).
Utilizes lightweight outbound HTTP POST queries.
"""

import os
import io
import json
import logging
import requests
from datetime import datetime, date

log = logging.getLogger("tg_notifier")

class TelegramNotifier:
    """
    Lightweight Telegram client to broadcast updates and alerts.
    """

    def __init__(self, token: str, chat_id: str, bot_ref=None):
        self.token = token
        self.chat_id = str(chat_id)
        self.bot_ref = bot_ref
        self.base_url = f"https://api.telegram.org/bot{token}"
        self._daily_stats = {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0}
        self._reset_day = date.today()
        self._alert_thresholds_fired = set()

    def _send(self, text: str, reply_markup=None, parse_mode="HTML"):
        try:
            payload = {
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": parse_mode,
            }
            if reply_markup:
                payload["reply_markup"] = json.dumps(reply_markup)
            resp = requests.post(f"{self.base_url}/sendMessage", json=payload, timeout=10)
            return resp.json()
        except Exception as e:
            log.warning(f"[TG] Failed to send message: {e}")
            return None

    def _main_keyboard(self):
        return {
            "inline_keyboard": [
                [
                    {"text": "📊 Active Trades", "callback_data": "cmd_active_trades"},
                    {"text": "🌐 Server Status", "callback_data": "cmd_status"},
                ],
                [
                    {"text": "📅 Daily Stats", "callback_data": "cmd_today"},
                    {"text": "📋 History", "callback_data": "cmd_history"},
                ],
                [
                    {"text": "⚙️ Settings", "callback_data": "cmd_settings"},
                ],
                [
                    {"text": "⏸ Pause", "callback_data": "cmd_pause"},
                    {"text": "▶️ Resume", "callback_data": "cmd_resume"},
                    {"text": "🛑 Stop", "callback_data": "cmd_stop"},
                ]
            ]
        }

    def _check_day_reset(self):
        today = date.today()
        if today != self._reset_day:
            self._reset_day = today
            self._daily_stats = {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0}
            self._alert_thresholds_fired.clear()

    def send_trade_open(self, direction: str, price: float, sl: float, tp: float,
                        conf: float, vol_pct: float, pos_usdt: float, balance: float, **kwargs):
        self._check_day_reset()
        emoji = "🟢 LONG" if direction == "LONG" else "🔴 SHORT"
        rr = round(abs(tp - price) / (abs(sl - price) + 1e-8), 1)
        sl_dist = abs(price - sl) / price * 100
        tp_dist = abs(tp - price) / price * 100
        
        symbol = getattr(self.bot_ref, 'SYMBOL', 'UNKNOWN') if self.bot_ref else 'UNKNOWN'
        
        text = (
            f"{'🚀' if direction == 'LONG' else '💣'} <b>OPENED POSITION: {symbol}</b>\n"
            f"═════════════════════════\n"
            f"📍 Direction: <b>{emoji}</b>\n"
            f"💵 Entry:      <code>${price:,.2f}</code>\n"
            f"🎯 TP <code>+{tp_dist:.2f}%</code>: <code>${tp:,.2f}</code>\n"
            f"🛑 SL <code>-{sl_dist:.2f}%</code>: <code>${sl:,.2f}</code>\n"
            f"⚖️ R:R:        <b>1:{rr}</b>\n"
            f"═════════════════════════\n"
            f"🧠 ML Conf:   <b>{conf*100:.1f}%</b>\n"
            f"💼 Margin:     <code>${pos_usdt:,.1f}</code>\n"
            f"🏦 Balance:    <code>${balance:,.2f}</code>\n"
            f"⏰ Time:       <code>{datetime.now().strftime('%H:%M:%S')}</code>"
        )
        self._send(text, reply_markup=self._main_keyboard())

    def send_trade_close(self, direction: str, result: str, pnl_usdt: float,
                         entry_price: float, duration_min: float, balance: float):
        self._check_day_reset()
        self._daily_stats["trades"] += 1
        self._daily_stats["pnl"] += pnl_usdt
        if result == "WIN":
            self._daily_stats["wins"] += 1
        else:
            self._daily_stats["losses"] += 1

        is_win = result == "WIN"
        pnl_str = f"+${pnl_usdt:.2f}" if is_win else f"-${abs(pnl_usdt):.2f}"
        dir_emoji = "🟢" if direction == "LONG" else "🔴"
        s = self._daily_stats
        wr = (s["wins"] / s["trades"] * 100) if s["trades"] > 0 else 0
        symbol = getattr(self.bot_ref, 'SYMBOL', 'UNKNOWN') if self.bot_ref else 'UNKNOWN'

        text = (
            f"{'✅ WIN' if is_win else '❌ LOSS'} on {symbol}\n"
            f"═════════════════════════\n"
            f"{dir_emoji} <b>{direction}</b> → {'TP 🎯' if is_win else 'SL 🛑'}\n"
            f"💵 Entry:      <code>${entry_price:,.2f}</code>\n"
            f"💰 Outcome:    <b>{pnl_str}</b>\n"
            f"⏱ Duration:   <b>{duration_min:.0f} mins</b>\n"
            f"═════════════════════════\n"
            f"📅 Today:      ✅{s['wins']} / ❌{s['losses']} (WR: {wr:.0f}%)\n"
            f"💹 Daily PnL:  <b>{'+' if s['pnl']>=0 else ''}${s['pnl']:.2f}</b>\n"
            f"🏦 Balance:    <code>${balance:,.2f}</code>\n"
            f"⏰ Time:       <code>{datetime.now().strftime('%H:%M:%S')}</code>"
        )
        self._send(text, reply_markup=self._main_keyboard())
        self._check_balance_alerts(balance)

    def send_alert(self, message: str, level: str = "warn"):
        emoji = {"warn": "⚠️", "error": "🚨", "info": "ℹ️"}.get(level, "⚠️")
        text = f"{emoji} <b>Trading Bot Alert</b>\n{message}\n⏰ {datetime.now().strftime('%H:%M:%S')}"
        self._send(text)

    def send_startup(self, balance: float):
        symbol = getattr(self.bot_ref, 'SYMBOL', 'ALL') if self.bot_ref else 'ALL'
        text = (
            f"✅ <b>SafeTarget Multi-Agent Bot STARTED: {symbol}</b>\n"
            f"═════════════════════════\n"
            f"🏦 Balance:    <code>${balance:,.2f} USDT</code>\n"
            f"🧠 Models:     <b>LONG + SHORT</b>\n"
            f"📡 Exchange:   ✅ Connected\n"
            f"📱 Telegram:   ✅ Notifications Active\n"
            f"⏰ Time:       <code>{datetime.now().strftime('%H:%M:%S')}</code>\n"
        )
        self._send(text, reply_markup=self._main_keyboard())

    def _check_balance_alerts(self, balance: float):
        if not self.bot_ref:
            return
        initial = getattr(self.bot_ref, 'initial_balance', balance)
        if initial <= 0:
            return
        drop_pct = (initial - balance) / initial * 100
        for threshold in [5, 10, 15, 20]:
            key = f"drop_{threshold}"
            if drop_pct >= threshold and key not in self._alert_thresholds_fired:
                self._alert_thresholds_fired.add(key)
                self.send_alert(
                    f"🔴 Drawdown trigger: <b>{drop_pct:.1f}%</b> drop from startup!\n"
                    f"Initial: <b>${initial:.2f}</b> → Current: <b>${balance:.2f}</b>\n"
                    f"Please review positions!",
                    level="error"
                )

    def start(self):
        log.info("[TG] Telegram client started (sender mode)")

    def stop(self):
        pass
