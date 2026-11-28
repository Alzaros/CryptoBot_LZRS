"""
Telegram notifications (supervision).

Security: the Telegram API URL contains the bot token. It is NEVER written to
the logs, not even on errors: only the error type / HTTP status is kept.
Without a configured token, messages are only written to the logs.
"""

import html
import json
import logging
import os
import urllib.error
import urllib.request

log = logging.getLogger("krakenbot")


class Notifier:
    def __init__(self, token: str | None = None, chat_id: str | None = None):
        self.token = token if token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        """Send a message. Text is HTML-escaped: no accidental markup."""
        log.info("[telegram] %s", text.replace("\n", " | "))
        if not self.enabled:
            return False
        body = json.dumps({"chat_id": self.chat_id, "text": html.escape(text), "parse_mode": "HTML"}).encode()
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{self.token}/sendMessage",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as e:
            log.warning("Telegram rejected the message (HTTP %s)", e.code)
        except Exception as e:  # noqa: BLE001 - a notification must never crash the bot
            log.warning("Could not reach Telegram (%s)", type(e).__name__)
        return False
