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
import time
import urllib.request
import uuid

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

    def send_photo(self, png: bytes, caption: str = "") -> bool:
        """Send an image (e.g. the portfolio chart)."""
        log.info("[telegram] <image> %s", caption.replace("\n", " | "))
        if not self.enabled:
            return False
        body, ctype = _multipart({"chat_id": self.chat_id, "caption": caption[:1000]}, "photo", "chart.png", png, "image/png")
        req = urllib.request.Request(f"https://api.telegram.org/bot{self.token}/sendPhoto", data=body,
                                     headers={"Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status == 200
        except urllib.error.HTTPError as e:
            log.warning("Telegram rejected the image (HTTP %s)", e.code)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not send the image to Telegram (%s)", type(e).__name__)
        return False


def _multipart(fields: dict, file_field: str, filename: str, content: bytes, mime: str) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
                 f"Content-Type: {mime}\r\n\r\n".encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class TelegramCommands:
    """Listen for commands sent to the bot on Telegram (long polling).

    Only messages from the configured TELEGRAM_CHAT_ID are accepted: anyone
    else writing to the bot is ignored (and logged without content).
    `handlers` maps a command ("/status") to a function returning the reply text.
    """

    def __init__(self, notifier: Notifier, handlers: dict, poll_timeout: int = 30):
        self.n = notifier
        self.handlers = handlers
        self.poll_timeout = poll_timeout
        self.offset: int | None = None

    def _call(self, method: str, params: dict) -> dict:
        body = json.dumps(params).encode()
        req = urllib.request.Request(
            f"https://api.telegram.org/bot{self.n.token}/{method}",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.poll_timeout + 10) as resp:
            return json.loads(resp.read())

    def handle_update(self, update: dict) -> str | None:
        """Process one Telegram update. Returns the reply sent (for tests)."""
        msg = update.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        text = (msg.get("text") or "").strip()
        if not text.startswith("/"):
            return None
        if chat_id != str(self.n.chat_id):
            log.warning("Ignored a Telegram command from an unknown chat")
            return None
        cmd = text.split()[0].split("@")[0].lower()
        handler = self.handlers.get(cmd) or self.handlers.get("/help")
        try:
            reply = handler()
        except Exception as e:  # noqa: BLE001
            log.exception("Telegram command %s failed", cmd)
            reply = f"⚠️ {cmd} failed ({type(e).__name__})"
        if reply:  # a handler may send its own message (e.g. an image) and return None
            self.n.send(reply)
        return reply

    def poll_once(self) -> None:
        params = {"timeout": self.poll_timeout, "allowed_updates": ["message"]}
        if self.offset is None:
            # First call: skip commands sent while the bot was down.
            res = self._call("getUpdates", {"offset": -1, "timeout": 0})
            results = res.get("result", [])
            self.offset = results[-1]["update_id"] + 1 if results else 0
            return
        params["offset"] = self.offset
        for update in self._call("getUpdates", params).get("result", []):
            self.offset = update["update_id"] + 1
            self.handle_update(update)

    def run_forever(self) -> None:
        if not self.n.enabled:
            return
        while True:
            try:
                self.poll_once()
            except Exception as e:  # noqa: BLE001 - network hiccups: wait and retry
                log.warning("Telegram polling error (%s)", type(e).__name__)
                time.sleep(30)
