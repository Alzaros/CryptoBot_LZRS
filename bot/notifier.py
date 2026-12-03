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

from bot.i18n import t
import uuid

log = logging.getLogger("krakenbot")


class Notifier:
    def __init__(self, token: str | None = None, chat_id: str | None = None):
        self.token = token if token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")

    @property
    def enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str, buttons: list[list[tuple[str, str]]] | None = None) -> bool:
        """Send a message. Text is HTML-escaped: no accidental markup.

        buttons: optional rows of (label, callback_data) shown under the message.
        """
        log.info("[telegram] %s", text.replace("\n", " | "))
        if not self.enabled:
            return False
        payload = {"chat_id": self.chat_id, "text": html.escape(text), "parse_mode": "HTML"}
        if buttons:
            payload["reply_markup"] = {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in row]
                                                           for row in buttons]}
        body = json.dumps(payload).encode()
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

    def send_document(self, content: bytes, filename: str, caption: str = "") -> bool:
        """Send a file (e.g. the weekly state backup)."""
        log.info("[telegram] <file %s> %s", filename, caption)
        if not self.enabled:
            return False
        body, ctype = _multipart({"chat_id": self.chat_id, "caption": caption[:1000]}, "document", filename, content,
                                 "application/gzip")
        req = urllib.request.Request(f"https://api.telegram.org/bot{self.token}/sendDocument", data=body,
                                     headers={"Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status == 200
        except Exception as e:  # noqa: BLE001
            log.warning("Could not send the file to Telegram (%s)", type(e).__name__)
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

    # Main menu: rows of (label, callback data). "ask:" actions need a confirmation.
    # Labels are English templates, translated by t() when sent.
    MENU = [
        [("📊 Status", "do:/status"), ("📈 Chart", "do:/chart")],
        [("🧾 Orders", "do:/orders"), ("📅 Report", "do:/report")],
        [("⏸️ Pause", "ask:/pause"), ("💶 Pause + sell to cash", "ask:/pause_eur")],
        [("▶️ Resume", "ask:/resume"), ("🌐 Language", "do:/lang")],
    ]
    CONFIRM_TEXT = {
        "/pause": "Pause trading and keep the positions?",
        "/pause_eur": "Pause trading AND sell everything to cash?",
        "/resume": "Resume trading?",
    }
    LANG_MENU = [[("🇬🇧 English", "do:/lang_en"), ("🇫🇷 Français", "do:/lang_fr")]]
    # Shown in Telegram's "Menu" button next to the text field.
    COMMANDS = [("menu", "Show the button menu"), ("status", "Portfolio and positions"),
                ("chart", "Portfolio curve vs BTC and the basket"), ("orders", "Last 10 orders"),
                ("report", "Performance vs holding BTC"), ("compare", "Paper trading vs backtest"), ("pause", "Stop trading, keep positions"),
                ("pause_eur", "Stop trading and sell to cash"), ("resume", "Trade again"),
                ("lang", "English / français"), ("help", "Help")]

    @staticmethod
    def _buttons(rows):
        return [[(t(label), data) for label, data in row] for row in rows]

    def register_commands(self) -> None:
        """Fill Telegram's command menu (the "Menu" button), in the current language."""
        try:
            self._call("setMyCommands", {"commands": [{"command": c, "description": t(d)} for c, d in self.COMMANDS]})
        except Exception as e:  # noqa: BLE001
            log.warning("Could not register Telegram commands (%s)", type(e).__name__)

    def _run(self, cmd: str) -> str | None:
        if cmd == "/menu":
            self.n.send(t("What do you want to do?"), buttons=self._buttons(self.MENU))
            return "menu"
        if cmd == "/lang":
            self.n.send(t("Language?"), buttons=self.LANG_MENU)
            return "lang"
        handler = self.handlers.get(cmd) or self.handlers.get("/help")
        try:
            reply = handler()
        except Exception as e:  # noqa: BLE001
            log.exception("Telegram command %s failed", cmd)
            reply = t("⚠️ {cmd} failed ({error})", cmd=cmd, error=type(e).__name__)
        if reply:  # a handler may send its own message (e.g. an image) and return None
            self.n.send(reply, buttons=[[(t("☰ Menu"), "do:/menu")]])
        return reply

    def handle_update(self, update: dict) -> str | None:
        """Process one Telegram update (typed command or button press).
        Returns the reply (for tests)."""
        cb = update.get("callback_query")
        if cb:
            chat_id = str(((cb.get("message") or {}).get("chat") or {}).get("id", ""))
            self._answer_callback(cb.get("id"))
            if chat_id != str(self.n.chat_id):
                log.warning("Ignored a Telegram button press from an unknown chat")
                return None
            kind, _, cmd = (cb.get("data") or "").partition(":")
            if kind == "ask" and cmd in self.CONFIRM_TEXT:
                self.n.send(t(self.CONFIRM_TEXT[cmd]),
                            buttons=[[(t("✅ Confirm"), f"do:{cmd}"), (t("❌ Cancel"), "do:/menu")]])
                return "confirm"
            if kind == "do":
                return self._run(cmd)
            return None

        msg = update.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        text = (msg.get("text") or "").strip()
        if not text.startswith("/"):
            return None
        if chat_id != str(self.n.chat_id):
            log.warning("Ignored a Telegram command from an unknown chat")
            return None
        cmd = text.split()[0].split("@")[0].lower()
        if cmd in ("/start", "/help"):
            cmd = "/menu"
        return self._run(cmd)

    def _answer_callback(self, callback_id) -> None:
        """Stop the loading spinner on the pressed button."""
        if not callback_id or not self.n.enabled:
            return
        try:
            self._call("answerCallbackQuery", {"callback_query_id": callback_id})
        except Exception:  # noqa: BLE001
            pass

    def poll_once(self) -> None:
        params = {"timeout": self.poll_timeout, "allowed_updates": ["message", "callback_query"]}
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
        self.register_commands()
        while True:
            try:
                self.poll_once()
            except Exception as e:  # noqa: BLE001 - network hiccups: wait and retry
                log.warning("Telegram polling error (%s)", type(e).__name__)
                time.sleep(30)
