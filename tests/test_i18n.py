"""Telegram language: every message has a French version, /lang switches it."""

import ast
import string
from pathlib import Path

import pytest

from bot import i18n
from bot.i18n import FR, LanguageFile, t
from bot.notifier import TelegramCommands


def _templates():
    """Every English template passed to t() in the bot, plus the menu labels."""
    found = set()
    for path in Path("bot").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "t" and node.args \
                    and isinstance(node.args[0], ast.Constant):
                found.add(node.args[0].value)
    found |= {label for row in TelegramCommands.MENU for label, _ in row}
    found |= set(TelegramCommands.CONFIRM_TEXT.values()) | {d for _, d in TelegramCommands.COMMANDS}
    return found


@pytest.mark.parametrize("template", sorted(_templates()))
def test_every_message_has_a_french_version_with_the_same_fields(template):
    assert template in FR, f"missing French text for: {template!r}"
    fields = lambda s: {f for _, f, _, _ in string.Formatter().parse(s) if f}
    assert fields(FR[template]) == fields(template)


def test_language_is_saved_and_reloaded(tmp_path):
    try:
        LanguageFile(tmp_path, "en").save("fr")
        assert t("Resume trading?") == "Reprendre le trading ?"
        i18n.set_language("en")
        assert LanguageFile(tmp_path, "en").load() == "fr"
        assert t("Peak {peak:.2f} EUR | drawdown {dd:+.1%}", peak=10, dd=-0.1) == "Plus haut 10.00 EUR | chute -10.0%"
    finally:
        i18n.set_language("en")


def test_default_language_when_nothing_saved(tmp_path):
    try:
        assert LanguageFile(tmp_path, "fr").load() == "fr"
    finally:
        i18n.set_language("en")
