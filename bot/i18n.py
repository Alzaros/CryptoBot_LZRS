"""
Language of the Telegram messages: English or French.

Messages are written in English in the code and wrapped in t():

    t("Peak {peak:.2f} EUR", peak=p.peak)

With French selected, the English template is looked up in FR and the French
template is used instead (a missing entry falls back to English). The choice
is set by `language` in config.yaml and can be changed from Telegram with
/lang; it is saved in state/language.json so it survives restarts and is also
read by the watchdog.
"""

import json
from pathlib import Path

LANGUAGES = ("en", "fr")
_current = "en"

FR = {
    # Control (pause / resume)
    "⏸️ Paused. Positions will be sold to {cash} at the next cycle (max 30 min).":
        "⏸️ En pause. Les positions seront vendues en {cash} au prochain cycle (30 min max).",
    "⏸️ Paused. Positions are kept. Resume with /resume.":
        "⏸️ En pause. Les positions sont gardées. Reprise avec /resume.",
    "▶️ Resumed: trading restarts at the next cycle.":
        "▶️ Reprise : le trading redémarre au prochain cycle.",
    # Alerts
    "🛑 Drawdown guard: portfolio {value:.2f} EUR, {drop:.1%} below its peak.\n"
    "Everything sold to {cash}, bot paused. Resume with /resume (Telegram) or: python -m bot.live resume":
        "🛑 Garde-fou : portefeuille à {value:.2f} EUR, {drop:.1%} sous son plus haut.\n"
        "Tout est vendu en {cash}, bot en pause. Reprise avec /resume (Telegram) ou : python -m bot.live resume",
    "🚨 {reason}.\nSelling to {cash} now; the other coins are kept.":
        "🚨 {reason}.\nVente en {cash} immédiate ; les autres cryptos sont gardées.",
    "⚠️ KrakenBot error: {error}. The bot keeps running; see logs/bot.log":
        "⚠️ Erreur KrakenBot : {error}. Le bot continue ; voir logs/bot.log",
    "🤖 KrakenBot started [{mode}], strategy '{strategy}' on {coins}\n":
        "🤖 KrakenBot démarré [{mode}], stratégie '{strategy}' sur {coins}\n",
    "PAPER": "SIMULÉ",
    "LIVE": "RÉEL",
    # Preflight (scripts/preflight.py)
    "✅ KrakenBot preflight: Telegram works. No order was placed.":
        "✅ Vérification KrakenBot : Telegram fonctionne. Aucun ordre n'a été passé.",
    # Orders
    "[{mode}] {reason}\n": "[{mode}] {reason}\n",
    "\nPortfolio: {value:.2f} EUR": "\nPortefeuille : {value:.2f} EUR",
    "No orders yet.": "Aucun ordre pour l'instant.",
    "⚠️ [{mode}] Some orders failed:\n{errors}\n": "⚠️ [{mode}] Des ordres ont échoué :\n{errors}\n",
    "Trying again at the next cycle (30 min).": "Nouvel essai au prochain cycle (30 min).",
    "Given up until the next decision. Check Kraken.": "Abandon jusqu'à la prochaine décision. Vérifie Kraken.",
    "🧾 Last {n} orders [{mode}]": "🧾 {n} derniers ordres [{mode}]",
    "buy": "achat",
    "sell": "vente",
    # Chart
    "Weekly chart": "Graphique de la semaine",
    "📈 Not enough history yet for a chart (one point every 30 minutes).":
        "📈 Pas encore assez d'historique pour un graphique (un point toutes les 30 minutes).",
    # Weekly report
    "📅 Weekly report: not enough history yet.": "📅 Bilan de la semaine : pas encore assez d'historique.",
    "📅 Weekly report [{mode}] - {value:.2f} EUR": "📅 Bilan de la semaine [{mode}] - {value:.2f} EUR",
    "{label}: bot {bot:+.1%}": "{label} : bot {bot:+.1%}",
    " | hold BTC {btc:+.1%} | gap {gap:+.1%}": " | garder du BTC {btc:+.1%} | écart {gap:+.1%}",
    "Last 7 days": "7 derniers jours",
    "Since {date}": "Depuis le {date}",
    "Max drawdown so far {dd:+.1%} | orders this week: {n}":
        "Pire chute jusqu'ici {dd:+.1%} | ordres cette semaine : {n}",
    "Coins over 7 days: ": "Cryptos sur 7 jours : ",
    # Status
    "📊 KrakenBot [{mode}] - {value:.2f} EUR ({perf:+.1%} since {date})":
        "📊 KrakenBot [{mode}] - {value:.2f} EUR ({perf:+.1%} depuis le {date})",
    "Peak {peak:.2f} EUR | drawdown {dd:+.1%}": "Plus haut {peak:.2f} EUR | chute {dd:+.1%}",
    "⏸️ PAUSED ({reason})": "⏸️ EN PAUSE ({reason})",
    "{coin} until {until} UTC": "{coin} jusqu'au {until} UTC",
    "🚨 Blocked: ": "🚨 Bloquées : ",
    "Emergency exit on: -{drop:.0%} in {hours:.0f} h": "Sortie d'urgence active : -{drop:.0%} en {hours:.0f} h",
    "🧠 Strategy still warming up": "🧠 Stratégie encore en préchauffage",
    "all {cash}": "tout en {cash}",
    "orders placed": "ordres passés",
    "no order (gap below the rebalance threshold)": "aucun ordre (écart sous le seuil de rééquilibrage)",
    "🧠 Last decision {time} UTC: target {target} -> {verdict}":
        "🧠 Dernière décision {time} UTC : cible {target} -> {verdict}",
    "⏭️ Next decision {time} UTC": "⏭️ Prochaine décision {time} UTC",
    # Help and menu
    "Commands (or use /menu for buttons):\n/status - portfolio and positions\n"
    "/chart - portfolio curve vs BTC and the basket, and each coin\n"
    "/report - performance over 7 days and since start, vs holding BTC\n"
    "/compare - paper trading vs backtest over the same period\n"
    "/orders - last 10 orders\n"
    "/pause - stop trading, keep positions\n/pause_eur - stop trading and sell to cash\n"
    "/resume - trade again\n/lang - English / français\n/help - this message":
        "Commandes (ou /menu pour les boutons) :\n/status - portefeuille et positions\n"
        "/chart - courbe du portefeuille vs BTC et le panier, et chaque crypto\n"
        "/report - performance sur 7 jours et depuis le début, vs garder du BTC\n"
        "/compare - simulation vs backtest sur la même période\n"
        "/orders - 10 derniers ordres\n"
        "/pause - arrêter de trader, garder les positions\n/pause_eur - arrêter et tout vendre en liquidités\n"
        "/resume - reprendre\n/lang - English / français\n/help - ce message",
    "What do you want to do?": "Que veux-tu faire ?",
    "📊 Status": "📊 Statut",
    "📈 Chart": "📈 Graphique",
    "🧾 Orders": "🧾 Ordres",
    "📅 Report": "📅 Bilan",
    "⏸️ Pause": "⏸️ Pause",
    "💶 Pause + sell to cash": "💶 Pause + tout vendre",
    "▶️ Resume": "▶️ Reprendre",
    "🌐 Language": "🌐 Langue",
    "☰ Menu": "☰ Menu",
    "✅ Confirm": "✅ Confirmer",
    "❌ Cancel": "❌ Annuler",
    "Pause trading and keep the positions?": "Mettre en pause et garder les positions ?",
    "Pause trading AND sell everything to cash?": "Mettre en pause ET tout vendre en liquidités ?",
    "Resume trading?": "Reprendre le trading ?",
    "⚠️ {cmd} failed ({error})": "⚠️ {cmd} a échoué ({error})",
    "Show the button menu": "Afficher le menu à boutons",
    "Portfolio and positions": "Portefeuille et positions",
    "Portfolio curve vs BTC and the basket": "Courbe du portefeuille vs BTC et le panier",
    "Last 10 orders": "10 derniers ordres",
    "Performance vs holding BTC": "Performance vs garder du BTC",
    "Stop trading, keep positions": "Arrêter de trader, garder les positions",
    "Stop trading and sell to cash": "Arrêter et tout vendre en liquidités",
    "Trade again": "Reprendre le trading",
    "English / français": "English / français",
    "Help": "Aide",
    "Language?": "Langue ?",
    "🇬🇧 Messages in English from now on.": "🇬🇧 Messages in English from now on.",
    "🇫🇷 Messages en français à partir de maintenant.": "🇫🇷 Messages en français à partir de maintenant.",
    # Watchdog
    "🚨 KrakenBot is not responding: last cycle {age:.0f} min ago ({last} UTC).\n"
    "Check: sudo systemctl status krakenbot / journalctl -u krakenbot -n 50":
        "🚨 KrakenBot ne répond plus : dernier cycle il y a {age:.0f} min ({last} UTC).\n"
        "Vérifier : sudo systemctl status krakenbot / journalctl -u krakenbot -n 50",
    "✅ KrakenBot is responding again.": "✅ KrakenBot répond de nouveau.",
    "⚠️ KrakenBot missed its strategy decision: last one {age:.0f} h ago ({last} UTC), "
    "one expected every {every:.0f} h.\nCheck: journalctl -u krakenbot -n 100":
        "⚠️ KrakenBot a raté sa décision de stratégie : la dernière date de {age:.0f} h ({last} UTC), "
        "une attendue toutes les {every:.0f} h.\nVérifier : journalctl -u krakenbot -n 100",
    "✅ KrakenBot made its strategy decision again.": "✅ KrakenBot a de nouveau pris sa décision de stratégie.",
    # Paper vs backtest
    "🔬 Paper trading vs backtest, {start} -> {end} ({days:.0f} days)":
        "🔬 Simulation vs backtest, {start} -> {end} ({days:.0f} jours)",
    "Performance: paper {paper:+.2%} | backtest {bt:+.2%} | gap {gap:+.2%}":
        "Performance : simulation {paper:+.2%} | backtest {bt:+.2%} | écart {gap:+.2%}",
    "Max drawdown: paper {paper:+.1%} | backtest {bt:+.1%}":
        "Pire chute : simulation {paper:+.1%} | backtest {bt:+.1%}",
    "Rebalances: paper {paper} | backtest {bt}  (orders: {po} | {bo})":
        "Rééquilibrages : simulation {paper} | backtest {bt}  (ordres : {po} | {bo})",
    "Fees + slippage: paper {paper:.2f} EUR | backtest {bt:.2f} EUR":
        "Frais + glissement : simulation {paper:.2f} EUR | backtest {bt:.2f} EUR",
    "USDC vs EUR over the period: {move:+.2%} (the backtest holds EUR as cash)":
        "USDC face à l'EUR sur la période : {move:+.2%} (le backtest garde ses liquidités en EUR)",
    "ℹ️ The paper run started before the freeze, with positions: the backtest starts in cash. "
    "For a clean comparison: python -m bot.live reset-paper":
        "ℹ️ La simulation a commencé avant le gel, avec des positions : le backtest part de liquidités. "
        "Pour une comparaison propre : python -m bot.live reset-paper",
    "⚠️ Large gap: check the bot or the backtest before using real money.":
        "⚠️ Écart important : vérifier le bot ou le backtest avant d'engager de l'argent réel.",
    "✅ Paper trading follows the backtest.": "✅ La simulation suit le backtest.",
    "🔬 Paper vs backtest: {why}": "🔬 Simulation vs backtest : {why}",
    "🔬 Paper vs backtest: failed ({error})": "🔬 Simulation vs backtest : échec ({error})",
    "Paper trading vs backtest": "Simulation vs backtest",
    # Market-data alerts
    "📉 No new prices from Kraken for {minutes:.0f} min (last bar closed {last} UTC). "
    "Decisions and safety exits are on hold until prices come back.":
        "📉 Plus de nouveaux prix de Kraken depuis {minutes:.0f} min (dernière bougie close à {last} UTC). "
        "Décisions et sorties d'urgence en attente jusqu'au retour des prix.",
    "📉 Price of {coins} unchanged for {hours:.0f} h: Kraken data may be stuck.":
        "📉 Prix de {coins} inchangé depuis {hours:.0f} h : les données Kraken sont peut-être bloquées.",
    "✅ Kraken prices are updating again.": "✅ Les prix Kraken se mettent de nouveau à jour.",
    "💵 USDC is worth {price:.4f} $ (alert below {limit:.2f} $): the stablecoin is losing its peg. "
    "The bot keeps its cash in USDC: consider /pause and check the news about Circle.":
        "💵 L'USDC vaut {price:.4f} $ (alerte sous {limit:.2f} $) : le stablecoin décroche. "
        "Le bot garde ses liquidités en USDC : envisage /pause et regarde les nouvelles sur Circle.",
    "✅ USDC is back above {limit:.2f} $.": "✅ L'USDC est revenu au-dessus de {limit:.2f} $.",
    # Balance reconciliation
    "🛑 [{mode}] Kraken balances changed without an order from the bot:\n{lines}\n"
    "Bot paused, positions kept. A deposit or a withdrawal? Send /resume to accept the new "
    "balances. Otherwise check the orders and the history on Kraken first.":
        "🛑 [{mode}] Les soldes Kraken ont changé sans ordre du bot :\n{lines}\n"
        "Bot en pause, positions gardées. Un dépôt ou un retrait ? Envoie /resume pour accepter les nouveaux "
        "soldes. Sinon, vérifie d'abord les ordres et l'historique sur Kraken.",
    # Order fills (maker vs market)
    "⚙️ Order fills: no real order yet (simulated orders assume the maker fee)":
        "⚙️ Exécution : pas encore d'ordre réel (les ordres simulés supposent les frais maker)",
    "⚙️ Order fills: {maker:.0%} maker (by value), {market}/{n} orders finished at market, "
    "fees paid {fee:.2%} (backtest assumes {assumed:.2%})":
        "⚙️ Exécution : {maker:.0%} en maker (en valeur), {market}/{n} ordres finis au marché, "
        "frais payés {fee:.2%} (le backtest suppose {assumed:.2%})",
    # Config freeze
    "🧊 Settings frozen since {date} ({weeks:.1f} weeks of observation)":
        "🧊 Réglages figés depuis le {date} ({weeks:.1f} semaines d'observation)",
    "🧊 config.yaml changed: the paper-trading observation restarts today ({date}). "
    "Every change resets the 4-6 weeks needed to judge the strategy.":
        "🧊 config.yaml a changé : l'observation en simulation repart d'aujourd'hui ({date}). "
        "Chaque changement remet à zéro les 4 à 6 semaines nécessaires pour juger la stratégie.",
}


def t(template: str, **values) -> str:
    """The message in the current language, with its values filled in."""
    text = FR.get(template, template) if _current == "fr" else template
    return text.format(**values) if values else text


def current() -> str:
    return _current


def set_language(lang: str) -> None:
    global _current
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r} (valid: {', '.join(LANGUAGES)})")
    _current = lang


class LanguageFile:
    """The language chosen from Telegram, saved in state/language.json."""

    def __init__(self, state_dir: str | Path, default: str = "en"):
        self.path = Path(state_dir) / "language.json"
        self.default = default

    def load(self) -> str:
        """Apply the saved language (or the default) and return it."""
        lang = self.default
        try:
            lang = json.loads(self.path.read_text()).get("language", self.default)
        except (OSError, ValueError):
            pass
        set_language(lang if lang in LANGUAGES else self.default)
        return current()

    def save(self, lang: str) -> None:
        set_language(lang)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"language": lang}))
