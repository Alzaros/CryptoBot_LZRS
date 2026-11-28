# KrakenBot

Bot de trading crypto pour Kraken qui **saute d'une crypto à l'autre**.

Le bot détient toujours une seule crypto d'un panier (BTC, ETH, SOL…). Toutes
les 30 minutes, il regarde si une autre crypto est devenue nettement
« bon marché » par rapport à celle qu'il détient. Si l'avantage dépasse les
frais, il vend et achète l'autre. Si tout le marché chute, il se met à
l'abri en EUR. Un garde-fou l'arrête s'il perd trop.

> ⚠️ Projet perso et expérimental. Le trading crypto peut faire perdre tout
> le capital engagé. N'y mets que ce que tu acceptes de perdre.

## État d'avancement

- [x] Stratégie + backtest honnête (frais, glissement, exécution à la bougie suivante)
- [x] Téléchargement de l'historique (données publiques, sans clé)
- [ ] Bot en direct en mode papier (ordres simulés) + Telegram
- [ ] Déploiement Docker sur le VPS
- [ ] Passage en réel

## Organisation du code

```
config.yaml            tous les réglages (panier, seuils, frais, garde-fou)
bot/
  config.py            lecture et vérification de config.yaml
  strategy.py          stratégie saut / tendance tout-ou-rien
  ensemble.py          stratégie tendance multi-durées, positions partielles
  backtest.py          rejoue la stratégie sur l'historique
  data.py              téléchargement et chargement des prix
  synthetic.py         prix inventés pour les tests
scripts/
  download_data.py     télécharge l'historique
  run_backtest.py      lance un backtest (--yearly, --no-guard, --mode...)
  check_pairs.py       liste les paires Kraken disponibles (EUR, BTC, ETH)
  sweep_trend.py       recherche robuste (2 périodes) pour le suivi de tendance
  sweep_ensemble.py    recherche robuste pour la stratégie ensemble
  sweep.py             compare plusieurs réglages d'un coup
tests/                 tests automatiques (python -m pytest)
```

## Installation

```bash
git clone https://github.com/Alzaros/KrakenBot.git
cd KrakenBot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest            # doit afficher "passed"
```

## Lancer un backtest

```bash
# 1. Télécharger l'historique en 30 min depuis 2022 (quelques minutes)
python -m scripts.download_data --start 2022-01-01

# 2. Lancer le backtest
python -m scripts.run_backtest
python -m scripts.run_backtest --start 2024-01-01 --trades   # sur une période, avec le détail des ordres
```

Le résultat compare la stratégie à deux références : **garder du BTC** et
**garder le panier** sans rien faire. Une stratégie qui ne bat pas ces
références ne vaut pas la peine de payer des frais.

L'historique vient des archives publiques de Binance (paires en USDT), car
Kraken ne fournit que 15 jours en 30 min via son API. Comme la stratégie
compare les cryptos entre elles, ces données sont représentatives.

## Comment la stratégie décide

1. Pour chaque crypto, on calcule son « prix habituel » (moyenne mobile sur
   `ratio_ema_hours`) et l'écart du prix actuel à cette moyenne.
2. **En EUR** : on achète la crypto la plus en dessous de son prix habituel.
3. **En crypto** : si une autre crypto est en dessous de la nôtre d'au moins
   `2 × (frais + glissement) + jump_margin`, on saute.
4. **Mode refuge** : si le panier est en moyenne `safe_exit_below` sous sa
   tendance longue, on passe en EUR jusqu'à ce qu'il repasse au-dessus.
5. **Garde-fou** : à `max_drawdown` de perte depuis le plus haut, on vend
   tout en EUR et le bot s'arrête.

Tous ces paramètres se règlent dans `config.yaml`.
