"""
Order routing between assets, without going through EUR when possible.

The strategies only say "hold X% of each coin, the rest in cash". This module
turns the change of every position into the cheapest list of orders:

  1. Coins that must shrink are matched with coins that must grow (largest
     first), so ETH -> SOL is ONE swap instead of "sell ETH to EUR, buy SOL".
  2. Each swap uses a direct pair when Kraken has one (SOL/BTC, ETH/BTC...),
     otherwise goes through an intermediary ("hub", e.g. BTC or USDC):
     XRP -> BTC -> TRX. The cheapest route wins (fee + slippage of each leg).
  3. Legs that share the same pair are merged, so selling one coin to buy two
     others through BTC is 3 orders, not 4.

The "cash" asset is what the bot holds when it is out of the market. With
cash = EUR, every move to cash is a sale to EUR (taxable in France). With
cash = USDC, the bot never touches EUR: crypto -> crypto exchanges, stablecoins
included, are not taxable in France; only the final withdrawal to EUR is.

Like the strategies, this module never talks to Kraken: it is shared by the
paper broker, the real broker and the backtests.
"""

from dataclasses import dataclass
from typing import Callable

Pair = tuple[str, str]  # (base, quote), e.g. ("ETH", "BTC") = ETH priced in BTC


@dataclass
class Leg:
    src: str          # asset given
    dst: str          # asset received
    value: float      # value given, in EUR (before fees)
    pair: Pair        # Kraken pair used
    stage: int = 0    # 0 = from a coin being sold, 1 = out of an intermediary

    @property
    def side(self) -> str:
        """Order side on the pair: buy the base with the quote, or sell the base."""
        return "sell" if self.src == self.pair[0] else "buy"

    @property
    def symbol(self) -> str:
        return f"{self.pair[0]}/{self.pair[1]}"


def find_pair(a: str, b: str, pairs: set[Pair]) -> Pair | None:
    if (a, b) in pairs:
        return (a, b)
    if (b, a) in pairs:
        return (b, a)
    return None


def best_route(src: str, dst: str, pairs: set[Pair], hubs: list[str],
               leg_cost: Callable[[Pair], float], fallback_hub: str | None = "EUR") -> list[Pair] | None:
    """Cheapest route from src to dst: a direct pair, or two legs through a hub.

    The fallback hub (EUR) is only used when nothing else works: going through
    EUR is a sale to EUR, taxable in France, which costs far more than a bit
    of extra slippage on a crypto/crypto pair.
    """
    direct = find_pair(src, dst, pairs)
    options = [(leg_cost(direct), 1, [direct])] if direct else []
    for tries in (hubs, [fallback_hub] if fallback_hub else []):
        for h in tries:
            if h in (src, dst):
                continue
            p1, p2 = find_pair(src, h, pairs), find_pair(h, dst, pairs)
            if p1 and p2:
                keep = 1 - leg_cost(p1)
                options.append((1 - keep * (1 - leg_cost(p2)), 2, [p1, p2]))
        if options:
            return min(options, key=lambda o: (o[0], o[1]))[2]
    return None


def _match(deltas: dict[str, float], cash: str | None) -> list[tuple[str, str, float, int]]:
    """(from, to, EUR value, first stage) moves that realise the deltas.

    With cash given, every move goes through it (sell to cash, then buy from
    cash: the old behaviour). Otherwise shrinking assets are matched with
    growing ones, largest first.
    """
    sellers = {a: -v for a, v in deltas.items() if v < -1e-9}
    buyers = {a: v for a, v in deltas.items() if v > 1e-9}
    if cash is not None:
        moves = [(a, cash, v, 0) for a, v in sellers.items() if a != cash]
        return moves + [(cash, a, v, 2) for a, v in buyers.items() if a != cash]
    moves = []
    while sellers and buyers:
        s = max(sellers, key=sellers.get)
        b = max(buyers, key=buyers.get)
        amount = min(sellers[s], buyers[b])
        for book, key in ((sellers, s), (buyers, b)):
            book[key] -= amount
            if book[key] <= 1e-9:
                del book[key]
        moves.append((s, b, amount, 0))
    return moves


def plan(deltas: dict[str, float], pairs: set[Pair], hubs: list[str], leg_cost: Callable[[Pair], float],
         min_value: float = 0.0, via_cash: str | None = None, fallback_hub: str | None = "EUR") -> list[Leg]:
    """Orders that move every asset by deltas[asset] (EUR value, + = buy, - = sell).

    deltas should include the cash asset, so that sales have somewhere to go
    (sum of deltas ~ 0). Moves smaller than min_value are skipped (Kraken
    minimum order size): the gap stays until the next rebalance.
    via_cash: name of the cash asset to send everything through it (no swaps).
    Returns the legs in execution order.
    """
    merged: dict[tuple[str, str, int], Leg] = {}
    for s, b, amount, first_stage in _match(deltas, via_cash):
        if amount < min_value:
            continue
        route = best_route(s, b, pairs, hubs, leg_cost, fallback_hub)
        if route is None:
            raise ValueError(f"no Kraken pair to go from {s} to {b} (direct or through {hubs})")
        if len(route) == 1:
            assets = [s, b]
        else:
            hub = route[0][1] if route[0][0] == s else route[0][0]
            assets = [s, hub, b]
        value = amount
        for i, pair in enumerate(route):
            key = (assets[i], assets[i + 1], first_stage + i)
            if key in merged:
                merged[key].value += value
            else:
                merged[key] = Leg(assets[i], assets[i + 1], value, pair, first_stage + i)
            value *= 1 - leg_cost(pair)  # the hub received a bit less than it passes on
    return sorted(merged.values(), key=lambda leg: leg.stage)


def default_leg_cost(fee_rate: float, slippage: float, cross_slippage: float,
                     liquid_quotes: tuple[str, ...] = ("EUR", "USD", "USDC"),
                     per_pair: dict[str, float] | None = None) -> Callable[[Pair], float]:
    """Fee + slippage of one order: crypto/crypto pairs are less liquid than
    fiat or stablecoin pairs, so they get a higher slippage. per_pair
    ({"TRX/BTC": 0.003}) overrides the slippage of a pair, e.g. with the
    spreads measured by scripts/measure_spreads.py."""
    per_pair = per_pair or {}

    def cost(pair: Pair) -> float:
        known = per_pair.get(f"{pair[0]}/{pair[1]}")
        if known is not None:
            return fee_rate + known
        return fee_rate + (slippage if pair[1] in liquid_quotes else cross_slippage)

    return cost
