"""Auction mechanisms.

Two mechanisms are supported:

* :class:`FirstPriceAuction` — highest bidder wins and pays their own bid.
* :class:`SecondPriceAuction` — highest bidder wins and pays the second-highest
  bid (Vickrey). Incentive-compatible for truthful utility reporting.

Both support ``top_k`` winners (for multi-speaker rounds).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Protocol, Sequence


@dataclass
class Bid:
    agent_id: str
    value: float          # submitted bid (tokens willing to spend)
    utility: float        # estimated utility
    message: str
    prompt_tokens: int
    completion_tokens: int
    meta: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class AuctionResult:
    winners: List[Bid]
    losers: List[Bid]
    clearing_price: float
    mechanism: str

    def winner_ids(self) -> List[str]:
        return [b.agent_id for b in self.winners]


class AuctionMechanism(Protocol):
    name: str

    def run(self, bids: Sequence[Bid], *, top_k: int = 1) -> AuctionResult:
        ...


def _sort_bids(bids: Sequence[Bid]) -> List[Bid]:
    # Sort by bid value desc, break ties by utility then agent_id for determinism.
    return sorted(bids, key=lambda b: (-b.value, -b.utility, b.agent_id))


@dataclass
class FirstPriceAuction:
    name: str = "first_price"
    reserve_price: float = 0.0

    def run(self, bids: Sequence[Bid], *, top_k: int = 1) -> AuctionResult:
        eligible = [b for b in bids if b.value >= self.reserve_price and b.message]
        if not eligible:
            return AuctionResult(winners=[], losers=list(bids), clearing_price=0.0, mechanism=self.name)
        ranked = _sort_bids(eligible)
        winners = ranked[:top_k]
        losers = ranked[top_k:] + [b for b in bids if b not in eligible]
        price = winners[-1].value if winners else 0.0
        return AuctionResult(winners=winners, losers=losers, clearing_price=price, mechanism=self.name)


@dataclass
class SecondPriceAuction:
    name: str = "second_price"
    reserve_price: float = 0.0

    def run(self, bids: Sequence[Bid], *, top_k: int = 1) -> AuctionResult:
        eligible = [b for b in bids if b.value >= self.reserve_price and b.message]
        if not eligible:
            return AuctionResult(winners=[], losers=list(bids), clearing_price=0.0, mechanism=self.name)
        ranked = _sort_bids(eligible)
        winners = ranked[:top_k]
        losers = ranked[top_k:] + [b for b in bids if b not in eligible]
        if len(ranked) > top_k:
            price = ranked[top_k].value
        else:
            price = self.reserve_price
        return AuctionResult(winners=winners, losers=losers, clearing_price=price, mechanism=self.name)


@dataclass
class SoftmaxAuction:
    """Stochastic tie-breaker: sample winners proportional to exp(bid/tau)."""

    name: str = "softmax"
    temperature: float = 1.0
    reserve_price: float = 0.0
    seed: int = 0

    def run(self, bids: Sequence[Bid], *, top_k: int = 1) -> AuctionResult:
        import random

        eligible = [b for b in bids if b.value >= self.reserve_price and b.message]
        if not eligible:
            return AuctionResult(winners=[], losers=list(bids), clearing_price=0.0, mechanism=self.name)

        rng = random.Random(self.seed)
        logits = [b.value / max(self.temperature, 1e-6) for b in eligible]
        m = max(logits)
        weights = [math.exp(l - m) for l in logits]
        chosen: List[Bid] = []
        pool = list(eligible)
        w = list(weights)
        for _ in range(min(top_k, len(pool))):
            total = sum(w)
            r = rng.random() * total
            acc = 0.0
            for i, wi in enumerate(w):
                acc += wi
                if acc >= r:
                    chosen.append(pool.pop(i))
                    w.pop(i)
                    break
        losers = [b for b in bids if b not in chosen]
        price = min(c.value for c in chosen) if chosen else 0.0
        return AuctionResult(winners=chosen, losers=losers, clearing_price=price, mechanism=self.name)
