"""Auction mechanisms.

Four mechanisms are supported:

* :class:`CombinatorialVCGAuction` — DALA Algorithm 1 (AAAI 2026): budget-filtered
  0/1 knapsack Winner Determination Problem (WDP) via dynamic programming with
  exact Vickrey-Clarke-Groves (VCG) externality payments.
* :class:`FirstPriceAuction` — highest bidder wins and pays their own bid.
* :class:`SecondPriceAuction` — highest bidder wins and pays the second-highest
  bid (Vickrey). Incentive-compatible for truthful utility reporting.
* :class:`SoftmaxAuction` — stochastic tie-breaker sampling proportional to
  ``exp(bid / temperature)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple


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
    payments: Dict[str, float] = field(default_factory=dict)

    def winner_ids(self) -> List[str]:
        return [b.agent_id for b in self.winners]

    def payment_for(self, agent_id: str) -> float:
        return float(self.payments.get(agent_id, 0.0))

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
        payments = {b.agent_id: (b.value if b in winners else 0.0) for b in bids}
        return AuctionResult(
            winners=winners,
            losers=losers,
            clearing_price=price,
            mechanism=self.name,
            payments=payments,
        )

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
        payments = {b.agent_id: (price if b in winners else 0.0) for b in bids}
        return AuctionResult(
            winners=winners,
            losers=losers,
            clearing_price=price,
            mechanism=self.name,
            payments=payments,
        )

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
        payments = {b.agent_id: (price if b in chosen else 0.0) for b in bids}
        return AuctionResult(
            winners=chosen,
            losers=losers,
            clearing_price=price,
            mechanism=self.name,
            payments=payments,
        )


def _bid_length(bid: Bid) -> int:
    """Message token length L(m_i) used as item weight in the knapsack WDP."""
    if "message_tokens" in bid.meta:
        return max(1, int(bid.meta["message_tokens"]))
    if bid.completion_tokens > 0:
        return int(bid.completion_tokens)
    return max(1, len(bid.message.split()))


def _solve_knapsack(bids: Sequence[Bid], capacity: int) -> Tuple[float, List[int]]:
    """Exact 0/1 Knapsack DP maximizing sum(b_j) s.t. sum(L(m_j)) <= capacity.

    Returns ``(optimal_value, selected_indices)``. Ties are broken deterministically
    in favor of earlier bids in the already-sorted sequence.
    """
    n = len(bids)
    if n == 0 or capacity <= 0:
        return 0.0, []

    weights = [_bid_length(b) for b in bids]
    values = [float(b.value) for b in bids]

    # dp[i][w] = max total bid value using first i items with capacity w
    dp: List[List[float]] = [[0.0] * (capacity + 1) for _ in range(n + 1)]
    take: List[List[bool]] = [[False] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        wi = weights[i - 1]
        vi = values[i - 1]
        prev = dp[i - 1]
        curr = dp[i]
        trow = take[i]
        for w in range(capacity + 1):
            best = prev[w]
            if wi <= w:
                cand = prev[w - wi] + vi
                if cand > best + 1e-12:
                    best = cand
                    trow[w] = True
            curr[w] = best

    # Backtrack selected items.
    selected: List[int] = []
    w = capacity
    for i in range(n, 0, -1):
        if take[i][w]:
            selected.append(i - 1)
            w -= weights[i - 1]
    selected.reverse()
    return dp[n][capacity], selected


@dataclass
class CombinatorialVCGAuction:
    """DALA Combinatorial Auction with VCG Payment (Algorithm 1, Eq. 5-6).

    1. Budget filtering: retain non-empty bids with ``value > reserve_price`` and
       ``L(m_i) <= B_max``.
    2. Winner Determination Problem (WDP, Eq. 5): solve 0/1 Knapsack via DP to
       maximize ``sum_{a_j in S} b_j`` subject to ``sum_{a_j in S} L(m_j) <= B_max``.
    3. VCG Payment (Eq. 6): for each winner ``j in W_t``,
       ``p_j = V(W_t^{-j}) - V(W_t \\ {j})``; for non-winners ``p_i = 0``.
    """

    name: str = "combinatorial_vcg"
    reserve_price: float = 0.0
    default_budget: int = 512

    def run(
        self,
        bids: Sequence[Bid],
        *,
        top_k: int = 1,
        budget: Optional[int] = None,
    ) -> AuctionResult:
        b_max = int(self.default_budget if budget is None else budget)
        if b_max <= 0:
            payments = {b.agent_id: 0.0 for b in bids}
            return AuctionResult(
                winners=[],
                losers=list(bids),
                clearing_price=0.0,
                mechanism=self.name,
                payments=payments,
            )

        # Step 1: Budget filtering (Algorithm 1, line 4).
        valid = [
            b
            for b in bids
            if b.message and b.value > self.reserve_price and _bid_length(b) <= b_max
        ]
        if not valid:
            payments = {b.agent_id: 0.0 for b in bids}
            return AuctionResult(
                winners=[],
                losers=list(bids),
                clearing_price=0.0,
                mechanism=self.name,
                payments=payments,
            )

        # Deterministic ordering before DP.
        ranked = _sort_bids(valid)

        # Step 2: Solve WDP via 0/1 Knapsack DP (Eq. 5).
        total_value, winner_indices = _solve_knapsack(ranked, b_max)
        winner_set = set(winner_indices)
        winners = [ranked[i] for i in winner_indices]
        winner_ids_set = {w.agent_id for w in winners}
        losers = [b for b in bids if b.agent_id not in winner_ids_set]

        # Step 3: Exact VCG payments (Eq. 6):
        # p_j = V(W_t^{-j}) - V(W_t \ {j}), where V(W_t \ {j}) = total_value - b_j.
        payments: Dict[str, float] = {b.agent_id: 0.0 for b in bids}
        for idx in winner_indices:
            w_bid = ranked[idx]
            without_j = [b for k, b in enumerate(ranked) if k != idx]
            v_without_j, _ = _solve_knapsack(without_j, b_max)
            v_others_in_w = total_value - float(w_bid.value)
            payments[w_bid.agent_id] = max(0.0, v_without_j - v_others_in_w)

        clearing_price = sum(payments[w.agent_id] for w in winners)
        return AuctionResult(
            winners=winners,
            losers=losers,
            clearing_price=clearing_price,
            mechanism=self.name,
            payments=payments,
        )
