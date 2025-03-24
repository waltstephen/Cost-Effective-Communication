"""Utility estimators: map a candidate message to a scalar "informational value".

The bid an agent submits is a function of this utility, so plugging in a
better estimator is the main research lever.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from dala.llm.base import LLMResponse, Message


class UtilityEstimator(Protocol):
    name: str

    def estimate(
        self,
        response: LLMResponse,
        *,
        history: Sequence[Message] = (),
        agent_id: Optional[str] = None,
    ) -> float:
        ...


@dataclass
class LogprobUtility:
    """Higher confidence = higher utility (uses response logprob)."""

    name: str = "logprob"
    default: float = 0.0

    def estimate(self, response, *, history=(), agent_id=None) -> float:
        lp = response.logprob if response.logprob is not None else self.default
        # Map logprob into ~[0, 1] with a soft sigmoid.
        return 1.0 / (1.0 + math.exp(-lp))


@dataclass
class EntropyUtility:
    """Lower entropy = higher utility, approximated from logprob magnitude."""

    name: str = "entropy"

    def estimate(self, response, *, history=(), agent_id=None) -> float:
        lp = response.logprob if response.logprob is not None else 0.0
        h = max(0.0, -lp)
        return math.exp(-h)


@dataclass
class HeuristicUtility:
    """Length + novelty heuristic used as the default in the paper's ablation.

    We reward messages that are long enough to be informative but not so long
    that they blow the budget, and that introduce tokens not already seen in
    the conversation history.
    """

    name: str = "heuristic"
    length_sweet_spot: int = 60
    novelty_weight: float = 0.5

    def estimate(self, response, *, history=(), agent_id=None) -> float:
        toks = response.text.split()
        if not toks:
            return 0.0
        # Length term: 1.0 at sweet spot, falls off quadratically.
        length_score = math.exp(-((len(toks) - self.length_sweet_spot) ** 2) / (2 * self.length_sweet_spot ** 2))

        seen = set()
        for m in history:
            seen.update(m.content.lower().split())
        novel = sum(1 for t in toks if t.lower() not in seen)
        novelty_score = novel / len(toks)

        return float((1 - self.novelty_weight) * length_score + self.novelty_weight * novelty_score)
