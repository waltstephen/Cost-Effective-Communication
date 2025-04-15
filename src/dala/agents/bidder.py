"""Bidder agent: generates a candidate message and bids for the right to send it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from dala.agents.base import Agent, AgentConfig
from dala.auction.mechanism import Bid
from dala.auction.utility import UtilityEstimator, HeuristicUtility
from dala.llm.base import LLMBackend, Message


@dataclass
class BiddingPolicy:
    """Map utility -> bid value.

    The paper recommends a linear policy: ``bid = alpha * utility * tokens``
    clipped to the remaining per-agent budget. ``alpha`` controls aggressiveness.
    """

    alpha: float = 1.0
    min_bid: float = 0.0
    max_bid: Optional[float] = None

    def __call__(self, utility: float, tokens: int) -> float:
        b = self.alpha * max(0.0, utility) * max(1, tokens)
        if self.max_bid is not None:
            b = min(b, self.max_bid)
        return max(self.min_bid, b)


class BidderAgent(Agent):
    def __init__(
        self,
        config: AgentConfig,
        backend: LLMBackend,
        *,
        utility: Optional[UtilityEstimator] = None,
        policy: Optional[BiddingPolicy] = None,
    ):
        super().__init__(config=config, backend=backend)
        self.utility = utility or HeuristicUtility()
        self.policy = policy or BiddingPolicy()

    def propose(self, context: List[Message]) -> Bid:
        msgs = self.compose_messages(context)
        resp = self.backend.generate(
            msgs,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        u = self.utility.estimate(resp, history=msgs, agent_id=self.agent_id)
        v = self.policy(u, resp.total_tokens)
        return Bid(
            agent_id=self.agent_id,
            value=v,
            utility=u,
            message=resp.text,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            meta={"role": self.config.role, "specialty": self.config.specialty, **resp.meta},
        )
