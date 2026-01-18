"""Bidder agent: generates a candidate message and bids for the right to send it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

import torch

from dala.agents.base import Agent, AgentConfig
from dala.auction.mechanism import Bid
from dala.auction.utility import UtilityEstimator, HeuristicUtility
from dala.llm.base import LLMBackend, Message

if TYPE_CHECKING:
    from dala.models.mappo import StateCritic, TokenImportanceActor


@dataclass
class BiddingPolicy:
    """Map utility -> bid value.

    Legacy linear policy: ``bid = alpha * utility * tokens``.
    Used when value-density bidding is not enabled.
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
        actor: Optional["TokenImportanceActor"] = None,
        critic: Optional["StateCritic"] = None,
    ):
        super().__init__(config=config, backend=backend)
        self.utility = utility or HeuristicUtility()
        self.policy = policy or BiddingPolicy()
        self.actor = actor
        self.critic = critic

    def _observation_text(self, context: List[Message]) -> str:
        return "\n".join(m.content for m in [*self.memory, *context])

    def propose(self, context: List[Message], *, deterministic: bool = False) -> Bid:
        msgs = self.compose_messages(context)
        observation = self._observation_text(context)
        extra_meta: dict = {"observation": observation}

        if self.actor is not None:
            with torch.no_grad():
                sample = self.actor.sample(observation, deterministic=deterministic)
                old_value = float(self.critic(observation).item()) if self.critic is not None else 0.0
            # Replace the latest context message with the token-importance annotated prompt
            # while preserving system prompt and prior dialogue memory.
            annotated_msg = Message(role="user", content=sample.annotated_prompt)
            msgs_for_llm = [*msgs[:-1], annotated_msg] if msgs else [annotated_msg]
            extra_meta.update(
                {
                    "action": sample.action.detach().cpu(),
                    "old_log_prob": float(sample.log_prob.item()),
                    "old_value": old_value,
                    "annotated_prompt": sample.annotated_prompt,
                }
            )
        else:
            msgs_for_llm = msgs

        resp = self.backend.generate(
            msgs_for_llm,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
        )
        u = self.utility.estimate(resp, history=msgs, agent_id=self.agent_id)
        v = self.policy(u, resp.total_tokens)
        extra_meta["raw_value"] = u
        extra_meta["message_tokens"] = max(1, resp.completion_tokens)
        return Bid(
            agent_id=self.agent_id,
            value=v,
            utility=u,
            message=resp.text,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            meta={"role": self.config.role, "specialty": self.config.specialty, **resp.meta, **extra_meta},
        )
