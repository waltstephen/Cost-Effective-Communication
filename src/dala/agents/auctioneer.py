"""Auctioneer: drives multi-round auction-mediated dialogues among agents."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from dala.agents.bidder import BidderAgent
from dala.auction.budget import BudgetExhausted, BudgetTracker
from dala.auction.mechanism import AuctionMechanism, AuctionResult, Bid, FirstPriceAuction
from dala.llm.base import Message


@dataclass
class AuctionRoundLog:
    round_idx: int
    bids: List[Bid]
    result: AuctionResult
    tokens_charged: int
    budget_snapshot: dict


@dataclass
class DialogueTranscript:
    messages: List[Message] = field(default_factory=list)
    rounds: List[AuctionRoundLog] = field(default_factory=list)

    def final_answer(self) -> str:
        # Return the last winning message, or empty string if nothing said.
        for r in reversed(self.rounds):
            if r.result.winners:
                return r.result.winners[0].message
        return ""


@dataclass
class Auctioneer:
    agents: Sequence[BidderAgent]
    mechanism: AuctionMechanism = field(default_factory=FirstPriceAuction)
    max_rounds: int = 4
    top_k: int = 1
    charge_losers_bids: bool = False  # charge losing bids' *bid tokens*? (off by default)

    def run(
        self,
        task_prompt: str,
        *,
        budget: BudgetTracker,
        role: str = "user",
    ) -> DialogueTranscript:
        transcript = DialogueTranscript()
        transcript.messages.append(Message(role=role, content=task_prompt))

        for round_idx in range(self.max_rounds):
            context = list(transcript.messages)

            # 1. Collect candidate bids — charge each bid's prompt tokens even on loss
            # because the LLM was still called. Completion tokens are only charged
            # for the winner(s).
            bids: List[Bid] = []
            for agent in self.agents:
                try:
                    bid = agent.propose(context)
                except BudgetExhausted:
                    break
                bids.append(bid)

            # 2. Run the mechanism.
            result = self.mechanism.run(bids, top_k=self.top_k)

            # 3. Charge tokens: prompt tokens for every invoked agent; completion
            #    tokens only for winners (this is the core cost-saving lever).
            charged = 0
            for bid in bids:
                ok = budget.try_charge(bid.agent_id, bid.prompt_tokens, round_idx=round_idx, kind="bid")
                if ok:
                    charged += bid.prompt_tokens
            for w in result.winners:
                ok = budget.try_charge(w.agent_id, w.completion_tokens, round_idx=round_idx, kind="message")
                if ok:
                    charged += w.completion_tokens

            # 4. Broadcast winning messages to all agents (observe) and transcript.
            for w in result.winners:
                msg = Message(role="assistant", content=f"[{w.agent_id}] {w.message}")
                transcript.messages.append(msg)
                for agent in self.agents:
                    agent.observe(msg)

            transcript.rounds.append(
                AuctionRoundLog(
                    round_idx=round_idx,
                    bids=bids,
                    result=result,
                    tokens_charged=charged,
                    budget_snapshot=budget.snapshot(),
                )
            )

            if budget.remaining == 0:
                break

        return transcript
