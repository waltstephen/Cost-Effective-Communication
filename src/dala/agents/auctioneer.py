"""Auctioneer: drives multi-round auction-mediated dialogues among agents."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from dala.agents.bidder import BidderAgent
from dala.auction.budget import BudgetExhausted, BudgetTracker
from dala.auction.mechanism import (
    AuctionMechanism,
    AuctionResult,
    Bid,
    CombinatorialVCGAuction,
    FirstPriceAuction,
)
from dala.auction.utility import (
    TIER_SILENCE,
    TieredMessageFormatter,
    compute_value_density,
)
from dala.llm.base import Message


@dataclass
class AuctionRoundLog:
    round_idx: int
    bids: List[Bid]
    result: AuctionResult
    tokens_charged: int
    budget_snapshot: dict
    round_budget: Optional[int] = None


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
    use_value_density: bool = False
    tiered_formatter: Optional[TieredMessageFormatter] = None
    b_hard: Optional[int] = None
    use_secondary_prompt: bool = False

    def run(
        self,
        task_prompt: str,
        *,
        budget: BudgetTracker,
        role: str = "user",
        deterministic: bool = False,
    ) -> DialogueTranscript:
        transcript = DialogueTranscript()
        transcript.messages.append(Message(role=role, content=task_prompt))

        is_combinatorial = isinstance(self.mechanism, CombinatorialVCGAuction)
        agent_by_id = {ag.agent_id: ag for ag in self.agents}

        for round_idx in range(self.max_rounds):
            context = list(transcript.messages)
            b_max = budget.round_budget(round_idx, self.max_rounds, b_hard=self.b_hard)

            # 1. Collect candidate bids from all agents.
            bids: List[Bid] = []
            for agent in self.agents:
                try:
                    bid = agent.propose(context, deterministic=deterministic)
                except BudgetExhausted:
                    break
                bids.append(bid)

            # 1b. Optional DALA normalized value density (Eq. 3-4) + tiered content strategy.
            auction_bids = bids
            if self.use_value_density and bids:
                raw_vals = [float(b.meta.get("raw_value", b.utility)) for b in bids]
                lengths = [max(1, int(b.meta.get("message_tokens", max(1, b.completion_tokens)))) for b in bids]
                densities, density_bids = compute_value_density(raw_vals, lengths)

                filtered: List[Bid] = []
                for bid, rho, b_val in zip(bids, densities, density_bids):
                    bid.meta["value_density"] = rho
                    bid.value = b_val
                    if self.tiered_formatter is not None:
                        ag = agent_by_id.get(bid.agent_id)
                        fmt_msg, tier = self.tiered_formatter.format_message(
                            bid.message,
                            rho,
                            backend=ag.backend if ag is not None else None,
                            use_secondary_prompt=self.use_secondary_prompt,
                        )
                        bid.meta["tier"] = tier
                        if tier == TIER_SILENCE or not fmt_msg:
                            bid.message = ""
                            bid.value = 0.0
                            continue
                        bid.message = fmt_msg
                        new_len = max(1, len(fmt_msg.split()))
                        bid.completion_tokens = new_len
                        bid.meta["message_tokens"] = new_len
                    if bid.value > 0.0 and bid.message:
                        filtered.append(bid)
                auction_bids = filtered

            # 2. Run the auction mechanism.
            if is_combinatorial:
                result = self.mechanism.run(auction_bids, top_k=self.top_k, budget=b_max)
            else:
                result = self.mechanism.run(auction_bids, top_k=self.top_k)

            # 3. Charge tokens: prompt tokens for invoked agents; completion tokens
            #    only for winners (core cost-saving lever).
            charged = 0
            round_msg_cost = 0
            for bid in bids:
                ok = budget.try_charge(bid.agent_id, bid.prompt_tokens, round_idx=round_idx, kind="bid")
                if ok:
                    charged += bid.prompt_tokens
            for w in result.winners:
                ok = budget.try_charge(w.agent_id, w.completion_tokens, round_idx=round_idx, kind="message")
                if ok:
                    charged += w.completion_tokens
                    round_msg_cost += w.completion_tokens
            budget.record_round_cost(round_msg_cost)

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
                    round_budget=b_max,
                )
            )

            if budget.remaining == 0:
                break

        return transcript
