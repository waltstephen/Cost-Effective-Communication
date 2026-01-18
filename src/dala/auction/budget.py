"""Token-budget tracking for auction rounds.

A :class:`BudgetTracker` is shared across all agents in a task. Every
generation deducts ``prompt_tokens + completion_tokens`` (or an estimate
thereof) and once the budget is exhausted the auctioneer falls back to a
"silent" policy — agents cannot spend any more tokens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class BudgetEvent:
    agent_id: str
    round_idx: int
    tokens: int
    kind: str  # "bid" | "message" | "auctioneer"


@dataclass
class BudgetTracker:
    total: int
    spent: int = 0
    b_hard: Optional[int] = None
    per_agent: Dict[str, int] = field(default_factory=dict)
    history: List[BudgetEvent] = field(default_factory=list)
    round_costs: List[int] = field(default_factory=list)
    # ------------------------------------------------------------------
    @property
    def remaining(self) -> int:
        return max(0, self.total - self.spent)

    def can_spend(self, tokens: int) -> bool:
        return self.spent + tokens <= self.total

    def charge(self, agent_id: str, tokens: int, *, round_idx: int = 0, kind: str = "message") -> None:
        if tokens < 0:
            raise ValueError("cannot charge negative tokens")
        if not self.can_spend(tokens):
            raise BudgetExhausted(
                f"budget of {self.total} exceeded (tried to spend {tokens}, already {self.spent})"
            )
        self.spent += tokens
        self.per_agent[agent_id] = self.per_agent.get(agent_id, 0) + tokens
        self.history.append(
            BudgetEvent(agent_id=agent_id, round_idx=round_idx, tokens=tokens, kind=kind)
        )

    def try_charge(self, agent_id: str, tokens: int, **kw) -> bool:
        try:
            self.charge(agent_id, tokens, **kw)
            return True
        except BudgetExhausted:
            return False

    def round_budget(
        self,
        round_idx: int,
        max_rounds: int,
        b_hard: Optional[int] = None,
    ) -> int:
        """Hierarchical dynamic round budget (DALA §3.3):

        ``B_round^(t) = (B_episode - sum_{k<t} C^(k)) / (T - t + 1)``
        ``B_max^(t)   = min(B_round^(t), B_hard)``

        Here ``round_idx`` is 0-indexed (0..T-1), so ``T - round_idx`` rounds
        remain including the current round (matching 1-indexed ``T - t + 1``).
        """
        if max_rounds <= 0:
            raise ValueError("max_rounds must be positive")
        remaining_rounds = max(1, max_rounds - max(0, round_idx))
        b_round = self.remaining // remaining_rounds
        hard = b_hard if b_hard is not None else self.b_hard
        if hard is not None:
            return max(0, min(b_round, int(hard)))
        return max(0, b_round)

    def record_round_cost(self, cost: int) -> None:
        """Record actual round communication cost C^(t) = sum_{a_j in W_t} L(m_j^(t))."""
        self.round_costs.append(max(0, int(cost)))

    def snapshot(self) -> Dict[str, Optional[int]]:
        return {"total": self.total, "spent": self.spent, "remaining": self.remaining}

    def reset(self) -> None:
        self.spent = 0
        self.per_agent.clear()
        self.history.clear()
        self.round_costs.clear()
