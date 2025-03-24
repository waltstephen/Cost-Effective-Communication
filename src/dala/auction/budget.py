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
    per_agent: Dict[str, int] = field(default_factory=dict)
    history: List[BudgetEvent] = field(default_factory=list)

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

    def snapshot(self) -> Dict[str, Optional[int]]:
        return {"total": self.total, "spent": self.spent, "remaining": self.remaining}

    def reset(self) -> None:
        self.spent = 0
        self.per_agent.clear()
        self.history.clear()
