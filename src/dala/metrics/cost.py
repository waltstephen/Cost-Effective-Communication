"""Token cost metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TokenCost:
    per_example: List[int] = field(default_factory=list)
    per_agent: Dict[str, int] = field(default_factory=dict)

    def update(self, tokens: int, per_agent: Dict[str, int] | None = None) -> None:
        self.per_example.append(tokens)
        if per_agent:
            for k, v in per_agent.items():
                self.per_agent[k] = self.per_agent.get(k, 0) + v

    def total(self) -> int:
        return sum(self.per_example)

    def mean(self) -> float:
        return self.total() / len(self.per_example) if self.per_example else 0.0


@dataclass
class CostEfficiency:
    """Accuracy-per-1k-tokens — the headline metric in the DALA paper."""

    accuracy_sum: float = 0.0
    token_sum: int = 0
    n: int = 0

    def update(self, acc: float, tokens: int) -> None:
        self.accuracy_sum += acc
        self.token_sum += tokens
        self.n += 1

    def compute(self) -> float:
        if self.token_sum == 0:
            return 0.0
        mean_acc = self.accuracy_sum / max(1, self.n)
        avg_tokens = self.token_sum / max(1, self.n)
        return mean_acc / max(1e-9, avg_tokens / 1000.0)
