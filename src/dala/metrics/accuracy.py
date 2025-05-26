"""Simple online accuracy metrics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class Accuracy:
    correct: int = 0
    total: int = 0

    def update(self, correct: bool) -> None:
        self.total += 1
        if correct:
            self.correct += 1

    def compute(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def reset(self) -> None:
        self.correct = 0
        self.total = 0


@dataclass
class TaskAccuracy:
    """Per-task accuracy breakdown."""

    per_task: Dict[str, Accuracy] = field(default_factory=dict)

    def update(self, task: str, correct: bool) -> None:
        self.per_task.setdefault(task, Accuracy()).update(correct)

    def compute(self) -> Dict[str, float]:
        return {t: a.compute() for t, a in self.per_task.items()}

    def overall(self) -> float:
        total = sum(a.total for a in self.per_task.values())
        correct = sum(a.correct for a in self.per_task.values())
        return correct / total if total else 0.0
