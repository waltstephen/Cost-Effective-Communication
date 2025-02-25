"""Abstract LLM backend interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Sequence


@dataclass
class Message:
    role: str
    content: str

    def num_tokens(self) -> int:
        # Cheap word-based approximation; swapped for tiktoken when available.
        return max(1, len(self.content.split()))


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    logprob: Optional[float] = None
    meta: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMBackend(Protocol):
    """Minimal synchronous chat interface."""

    name: str

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        ...
