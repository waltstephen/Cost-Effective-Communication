"""Base agent interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from dala.llm.base import LLMBackend, Message


@dataclass
class AgentConfig:
    agent_id: str
    role: str = "worker"
    system_prompt: str = "You are a helpful expert collaborating with other agents."
    max_tokens: int = 256
    temperature: float = 0.7
    specialty: Optional[str] = None  # e.g. "math", "code", "knowledge"


@dataclass
class Agent:
    """A thin wrapper around an LLM backend with a persistent system prompt."""

    config: AgentConfig
    backend: LLMBackend
    memory: List[Message] = field(default_factory=list)

    @property
    def agent_id(self) -> str:
        return self.config.agent_id

    def compose_messages(self, context: List[Message]) -> List[Message]:
        sys = Message(role="system", content=self.config.system_prompt)
        return [sys, *self.memory, *context]

    def observe(self, message: Message) -> None:
        self.memory.append(message)

    def reset(self) -> None:
        self.memory.clear()
