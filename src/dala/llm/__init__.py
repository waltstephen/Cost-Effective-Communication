"""LLM backends for DALA.

All backends implement the :class:`LLMBackend` protocol defined in
``llm.base``. This allows the auction loop to be driven identically by a
cheap mock (for tests) or by a real API such as OpenAI.
"""
from dala.llm.base import LLMBackend, LLMResponse, Message
from dala.llm.mock_backend import MockBackend
from dala.llm.registry import get_backend, list_backends, register_backend

__all__ = [
    "LLMBackend",
    "LLMResponse",
    "Message",
    "MockBackend",
    "get_backend",
    "list_backends",
    "register_backend",
]
