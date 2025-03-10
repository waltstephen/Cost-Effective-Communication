"""Backend registry so YAML configs can resolve ``llm.backend: mock``."""
from __future__ import annotations

from typing import Any, Callable, Dict

from dala.llm.base import LLMBackend

_REGISTRY: Dict[str, Callable[..., LLMBackend]] = {}


def register_backend(name: str):
    def _decorator(factory: Callable[..., LLMBackend]):
        _REGISTRY[name] = factory
        return factory
    return _decorator


def get_backend(name: str, **kwargs: Any) -> LLMBackend:
    if name not in _REGISTRY:
        _lazy_register(name)
    if name not in _REGISTRY:
        raise KeyError(f"Unknown backend {name!r}. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def _lazy_register(name: str) -> None:
    if name == "mock":
        from dala.llm.mock_backend import MockBackend
        _REGISTRY["mock"] = MockBackend
    elif name == "openai":
        from dala.llm.openai_backend import OpenAIBackend
        _REGISTRY["openai"] = OpenAIBackend
    elif name == "hf":
        from dala.llm.hf_backend import HFBackend
        _REGISTRY["hf"] = HFBackend
