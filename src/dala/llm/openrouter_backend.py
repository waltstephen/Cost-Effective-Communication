"""OpenRouter backend — uses the OpenAI-compatible API at openrouter.ai.

OpenRouter exposes a single endpoint that proxies to dozens of model
providers (Anthropic, OpenAI, Mistral, Together, Groq, …), so a single
backend lets DALA run any of them by changing ``model`` in the YAML.

Enable with ``pip install dala[openai]`` and set ``OPENROUTER_API_KEY``.
"""
from __future__ import annotations

import os
from typing import List, Optional, Sequence

from dala.llm.base import LLMBackend, LLMResponse, Message


_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterBackend(LLMBackend):
    name = "openrouter"

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: str = _DEFAULT_BASE_URL,
        http_referer: Optional[str] = None,
        app_title: Optional[str] = "DALA",
        request_timeout: float = 60.0,
        extra_headers: Optional[dict] = None,
    ):
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "openai>=1.10 is required for OpenRouterBackend. "
                "Install with `pip install dala[openai]`."
            ) from e

        key = api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "OpenRouterBackend requires OPENROUTER_API_KEY (or an explicit api_key)."
            )

        # OpenRouter asks clients to identify themselves — optional but polite.
        headers = {}
        if http_referer:
            headers["HTTP-Referer"] = http_referer
        if app_title:
            headers["X-Title"] = app_title
        if extra_headers:
            headers.update(extra_headers)

        self.model = model
        self.base_url = base_url
        self.client = OpenAI(
            api_key=key,
            base_url=base_url,
            timeout=request_timeout,
            default_headers=headers or None,
        )

    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
        )
        choice = resp.choices[0]
        usage = resp.usage
        # OpenRouter occasionally omits usage when upstream providers don't
        # return it — fall back to a word-count estimate so downstream
        # budget accounting stays sane.
        if usage is None:
            prompt_tokens = sum(m.num_tokens() for m in messages)
            completion_tokens = max(1, len((choice.message.content or "").split()))
        else:
            prompt_tokens = usage.prompt_tokens
            completion_tokens = usage.completion_tokens
        return LLMResponse(
            text=choice.message.content or "",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            meta={
                "backend": self.name,
                "model": self.model,
                "finish_reason": choice.finish_reason,
                "provider": getattr(resp, "provider", None),
            },
        )
