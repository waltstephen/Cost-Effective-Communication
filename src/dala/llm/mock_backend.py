"""Deterministic mock LLM backend for tests and smoke runs.

The mock implements a simple heuristic: it answers by picking the choice that
shares the most word-overlap with the prompt, or echoes a canned format for
code / free-form tasks. This is enough to exercise the auction machinery,
give deterministic unit tests, and produce plausible end-to-end numbers
without any network access.
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import List, Optional, Sequence

from dala.llm.base import LLMBackend, LLMResponse, Message


_CHOICE_RE = re.compile(r"([A-D])\.\s*(.+)")


class MockBackend(LLMBackend):
    name = "mock"

    def __init__(self, seed: int = 0, fail_rate: float = 0.0):
        self.seed = seed
        self.fail_rate = fail_rate
        self._rng = random.Random(seed)

    # --- helpers ----------------------------------------------------------
    def _hash_pick(self, prompt: str, n: int) -> int:
        digest = hashlib.sha1(prompt.encode("utf-8")).digest()
        return digest[0] % max(1, n)

    def _answer_mcq(self, prompt: str) -> str:
        matches = _CHOICE_RE.findall(prompt)
        if not matches:
            return "A"
        q = prompt.lower()
        best, best_score = matches[0][0], -1
        for letter, text in matches:
            score = sum(1 for w in re.findall(r"\w+", text.lower()) if w in q)
            if score > best_score:
                best, best_score = letter, score
        # Inject a small deterministic twist so different agents differ.
        if self._rng.random() < 0.15:
            best = matches[self._hash_pick(prompt, len(matches))][0]
        return best

    # --- public API -------------------------------------------------------
    def generate(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None,
    ) -> LLMResponse:
        prompt = "\n".join(m.content for m in messages)
        if self.fail_rate and self._rng.random() < self.fail_rate:
            text = ""
        elif "```python" in prompt or "def " in prompt:
            text = "```python\ndef solve():\n    return 0\n```"
        elif _CHOICE_RE.search(prompt):
            text = f"Answer: {self._answer_mcq(prompt)}"
        elif any(tok in prompt.lower() for tok in ("calculate", "compute", "sum")):
            # Crude arithmetic attempt.
            nums = [int(x) for x in re.findall(r"-?\d+", prompt)]
            ans = sum(nums[-2:]) if len(nums) >= 2 else (nums[0] if nums else 0)
            text = f"The answer is {ans}"
        else:
            text = "I propose we continue collaboratively."

        pt = sum(m.num_tokens() for m in messages)
        ct = max(1, min(max_tokens, len(text.split())))
        return LLMResponse(
            text=text,
            prompt_tokens=pt,
            completion_tokens=ct,
            logprob=-abs(hash(text)) % 1000 / 1000.0,
            meta={"backend": self.name, "temperature": temperature},
        )
