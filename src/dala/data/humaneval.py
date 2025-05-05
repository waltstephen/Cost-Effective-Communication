"""HumanEval code-completion dataset."""
from __future__ import annotations

from typing import List

from dala.data.datamodule import Example


_FALLBACK = [
    {
        "id": "he-add",
        "prompt": "def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n",
        "answer": "    return a + b\n",
    },
    {
        "id": "he-is_even",
        "prompt": "def is_even(n):\n    \"\"\"Return True if n is even.\"\"\"\n",
        "answer": "    return n % 2 == 0\n",
    },
]


def _format(prompt: str) -> str:
    return (
        "Complete the following Python function. "
        "Return only the body of the function inside a single ```python block.\n\n"
        f"{prompt}"
    )


class HumanEvalDataset:
    def __init__(self, use_hf: bool = True):
        self.use_hf = use_hf

    def __call__(self, split: str) -> List[Example]:
        if self.use_hf:
            try:
                return self._load_hf(split)
            except Exception:
                pass
        return self._fallback(split)

    def _load_hf(self, split: str) -> List[Example]:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("openai_humaneval", split="test")
        # The benchmark ships only a test split; we reuse it for all splits to
        # keep the DataModule interface uniform.
        out: List[Example] = []
        for row in ds:
            out.append(
                Example(
                    id=row["task_id"],
                    prompt=_format(row["prompt"]),
                    answer=row["canonical_solution"],
                    task="humaneval",
                    meta={"entry_point": row["entry_point"], "test": row["test"]},
                )
            )
        if split == "train":
            return out[:8]
        if split == "validation":
            return out[8:16]
        return out[16:]

    def _fallback(self, split: str) -> List[Example]:
        items = [
            Example(id=r["id"], prompt=_format(r["prompt"]), answer=r["answer"], task="humaneval")
            for r in _FALLBACK
        ]
        if split == "train":
            return items[:1]
        if split == "validation":
            return items[1:]
        return items
