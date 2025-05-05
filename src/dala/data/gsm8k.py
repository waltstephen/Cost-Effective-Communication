"""GSM8K grade-school math dataset."""
from __future__ import annotations

from typing import List

from dala.data.datamodule import Example


_FALLBACK = [
    ("gsm-1", "Jane has 3 apples and buys 4 more. How many apples does she have now?", "7"),
    ("gsm-2", "A train travels 60 km in 1 hour and 120 km in the next 2 hours. What is its average speed in km/h?", "60"),
    ("gsm-3", "If x + 5 = 12, what is x?", "7"),
    ("gsm-4", "There are 24 cookies shared equally among 6 kids. How many cookies per kid?", "4"),
]


def _format(question: str) -> str:
    return (
        "Solve the following math problem. "
        "Conclude your response with 'The answer is <number>'.\n\n"
        f"Problem: {question}\n"
    )


class GSM8KDataset:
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

        hf_split = {"train": "train", "validation": "train", "test": "test"}[split]
        ds = load_dataset("gsm8k", "main", split=hf_split)
        out: List[Example] = []
        for i, row in enumerate(ds):
            # Reference answer is after '#### '.
            ans = row["answer"].split("#### ")[-1].strip()
            out.append(
                Example(
                    id=f"gsm8k-{split}-{i}",
                    prompt=_format(row["question"]),
                    answer=ans,
                    task="gsm8k",
                    meta={"reasoning": row["answer"]},
                )
            )
        return out

    def _fallback(self, split: str) -> List[Example]:
        items = [Example(id=i, prompt=_format(q), answer=a, task="gsm8k") for i, q, a in _FALLBACK]
        if split == "train":
            return items[:2]
        if split == "validation":
            return items[2:3]
        return items
