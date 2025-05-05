"""MMLU dataset loader with a tiny built-in fallback."""
from __future__ import annotations

from typing import List

from dala.data.datamodule import Example


_FALLBACK = [
    {
        "id": "mmlu-phys-1",
        "question": "A ball is dropped from rest. After 1 second (g=9.8 m/s^2), its speed is approximately?",
        "choices": ["2.0 m/s", "4.9 m/s", "9.8 m/s", "19.6 m/s"],
        "answer": "C",
        "subject": "physics",
    },
    {
        "id": "mmlu-hist-1",
        "question": "In what year did World War II end?",
        "choices": ["1943", "1944", "1945", "1946"],
        "answer": "C",
        "subject": "history",
    },
    {
        "id": "mmlu-bio-1",
        "question": "Which organelle is known as the powerhouse of the cell?",
        "choices": ["Ribosome", "Mitochondrion", "Nucleus", "Golgi apparatus"],
        "answer": "B",
        "subject": "biology",
    },
    {
        "id": "mmlu-math-1",
        "question": "What is the derivative of x^2 with respect to x?",
        "choices": ["x", "2x", "x^2", "2"],
        "answer": "B",
        "subject": "math",
    },
]


def _format(question: str, choices: list) -> str:
    letters = "ABCD"
    body = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
    return (
        "You will be given a multiple-choice question with four options labelled "
        "A, B, C and D. Think briefly about each option, then respond with a "
        "single uppercase letter corresponding to your final answer. Do not "
        "output anything else.\n\n"
        f"Question: {question}\n{body}\n\nAnswer:"
    )


class MMLUDataset:
    """Callable factory compatible with :class:`DALADataModule`."""

    def __init__(self, subjects: list | None = None, use_hf: bool = True):
        self.subjects = subjects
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

        hf_split = {"train": "dev", "validation": "validation", "test": "test"}[split]
        if self.subjects:
            dss = [load_dataset("cais/mmlu", s, split=hf_split) for s in self.subjects]
        else:
            dss = [load_dataset("cais/mmlu", "all", split=hf_split)]
        out: List[Example] = []
        for ds in dss:
            for i, row in enumerate(ds):
                answer_letter = "ABCD"[int(row["answer"])]
                out.append(
                    Example(
                        id=f"mmlu-{row.get('subject','?')}-{i}",
                        prompt=_format(row["question"], list(row["choices"])),
                        answer=answer_letter,
                        task="mmlu",
                        meta={"subject": row.get("subject")},
                    )
                )
        return out

    def _fallback(self, split: str) -> List[Example]:
        # Tiny built-in MCQ set so everything is runnable offline.
        items = [
            Example(
                id=row["id"],
                prompt=_format(row["question"], row["choices"]),
                answer=row["answer"],
                task="mmlu",
                meta={"subject": row["subject"]},
            )
            for row in _FALLBACK
        ]
        if split == "train":
            return items[:2]
        if split == "validation":
            return items[2:3]
        return items
