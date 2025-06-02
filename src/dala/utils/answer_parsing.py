"""Robust answer extraction from free-form agent responses."""
from __future__ import annotations

import re
from typing import Optional


_MCQ_PATTERNS = [
    re.compile(r"answer\s*(?:is|:)\s*([A-D])\b", re.IGNORECASE),
    re.compile(r"\bfinal\s+answer\s*(?:is|:)?\s*([A-D])\b", re.IGNORECASE),
    re.compile(r"^\s*([A-D])\s*[\.\)\:]", re.MULTILINE),
    re.compile(r"\b([A-D])\b"),
]


def parse_mcq_answer(text: str) -> Optional[str]:
    for pat in _MCQ_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


_NUM_PATTERNS = [
    re.compile(r"the\s+answer\s+is\s*[:\-]?\s*(-?\d+(?:[.,]\d+)?)", re.IGNORECASE),
    re.compile(r"####\s*(-?\d+(?:[.,]\d+)?)"),
    re.compile(r"=\s*(-?\d+(?:[.,]\d+)?)\s*$", re.MULTILINE),
]


def parse_numeric_answer(text: str) -> Optional[str]:
    for pat in _NUM_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).replace(",", "").rstrip(".")
    # Fallback: last number in the text.
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1].rstrip(".") if nums else None


_CODE_BLOCK = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)


def extract_code_block(text: str) -> str:
    m = _CODE_BLOCK.search(text)
    return m.group(1).strip() if m else text.strip()
