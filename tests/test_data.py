"""Ensure every dataset factory exposes a non-empty test split via the fallback."""
from dala.data.gsm8k import GSM8KDataset
from dala.data.humaneval import HumanEvalDataset
from dala.data.mmlu import MMLUDataset


def test_mmlu_fallback():
    ds = MMLUDataset(use_hf=False)
    items = ds("test")
    assert items and all(ex.task == "mmlu" for ex in items)


def test_gsm8k_fallback():
    ds = GSM8KDataset(use_hf=False)
    items = ds("test")
    assert items and all(ex.task == "gsm8k" for ex in items)


def test_humaneval_fallback():
    ds = HumanEvalDataset(use_hf=False)
    items = ds("test")
    assert items and all(ex.task == "humaneval" for ex in items)
