#!/usr/bin/env python
"""Reproduce the headline accuracy / cost-efficiency numbers from the paper.

Runs a held-out slice of a task end-to-end and prints a compact summary
table. Intended to be cheap enough to run on a laptop in a few minutes with
a small OpenRouter model (default: ``openai/gpt-4o-mini``).

Usage
-----
    # Offline smoke (deterministic, accuracy bounded by the mock heuristic)
    python scripts/reproduce.py --task mmlu --backend mock --n 16

    # Real run against OpenRouter
    export OPENROUTER_API_KEY=sk-or-...
    python scripts/reproduce.py --task mmlu --backend openrouter \
                                --model anthropic/claude-3.5-haiku --n 32
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dala.data.gsm8k import GSM8KDataset
from dala.data.humaneval import HumanEvalDataset
from dala.data.mmlu import MMLUDataset
from dala.models.dala_module import DALAConfig, DALALightningModule
from dala.utils import get_logger, seed_everything


_TASKS = {
    "mmlu": (MMLUDataset, ["generalist", "knowledge", "math"]),
    "gsm8k": (GSM8KDataset, ["planner", "arithmetic", "verifier"]),
    "humaneval": (HumanEvalDataset, ["architect", "coder", "tester"]),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(_TASKS), default="mmlu")
    parser.add_argument("--backend", default="mock")
    parser.add_argument("--model", default=None, help="Model id (required for openai/openrouter).")
    parser.add_argument("--mechanism", default="second_price")
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--n", type=int, default=32, help="Number of test examples.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    log = get_logger("dala.reproduce")

    ds_cls, specialties = _TASKS[args.task]
    factory = ds_cls(use_hf=(args.backend != "mock"))
    examples = factory("test")[: args.n]
    log.info("loaded %d %s examples", len(examples), args.task)

    backend_kwargs = {}
    if args.model:
        backend_kwargs["model"] = args.model
    cfg = DALAConfig(
        n_agents=len(specialties),
        mechanism=args.mechanism,
        max_rounds=args.max_rounds,
        top_k=1,
        budget=args.budget,
        backend=args.backend,
        backend_kwargs=backend_kwargs,
        specialties=specialties,
    )
    module = DALALightningModule(cfg)

    correct = 0
    tokens_total = 0
    wall = 0.0
    for ex in examples:
        t0 = time.time()
        out = module.run_example(ex)
        wall += time.time() - t0
        correct += int(out["correct"])
        tokens_total += out["tokens"]
        log.info(
            "[%-16s] correct=%s tokens=%d rounds=%d",
            ex.id[:16],
            out["correct"],
            out["tokens"],
            out["rounds"],
        )

    n = len(examples)
    acc = correct / n if n else 0.0
    mean_tokens = tokens_total / n if n else 0.0
    cost_eff = acc / max(1e-9, mean_tokens / 1000.0)

    summary = {
        "task": args.task,
        "backend": args.backend,
        "model": args.model,
        "mechanism": args.mechanism,
        "budget": args.budget,
        "n": n,
        "accuracy": acc,
        "mean_tokens": mean_tokens,
        "cost_efficiency": cost_eff,
        "wall_seconds": wall,
    }
    print()
    print(f"  task            : {args.task}")
    print(f"  backend         : {args.backend}  ({args.model or '-'})")
    print(f"  mechanism       : {args.mechanism}  budget={args.budget}  rounds={args.max_rounds}")
    print(f"  accuracy        : {acc:.3f}   ({correct}/{n})")
    print(f"  mean tokens     : {mean_tokens:.1f}")
    print(f"  cost efficiency : {cost_eff:.3f}   (accuracy / 1k-tokens)")
    print(f"  wall time       : {wall:.1f}s")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(summary, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
