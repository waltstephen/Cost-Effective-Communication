#!/usr/bin/env python
"""Reproduce Figure 3 of the paper: accuracy vs. token budget."""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dala.config import build_datamodule, build_module, load_yaml
from dala.utils import get_logger, seed_everything


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/budget_sweep.yaml")
    parser.add_argument("--output", type=str, default="outputs/budget_sweep.json")
    args = parser.parse_args()

    log = get_logger("dala.sweep")
    cfg = load_yaml(args.config)
    budgets = cfg["sweep"]["budgets"]
    seed_everything(int(cfg.get("seed", 0)))

    results = []
    for budget in budgets:
        c = deepcopy(cfg)
        c["model"]["budget"] = budget
        dm = build_datamodule(c)
        dm.setup()
        module = build_module(c)

        correct = 0
        total = 0
        tokens = 0
        for batch in dm.test_dataloader():
            for ex in batch:
                out = module.run_example(ex)
                total += 1
                correct += int(out["correct"])
                tokens += out["tokens"]
        acc = correct / total if total else 0.0
        mean_tokens = tokens / total if total else 0.0
        log.info("budget=%d acc=%.3f mean_tokens=%.1f", budget, acc, mean_tokens)
        results.append({"budget": budget, "accuracy": acc, "mean_tokens": mean_tokens, "n": total})

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
