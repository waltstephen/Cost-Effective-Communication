#!/usr/bin/env python
"""End-to-end smoke runner: walks the test split and prints per-example traces.

Does not touch Lightning's trainer; purely drives :meth:`DALALightningModule.run_example`.
Useful for quick iteration and for CI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dala.config import build_datamodule, build_module, load_yaml
from dala.utils import get_logger, seed_everything


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    args = parser.parse_args()

    log = get_logger("dala.run")
    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 0)))

    dm = build_datamodule(cfg)
    dm.setup()
    module = build_module(cfg)

    loaders = {
        "train": dm.train_dataloader(),
        "validation": dm.val_dataloader(),
        "test": dm.test_dataloader(),
    }
    loader = loaders[args.split]

    correct = 0
    total = 0
    total_tokens = 0
    for batch in loader:
        for ex in batch:
            out = module.run_example(ex)
            total += 1
            correct += int(out["correct"])
            total_tokens += out["tokens"]
            log.info(
                "[%s] correct=%s tokens=%d rounds=%d pred=%r",
                ex.id,
                out["correct"],
                out["tokens"],
                out["rounds"],
                out["prediction"][:80],
            )
            if total >= args.max_examples:
                break
        if total >= args.max_examples:
            break

    summary = {
        "n": total,
        "accuracy": correct / total if total else 0.0,
        "mean_tokens": total_tokens / total if total else 0.0,
        "cost_efficiency": (correct / total) / max(1e-6, (total_tokens / total) / 1000.0) if total else 0.0,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
