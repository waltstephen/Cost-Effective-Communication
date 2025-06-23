#!/usr/bin/env python
"""Evaluate a DALA configuration on the test split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytorch_lightning as pl

from dala.config import build_datamodule, build_module, load_yaml
from dala.utils import get_logger, seed_everything


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    log = get_logger("dala.eval")
    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 0)))

    dm = build_datamodule(cfg)
    module = build_module(cfg)
    if args.checkpoint:
        module = module.__class__.load_from_checkpoint(args.checkpoint, cfg=module.cfg)

    trainer = pl.Trainer(**cfg.get("trainer", {}))
    result = trainer.test(module, datamodule=dm)
    log.info("test results: %s", result)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
