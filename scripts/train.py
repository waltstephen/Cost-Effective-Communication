#!/usr/bin/env python
"""Train the DALA bidding policy on a dataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``src/`` importable when running directly (no install required).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytorch_lightning as pl

from dala.config import build_datamodule, build_module, load_yaml
from dala.utils import get_logger, seed_everything


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/")
    args = parser.parse_args()

    log = get_logger("dala.train")
    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 0)))

    dm = build_datamodule(cfg)
    module = build_module(cfg)

    trainer_cfg = dict(cfg.get("trainer", {}))
    if args.max_epochs is not None:
        trainer_cfg["max_epochs"] = args.max_epochs
    trainer_cfg.setdefault("default_root_dir", args.output_dir)

    trainer = pl.Trainer(**trainer_cfg)
    trainer.fit(module, datamodule=dm)
    trainer.validate(module, datamodule=dm)

    log.info("training complete; alphas=%s", module.alpha.detach().tolist())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
