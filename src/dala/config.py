"""Configuration loading and instantiation helpers."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

import yaml

from dala.data.datamodule import DALADataModule
from dala.data.gsm8k import GSM8KDataset
from dala.data.humaneval import HumanEvalDataset
from dala.data.mmlu import MMLUDataset
from dala.models.dala_module import DALAConfig, DALALightningModule


_DATASETS = {
    "mmlu": MMLUDataset,
    "gsm8k": GSM8KDataset,
    "humaneval": HumanEvalDataset,
}


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh)


def build_datamodule(cfg: Dict[str, Any]) -> DALADataModule:
    data_cfg = cfg["data"]
    name = data_cfg.pop("name")
    if name not in _DATASETS:
        raise KeyError(f"Unknown dataset {name}")
    factory_kwargs = data_cfg.pop("factory", {}) or {}
    factory = _DATASETS[name](**factory_kwargs)
    dm = DALADataModule(factory=factory, **data_cfg)
    # Put the name back so the caller can re-serialize the config.
    data_cfg["name"] = name
    return dm


def build_module(cfg: Dict[str, Any]) -> DALALightningModule:
    model_cfg = dict(cfg["model"])
    dcfg = DALAConfig(**model_cfg)
    return DALALightningModule(dcfg)


def dump_resolved(cfg: Dict[str, Any], path: str | Path) -> None:
    with open(path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
