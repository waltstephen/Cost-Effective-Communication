"""Generic Lightning DataModule and the ``Example`` record used everywhere."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset


@dataclass
class Example:
    id: str
    prompt: str
    answer: str
    task: str
    meta: dict = field(default_factory=dict)


class _ListDataset(Dataset):
    def __init__(self, items: List[Example]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Example:
        return self.items[idx]


def _collate_passthrough(batch: List[Example]) -> List[Example]:
    return list(batch)


class DALADataModule(pl.LightningDataModule):
    """Generic datamodule — accepts a factory yielding ``Example`` items.

    The auction loop is not a differentiable batch computation, so we keep
    batch_size=1 by default and disable workers (dataset loading is cheap).
    """

    def __init__(
        self,
        factory: Callable[[str], List[Example]],
        *,
        batch_size: int = 1,
        num_workers: int = 0,
        max_examples: Optional[int] = None,
    ):
        super().__init__()
        self.factory = factory
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_examples = max_examples
        self._train: Optional[_ListDataset] = None
        self._val: Optional[_ListDataset] = None
        self._test: Optional[_ListDataset] = None

    # ------------------------------------------------------------------
    def _clip(self, items: List[Example]) -> List[Example]:
        if self.max_examples is not None:
            return items[: self.max_examples]
        return items

    def prepare_data(self) -> None:
        # Factories may download/cache their datasets here. Kept best-effort.
        for split in ("train", "validation", "test"):
            try:
                self.factory(split)
            except Exception:
                pass

    def setup(self, stage: Optional[str] = None) -> None:
        self._train = _ListDataset(self._clip(self.factory("train")))
        self._val = _ListDataset(self._clip(self.factory("validation")))
        self._test = _ListDataset(self._clip(self.factory("test")))

    def _loader(self, ds: _ListDataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=_collate_passthrough,
        )

    def train_dataloader(self) -> DataLoader:
        assert self._train is not None
        return self._loader(self._train, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        assert self._val is not None
        return self._loader(self._val, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        assert self._test is not None
        return self._loader(self._test, shuffle=False)
