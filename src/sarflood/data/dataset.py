"""Load a split into memory and serve augmented training crops.

The whole hand-labelled set is ~450 chips, so it fits in RAM; reading every chip once
keeps the GPU fed without a disk-bound data loader.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from sarflood.data.features import Normaliser, build_channels
from sarflood.data.sen1floods11 import load_dem, load_label, load_s1, read_split


@dataclass
class SplitArrays:
    chips: list[str]
    raw: list[np.ndarray]  # (C, H, W) float32 channels, NaN where missing
    labels: np.ndarray  # (N, H, W) int8: 1 water, 0 dry, -1 no data
    vv_db: list[np.ndarray]  # (H, W) VV dB, kept for the threshold baselines and figures


def load_split(data_dir: Path, split: str, channels: list[str], limit: int | None = None) -> SplitArrays:
    chips = read_split(data_dir, split)
    if limit:
        chips = chips[:limit]
    raw, labels, vv = [], [], []
    for chip in chips:
        s1 = load_s1(data_dir, chip)
        dem = load_dem(data_dir, chip) if any(c in ("elevation", "slope") for c in channels) else None
        raw.append(build_channels(s1, channels, dem))
        labels.append(load_label(data_dir, chip))
        vv.append(s1[0])
    return SplitArrays(chips=chips, raw=raw, labels=np.stack(labels), vv_db=vv)


def augment(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random 90-degree rotation and flips: radar water has no preferred orientation."""
    k = int(rng.integers(4))
    x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(0, 1))
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


class TrainCrops(Dataset):
    """``crops_per_chip`` random, augmented crops from every training chip per epoch."""

    def __init__(self, x: np.ndarray, y: np.ndarray, crop_size: int, crops_per_chip: int, seed: int):
        self.x, self.y = x, y
        self.crop = crop_size
        self.per_chip = crops_per_chip
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.x) * self.per_chip

    def __getitem__(self, idx: int):
        # Seeded from (seed, epoch, idx): reproducible regardless of worker count.
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        i = idx // self.per_chip
        _, h, w = self.x[i].shape
        top = int(rng.integers(h - self.crop + 1))
        left = int(rng.integers(w - self.crop + 1))
        x = self.x[i][:, top : top + self.crop, left : left + self.crop]
        y = self.y[i][top : top + self.crop, left : left + self.crop]
        x, y = augment(x, y, rng)
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def normalised_stack(arrays: SplitArrays, norm: Normaliser) -> np.ndarray:
    return np.stack([norm.apply(a) for a in arrays.raw])
