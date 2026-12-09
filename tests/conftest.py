"""Tiny synthetic Sen1Floods11-style dataset: 64 x 64 chips where water is dark in VV and VH."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from sarflood.data.sen1floods11 import SPLIT_FILES, label_path, s1_path

SIZE = 64


def make_chip(rng: np.random.Generator, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """A chip with a water band whose position varies, a few NaNs and an unlabelled corner."""
    label = np.zeros((size, size), dtype=np.int16)
    start = int(rng.integers(5, size // 2))
    label[:, start : start + size // 4] = 1
    vv = np.where(label == 1, -22.0, -8.0) + rng.normal(0, 1.5, (size, size))
    vh = vv - 7 + rng.normal(0, 1.0, (size, size))
    s1 = np.stack([vv, vh]).astype(np.float32)
    s1[:, 0, :3] = np.nan
    label[-6:, -6:] = -1
    return s1, label


def write_chip(data_dir: Path, chip: str, s1: np.ndarray, label: np.ndarray) -> None:
    transform = from_origin(10.0, 5.0, 1e-4, 1e-4)
    common = {
        "driver": "GTiff",
        "height": s1.shape[1],
        "width": s1.shape[2],
        "crs": "EPSG:4326",
        "transform": transform,
    }
    for path, arr, dtype in (
        (s1_path(data_dir, chip), s1, "float32"),
        (label_path(data_dir, chip), label[None], "int16"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", count=arr.shape[0], dtype=dtype, **common) as dst:
            dst.write(arr.astype(dtype))


@pytest.fixture
def synthetic_data(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    data_dir = tmp_path / "s1f11"
    counts = {"train": 6, "valid": 3, "test": 3, "bolivia": 2}
    for split, n in counts.items():
        lines = []
        for i in range(n):
            chip = f"{'Bolivia' if split == 'bolivia' else 'Ghana'}_{split}{i}"
            write_chip(data_dir, chip, *make_chip(rng))
            lines.append(f"{chip}_S1Hand.tif,{chip}_LabelHand.tif")
        (data_dir / SPLIT_FILES[split]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_dir
