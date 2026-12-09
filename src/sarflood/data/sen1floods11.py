"""Sen1Floods11 hand-labelled chips: official splits, download and loading.

The dataset (Bonafilia et al., 2020) is public in the Google Cloud bucket ``gs://sen1floods11``.
Each chip is 512 x 512 pixels (about 10 m) in EPSG:4326:

* ``S1Hand/<chip>_S1Hand.tif``       2 bands, VV and VH backscatter in dB (float32, may hold NaN)
* ``LabelHand/<chip>_LabelHand.tif``  1 band: 1 = water, 0 = not water, -1 = no data (not labelled)

Files are fetched over plain HTTPS, so no Google account or ``gsutil`` is needed.
"""

from __future__ import annotations

import csv
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio

BUCKET_URL = "https://storage.googleapis.com/sen1floods11/v1.1"
SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}
NODATA_LABEL = -1


def default_data_dir() -> Path:
    return Path(os.environ.get("SARFLOOD_DATA_DIR", "data/sen1floods11"))


def s1_path(data_dir: Path, chip: str) -> Path:
    return Path(data_dir) / "S1Hand" / f"{chip}_S1Hand.tif"


def label_path(data_dir: Path, chip: str) -> Path:
    return Path(data_dir) / "LabelHand" / f"{chip}_LabelHand.tif"


def dem_path(data_dir: Path, chip: str) -> Path:
    return Path(data_dir) / "DEMHand" / f"{chip}_DEM.tif"


def read_split(data_dir: Path, split: str) -> list[str]:
    """Chip ids (e.g. ``Ghana_103272``) listed in an official split file."""
    path = Path(data_dir) / SPLIT_FILES[split]
    chips = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if row and row[0].strip():
                chips.append(row[0].strip().removesuffix(".tif").removesuffix("_S1Hand"))
    return chips


def _fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        fh.write(resp.read())
    tmp.replace(dest)


def download(data_dir: Path, splits: list[str] | None = None, workers: int = 16) -> int:
    """Fetch split files and every chip they list; returns the number of chips. Skips files present."""
    data_dir = Path(data_dir)
    splits = splits or list(SPLIT_FILES)
    for split in splits:
        _fetch(f"{BUCKET_URL}/splits/flood_handlabeled/{SPLIT_FILES[split]}", data_dir / SPLIT_FILES[split])
    chips = sorted({c for s in splits for c in read_split(data_dir, s)})
    jobs = []
    for chip in chips:
        base = f"{BUCKET_URL}/data/flood_events/HandLabeled"
        jobs.append((f"{base}/S1Hand/{chip}_S1Hand.tif", s1_path(data_dir, chip)))
        jobs.append((f"{base}/LabelHand/{chip}_LabelHand.tif", label_path(data_dir, chip)))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: _fetch(*job), jobs))
    return len(chips)


def load_s1(data_dir: Path, chip: str) -> np.ndarray:
    """(2, H, W) float32: VV and VH in dB, NaN where missing."""
    with rasterio.open(s1_path(data_dir, chip)) as src:
        return src.read().astype(np.float32)


def load_label(data_dir: Path, chip: str) -> np.ndarray:
    """(H, W) int8 with 1 water, 0 dry, -1 no data."""
    with rasterio.open(label_path(data_dir, chip)) as src:
        return src.read(1).astype(np.int8)


def load_dem(data_dir: Path, chip: str) -> np.ndarray:
    """(2, H, W) float32: elevation (m) and slope (degrees) on the chip's grid."""
    with rasterio.open(dem_path(data_dir, chip)) as src:
        return src.read().astype(np.float32)
