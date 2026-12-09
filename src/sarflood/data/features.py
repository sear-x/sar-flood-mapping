"""Turn raw rasters into model input channels, and normalise them with training statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Backscatter is clipped to this dB range before anything else; it tames rare bright outliers
# (corner reflectors, layover) without touching the dark-water range that matters.
DB_RANGE = (-50.0, 5.0)

CHANNELS = {
    "vv": "VV backscatter (dB)",
    "vh": "VH backscatter (dB)",
    "vv_minus_vh": "VV - VH in dB (the log of the VV/VH ratio)",
    "elevation": "Copernicus DEM elevation relative to the chip median (m)",
    "slope": "terrain slope from the Copernicus DEM (degrees)",
}


def build_channels(s1_db: np.ndarray, channels: list[str], dem: np.ndarray | None = None) -> np.ndarray:
    """Stack the requested channels into a (C, H, W) float32 array. NaN marks missing input.

    ``s1_db`` is (2, H, W) VV, VH in dB; ``dem`` is (2, H, W) elevation (m), slope (degrees).
    """
    vv = np.clip(s1_db[0], *DB_RANGE)
    vh = np.clip(s1_db[1], *DB_RANGE)
    out = []
    for name in channels:
        if name == "vv":
            out.append(vv)
        elif name == "vh":
            out.append(vh)
        elif name == "vv_minus_vh":
            out.append(vv - vh)
        elif name in ("elevation", "slope"):
            if dem is None:
                raise ValueError(f"channel {name!r} needs DEM data")
            if name == "elevation":
                elev = dem[0]
                finite = np.isfinite(elev)
                med = np.median(elev[finite]) if finite.any() else 0.0
                out.append(elev - med)
            else:
                out.append(dem[1])
        else:
            raise ValueError(f"unknown channel {name!r}; choose from {sorted(CHANNELS)}")
    return np.stack(out).astype(np.float32)


@dataclass
class Normaliser:
    """Per-channel standardisation with statistics fitted on the training split only."""

    mean: list[float]
    std: list[float]

    @classmethod
    def fit(cls, arrays: list[np.ndarray]) -> Normaliser:
        n_ch = arrays[0].shape[0]
        sums = np.zeros(n_ch)
        sq = np.zeros(n_ch)
        counts = np.zeros(n_ch)
        for a in arrays:
            for c in range(n_ch):
                v = a[c][np.isfinite(a[c])].astype(np.float64)
                sums[c] += v.sum()
                sq[c] += (v**2).sum()
                counts[c] += v.size
        mean = sums / np.maximum(counts, 1)
        std = np.sqrt(np.maximum(sq / np.maximum(counts, 1) - mean**2, 1e-12))
        return cls(mean=mean.tolist(), std=std.tolist())

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Standardise (C, H, W); missing values become 0, the training mean."""
        mean = np.asarray(self.mean, dtype=np.float32)[:, None, None]
        std = np.asarray(self.std, dtype=np.float32)[:, None, None]
        z = (x - mean) / std
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d: dict) -> Normaliser:
        return cls(mean=list(d["mean"]), std=list(d["std"]))
