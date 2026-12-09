"""From two radar scenes to a flood map: water masks, change, permanent-water removal, area."""

from __future__ import annotations

import numpy as np
from skimage.morphology import remove_small_objects

# Values in the output GeoTIFF.
DRY, FLOOD, WATER_BEFORE, NODATA = 0, 1, 2, 255
CODE_NAMES = {
    DRY: "dry",
    FLOOD: "flood water (new)",
    WATER_BEFORE: "water before and after (river, lake; not counted)",
    NODATA: "no data",
}


def linear_to_db(x: np.ndarray, floor: float = 1e-5) -> np.ndarray:
    """Linear backscatter to dB; non-positive or missing values become NaN."""
    out = np.full(x.shape, np.nan, dtype=np.float32)
    ok = np.isfinite(x) & (x > 0)
    out[ok] = 10 * np.log10(np.maximum(x[ok], floor))
    return out


def flood_change(
    pre_water: np.ndarray,
    post_water: np.ndarray,
    pre_valid: np.ndarray,
    post_valid: np.ndarray,
    permanent: np.ndarray | None = None,
    min_pixels: int = 0,
) -> np.ndarray:
    """Classify each pixel as new flood water, water already there, dry, or no data.

    Flood = water after, not water before, and not permanent water (JRC). Clusters of new
    water smaller than ``min_pixels`` are dropped as radar speckle.
    """
    valid = pre_valid & post_valid
    before = pre_water | (permanent if permanent is not None else False)
    flood = post_water & ~before & valid
    if min_pixels > 1:
        flood = _drop_small(flood, min_pixels)
    codes = np.full(valid.shape, DRY, dtype=np.uint8)
    codes[valid & before & post_water] = WATER_BEFORE
    codes[flood] = FLOOD
    codes[~valid] = NODATA
    return codes


def _drop_small(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """Remove 8-connected clusters with fewer than ``min_pixels`` pixels."""
    try:  # scikit-image >= 0.26 renamed the argument (and made it inclusive)
        return remove_small_objects(mask, max_size=min_pixels - 1, connectivity=2)
    except TypeError:
        return remove_small_objects(mask, min_size=min_pixels, connectivity=2)


def trim_edges(valid: np.ndarray, pixels: int) -> np.ndarray:
    """Mark pixels within ``pixels`` of missing data as invalid.

    Sentinel-1 swath edges carry low-signal border noise that looks like dark water; trimming
    them avoids a false flood strip along the edge of a pass. The bbox border is not trimmed,
    and neither are hairline gaps (a few pixels wide) such as the seam between two frames of
    the same pass: those pixels stay invalid but their neighbours are kept.
    """
    if pixels <= 0 or valid.all() or not valid.any():
        return valid
    from scipy.ndimage import binary_closing, distance_transform_edt

    closed = binary_closing(valid, iterations=3, border_value=1)
    return valid & (distance_transform_edt(closed) > pixels)


def area_km2(codes: np.ndarray, pixel_area_m2: float, code: int = FLOOD) -> float:
    return float(np.count_nonzero(codes == code) * pixel_area_m2 / 1e6)
