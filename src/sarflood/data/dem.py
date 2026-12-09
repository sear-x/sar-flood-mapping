"""Copernicus DEM (GLO-30) elevation and slope for each Sen1Floods11 chip.

Pulled from Microsoft Planetary Computer (``cop-dem-glo-30``; anonymous, URLs signed by the
``planetary-computer`` package) and resampled onto each chip's own grid, so it lines up pixel
for pixel with the radar. Written to ``DEMHand/<chip>_DEM.tif`` with bands elevation, slope.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from sarflood.data.sen1floods11 import dem_path, s1_path

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
DEM_COLLECTION = "cop-dem-glo-30"
_M_PER_DEG_LAT = 110_574.0
_M_PER_DEG_LON_EQ = 111_320.0


def slope_degrees(elev: np.ndarray, dx_m: float, dy_m: float) -> np.ndarray:
    """Slope in degrees from an elevation grid with pixel sizes in metres."""
    gy, gx = np.gradient(elev.astype(np.float64), dy_m, dx_m)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def pixel_size_m(transform, centre_lat: float) -> tuple[float, float]:
    """Approximate metre size of a pixel in a geographic (degree) grid."""
    dx = abs(transform.a) * _M_PER_DEG_LON_EQ * np.cos(np.radians(centre_lat))
    dy = abs(transform.e) * _M_PER_DEG_LAT
    return float(dx), float(dy)


def _catalog():
    import planetary_computer
    import pystac_client

    return pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


def dem_for_chip(data_dir: Path, chip: str, catalog=None) -> Path:
    out = dem_path(data_dir, chip)
    if out.exists():
        return out
    catalog = catalog or _catalog()
    with rasterio.open(s1_path(data_dir, chip)) as src:
        profile, bounds = src.profile, src.bounds
    elev = np.full((profile["height"], profile["width"]), np.nan, dtype=np.float32)
    items = catalog.search(collections=[DEM_COLLECTION], bbox=list(bounds)).item_collection()
    if len(items) == 0:
        raise RuntimeError(f"no Copernicus DEM tile covers {chip}")
    for item in items:
        part = np.full_like(elev, np.nan)
        with rasterio.open(item.assets["data"].href) as dem:
            reproject(
                rasterio.band(dem, 1),
                part,
                dst_transform=profile["transform"],
                dst_crs=profile["crs"],
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        elev = np.where(np.isnan(elev), part, elev)
    centre_lat = (bounds.bottom + bounds.top) / 2
    filled = np.nan_to_num(elev, nan=float(np.nanmedian(elev)))
    slope = slope_degrees(filled, *pixel_size_m(profile["transform"], centre_lat))
    slope[np.isnan(elev)] = np.nan
    out.parent.mkdir(parents=True, exist_ok=True)
    profile.update(count=2, dtype="float32", nodata=np.nan, compress="deflate", predictor=3)
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(np.stack([elev, slope]))
        dst.descriptions = ("elevation_m", "slope_deg")
    return out


def prepare_dem(data_dir: Path, chips: list[str], workers: int = 8) -> list[str]:
    """Write DEM rasters for every chip; returns chips that failed."""
    catalog = _catalog()
    failed = []

    def one(chip: str) -> None:
        try:
            dem_for_chip(data_dir, chip, catalog)
        except Exception as exc:  # keep going; the caller reports failures
            print(f"DEM failed for {chip}: {exc!r}", flush=True)
            failed.append(chip)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, chips))
    return failed
