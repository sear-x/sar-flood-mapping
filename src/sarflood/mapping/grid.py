"""A common 10 m UTM grid for an area, and reading remote rasters onto it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds


@dataclass
class Grid:
    crs: CRS
    transform: rasterio.Affine
    width: int
    height: int

    @property
    def pixel_area_m2(self) -> float:
        return abs(self.transform.a * self.transform.e)

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def bounds_lonlat(self) -> tuple[float, float, float, float]:
        left, top = self.transform @ (0, 0)
        right, bottom = self.transform @ (self.width, self.height)
        return transform_bounds(self.crs, "EPSG:4326", left, bottom, right, top)


def utm_epsg(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def utm_grid(bbox: list[float], resolution: float = 10.0) -> Grid:
    """Grid in the UTM zone of the bbox centre covering ``bbox`` (west, south, east, north in degrees)."""
    w, s, e, n = bbox
    if not (w < e and s < n):
        raise ValueError(f"bbox must be west < east and south < north, got {bbox}")
    crs = CRS.from_epsg(utm_epsg((w + e) / 2, (s + n) / 2))
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, w, s, e, n, densify_pts=21)
    left, top = np.floor(left / resolution) * resolution, np.ceil(top / resolution) * resolution
    width = int(np.ceil((right - left) / resolution))
    height = int(np.ceil((top - bottom) / resolution))
    return Grid(crs, from_origin(left, top, resolution, resolution), width, height)


def read_to_grid(href: str, grid: Grid, resampling: Resampling = Resampling.bilinear) -> np.ndarray:
    """Read band 1 of a (cloud-optimised) raster, warped onto ``grid``. Missing pixels are NaN."""
    with rasterio.open(href) as src:
        nodata = src.nodata
        with WarpedVRT(
            src,
            crs=grid.crs,
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            resampling=resampling,
            src_nodata=nodata,
            nodata=np.nan if nodata is None else nodata,
            dtype="float32",
        ) as vrt:
            arr = vrt.read(1).astype(np.float32)
            if nodata is not None and not np.isnan(nodata):
                arr[arr == nodata] = np.nan
    return arr


def mosaic_to_grid(hrefs: list[str], grid: Grid, resampling: Resampling = Resampling.bilinear) -> np.ndarray:
    """First valid value wins, in the order given."""
    out = np.full(grid.shape, np.nan, dtype=np.float32)
    for href in hrefs:
        part = read_to_grid(href, grid, resampling)
        out = np.where(np.isnan(out), part, out)
    return out
