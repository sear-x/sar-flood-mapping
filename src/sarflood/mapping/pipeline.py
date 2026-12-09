"""End-to-end flood mapping for an area and two dates. Used by the ``flood-map`` CLI and the demo.

Steps: find the Sentinel-1 RTC passes closest to the pre- and post-flood dates (same orbit when
possible) -> warp VV/VH onto a 10 m UTM grid -> water probability from the U-Net in tiles ->
new water = water after, not water before, not JRC permanent water -> GeoTIFF, km², maps.

Caveat, stated in the outputs too: the model was trained on Sen1Floods11 sigma0 (GRD, Earth
Engine). Planetary Computer serves radiometrically terrain-corrected gamma0, which is a little
brighter (roughly 1 dB at mid incidence angles). Water stays far darker than land either way,
but the input is not identical to the training data.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
from rasterio.enums import Resampling

from sarflood.data.features import build_channels
from sarflood.mapping import stac
from sarflood.mapping.export import folium_map, preview_png, write_geotiff
from sarflood.mapping.flood import FLOOD, WATER_BEFORE, area_km2, flood_change, linear_to_db, trim_edges
from sarflood.mapping.grid import Grid, mosaic_to_grid, utm_grid
from sarflood.modeling import load_checkpoint, predict_proba

MAX_AREA_KM2 = 10_000  # keeps a CPU run to minutes and memory to a few GB
INPUT_CAVEAT = "Input is Sentinel-1 RTC gamma0 (Planetary Computer); the model was trained on GRD sigma0."


def _log(progress: Callable[[str], None] | None, msg: str) -> None:
    print(msg, flush=True)
    if progress:
        progress(msg)


def load_scene(acq: stac.Acquisition, grid: Grid) -> np.ndarray:
    """(2, H, W) VV, VH in dB on ``grid``; NaN where the pass has no data."""
    vv = mosaic_to_grid([it.assets["vv"].href for it in acq.items], grid, Resampling.bilinear)
    vh = mosaic_to_grid([it.assets["vh"].href for it in acq.items], grid, Resampling.bilinear)
    return np.stack([linear_to_db(vv), linear_to_db(vh)])


def load_permanent_water(bbox: list[float], grid: Grid, min_occurrence: int, cat=None) -> np.ndarray:
    """JRC Global Surface Water: pixels that were water in at least ``min_occurrence`` % of 1984-2021."""
    items = stac.search_jrc(bbox, cat)
    if not items:
        return np.zeros(grid.shape, dtype=bool)
    occ = mosaic_to_grid([it.assets["occurrence"].href for it in items], grid, Resampling.nearest)
    occ[occ > 100] = np.nan
    return np.nan_to_num(occ, nan=0) >= min_occurrence


def water_probability(model, norm, channels, s1_db: np.ndarray, device: str) -> np.ndarray:
    x = norm.apply(build_channels(s1_db, channels))
    return predict_proba(model, x, device=device, tile=512, overlap=64, batch_size=4)


def run_flood_map(
    bbox: list[float],
    pre: date,
    post: date,
    model_path: str | Path,
    out_dir: str | Path,
    window_days: int = 12,
    relative_orbit: int | None = None,
    jrc_min_occurrence: int = 50,
    min_pixels: int = 10,
    threshold: float = 0.5,
    edge_trim_px: int = 50,
    device: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = utm_grid(bbox)
    km2 = grid.width * grid.height * grid.pixel_area_m2 / 1e6
    if km2 > MAX_AREA_KM2:
        raise ValueError(f"area is {km2:.0f} km²; the limit is {MAX_AREA_KM2} km². Use a smaller bbox.")
    _log(progress, f"grid {grid.width} x {grid.height} px at 10 m ({km2:.0f} km²), {grid.crs}")

    model, norm, meta = load_checkpoint(model_path, device)
    channels = meta["channels"]
    if any(c not in ("vv", "vh", "vv_minus_vh") for c in channels):
        raise ValueError(f"the mapping tool needs a radar-only model; this one uses {channels}")

    cat = stac.catalog()
    post_acq = stac.choose_acquisition(stac.search_s1(bbox, post, window_days, cat), post, relative_orbit)
    pre_acq = stac.choose_acquisition(
        stac.search_s1(bbox, pre, window_days, cat), pre, relative_orbit or post_acq.relative_orbit
    )
    if pre_acq.day >= post_acq.day:
        raise ValueError(f"pre-flood pass {pre_acq.day} is not before post-flood pass {post_acq.day}")
    _log(
        progress,
        f"post pass {post_acq.day} orbit {post_acq.relative_orbit}; pre pass {pre_acq.day} "
        f"orbit {pre_acq.relative_orbit}",
    )

    scenes, probs = {}, {}
    for name, acq in (("pre", pre_acq), ("post", post_acq)):
        _log(progress, f"reading {name}-flood scene ({len(acq.items)} frame(s))")
        scenes[name] = load_scene(acq, grid)
        _log(progress, f"predicting water for {name}-flood scene")
        probs[name] = water_probability(model, norm, channels, scenes[name], device)
    valid = {k: trim_edges(np.isfinite(v).all(axis=0), edge_trim_px) for k, v in scenes.items()}

    _log(progress, "reading JRC permanent water")
    permanent = load_permanent_water(bbox, grid, jrc_min_occurrence, cat)
    codes = flood_change(
        probs["pre"] >= threshold,
        probs["post"] >= threshold,
        valid["pre"],
        valid["post"],
        permanent,
        min_pixels,
    )

    both_valid = valid["pre"] & valid["post"]
    summary = {
        "bbox": bbox,
        "requested": {"pre": pre.isoformat(), "post": post.isoformat()},
        "pre": pre_acq.describe(),
        "post": post_acq.describe(),
        "flood_km2": round(area_km2(codes, grid.pixel_area_m2, FLOOD), 3),
        "water_before_and_after_km2": round(area_km2(codes, grid.pixel_area_m2, WATER_BEFORE), 3),
        "area_km2": round(km2, 3),
        "valid_fraction": round(float(both_valid.mean()), 4),
        "grid": {"crs": grid.crs.to_string(), "width": grid.width, "height": grid.height, "resolution_m": 10},
        "settings": {
            "threshold": threshold,
            "jrc_min_occurrence_pct": jrc_min_occurrence,
            "min_flood_cluster_px": min_pixels,
            "edge_trim_px": edge_trim_px,
            "window_days": window_days,
        },
        "model": {"path": str(model_path), "run_id": meta.get("run_id"), "channels": channels},
        "caveat": INPUT_CAVEAT,
    }
    _log(
        progress,
        f"new flood water {summary['flood_km2']:.1f} km² ({summary['valid_fraction']:.0%} of area valid)",
    )

    write_geotiff(codes, grid, out_dir / "flood_map.tif")
    preview_png(
        scenes["post"][0],
        codes,
        out_dir / "preview.png",
        title=f"New flood water {summary['flood_km2']:.1f} km² · pre {pre_acq.day} · post {post_acq.day}",
    )
    folium_map(codes, grid, out_dir / "map.html", summary)
    summary["seconds"] = round(time.time() - started, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
