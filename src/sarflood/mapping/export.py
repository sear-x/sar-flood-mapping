"""Write the flood map as a GeoTIFF, a preview PNG and an interactive Folium (Leaflet) page."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.warp import Resampling, calculate_default_transform, reproject  # noqa: E402

from sarflood.mapping.flood import CODE_NAMES, DRY, FLOOD, NODATA, WATER_BEFORE  # noqa: E402
from sarflood.mapping.grid import Grid  # noqa: E402

RGBA = {
    DRY: (0, 0, 0, 0),
    FLOOD: (214, 39, 40, 190),
    WATER_BEFORE: (31, 119, 180, 170),
    NODATA: (120, 120, 120, 90),
}


def write_geotiff(codes: np.ndarray, grid: Grid, path: Path) -> None:
    """Band 1: flood codes (0 dry, 1 flood, 2 water before and after, 255 no data)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": 1,
        "dtype": "uint8",
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": NODATA,
        "compress": "deflate",
        "tiled": True,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(codes, 1)
        dst.set_band_description(1, "flood_class")
        dst.update_tags(1, **{f"class_{k}": v for k, v in CODE_NAMES.items()})


def colourise(codes: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*codes.shape, 4), dtype=np.uint8)
    for code, colour in RGBA.items():
        rgba[codes == code] = colour
    return rgba


def to_lonlat(codes: np.ndarray, grid: Grid) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Reproject the class raster to EPSG:4326 for web maps; returns (array, (W, S, E, N))."""
    left, top = grid.transform @ (0, 0)
    right, bottom = grid.transform @ (grid.width, grid.height)
    dst_transform, w, h = calculate_default_transform(
        grid.crs, "EPSG:4326", grid.width, grid.height, left, bottom, right, top
    )
    out = np.full((h, w), NODATA, dtype=np.uint8)
    reproject(
        codes,
        out,
        src_transform=grid.transform,
        src_crs=grid.crs,
        dst_transform=dst_transform,
        dst_crs="EPSG:4326",
        resampling=Resampling.nearest,
        src_nodata=None,
        dst_nodata=NODATA,
    )
    west, north = dst_transform @ (0, 0)
    east, south = dst_transform @ (w, h)
    return out, (west, south, east, north)


def preview_png(
    post_vv_db: np.ndarray, codes: np.ndarray, path: Path, title: str = "", max_px: int = 900
) -> None:
    """Post-flood VV radar in grey with flood (red) and existing water (blue) on top."""
    step = max(1, int(np.ceil(max(codes.shape) / max_px)))
    vv, c = post_vv_db[::step, ::step], codes[::step, ::step]
    h, w = c.shape
    fig, ax = plt.subplots(figsize=(7, 7 * h / w + 0.6))
    ax.imshow(np.clip(np.nan_to_num(vv, nan=-30), -25, 0), cmap="gray")
    ax.imshow(colourise(c), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=np.array(RGBA[k]) / 255) for k in (FLOOD, WATER_BEFORE, NODATA)
    ]
    ax.legend(
        handles,
        [CODE_NAMES[k] for k in (FLOOD, WATER_BEFORE, NODATA)],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=3,
        fontsize=7,
        frameon=False,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _png_data_url(rgba: np.ndarray) -> str:
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def folium_map(codes: np.ndarray, grid: Grid, path: Path, summary: dict, max_px: int = 2000) -> str:
    """Interactive map with the flood layer over OpenStreetMap and satellite basemaps. Returns the HTML."""
    import folium

    lonlat, (w, s, e, n) = to_lonlat(codes, grid)
    step = max(1, int(np.ceil(max(lonlat.shape) / max_px)))
    rgba = colourise(lonlat[::step, ::step])
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite",
    ).add_to(m)
    folium.raster_layers.ImageOverlay(
        _png_data_url(rgba), bounds=[[s, w], [n, e]], name="Flood map", interactive=False
    ).add_to(m)
    folium.Rectangle([[s, w], [n, e]], color="#333", weight=1, fill=False).add_to(m)
    folium.LayerControl().add_to(m)
    m.fit_bounds([[s, w], [n, e]])
    legend = (
        f"<div style='position:fixed;bottom:24px;left:24px;z-index:9999;background:white;padding:8px 10px;"
        f"border:1px solid #999;font:12px sans-serif'>"
        f"<b>New flood water: {summary['flood_km2']:.1f} km²</b><br>"
        f"<span style='color:#d62728'>■</span> flood water (new)<br>"
        f"<span style='color:#1f77b4'>■</span> water before and after<br>"
        f"pre {summary['pre']['date']} · post {summary['post']['date']}</div>"
    )
    m.get_root().html.add_child(folium.Element(legend))
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    return path.read_text(encoding="utf-8")
