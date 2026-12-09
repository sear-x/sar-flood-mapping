"""Mapping-tool pieces that run offline: scene choice, grid, change detection, exports."""

from datetime import date, datetime
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio

from sarflood.mapping.export import folium_map, preview_png, to_lonlat, write_geotiff
from sarflood.mapping.flood import (
    DRY,
    FLOOD,
    NODATA,
    WATER_BEFORE,
    area_km2,
    flood_change,
    linear_to_db,
    trim_edges,
)
from sarflood.mapping.grid import utm_epsg, utm_grid
from sarflood.mapping.stac import choose_acquisition, group_acquisitions


def fake_item(id_, day, orbit, platform="sentinel-1a"):
    return SimpleNamespace(
        id=id_,
        datetime=datetime.fromisoformat(day + "T13:28:00"),
        properties={"platform": platform, "sat:relative_orbit": orbit, "sat:orbit_state": "ascending"},
    )


def test_group_and_choose_prefers_same_orbit():
    items = [
        fake_item("a1", "2022-09-03", 144),
        fake_item("a2", "2022-09-03", 144),
        fake_item("b", "2022-09-02", 78),
        fake_item("c", "2022-08-22", 144),
    ]
    acqs = group_acquisitions(items)
    assert sorted(len(a.items) for a in acqs) == [1, 1, 2]
    assert choose_acquisition(acqs, date(2022, 9, 2)).day == date(2022, 9, 2)
    chosen = choose_acquisition(acqs, date(2022, 9, 2), relative_orbit=144)
    assert chosen.relative_orbit == 144 and chosen.ids == ["a1", "a2"]
    # Unknown orbit falls back to the closest pass of any orbit.
    assert choose_acquisition(acqs, date(2022, 8, 21), relative_orbit=999).day == date(2022, 8, 22)
    with pytest.raises(LookupError):
        choose_acquisition([], date(2022, 1, 1))


def test_choose_prefers_full_coverage_when_no_orbit_given():
    acqs = group_acquisitions([fake_item("half", "2022-09-03", 144), fake_item("full", "2022-08-30", 78)])
    for a in acqs:
        a.coverage = 0.47 if a.relative_orbit == 144 else 0.999
    assert choose_acquisition(acqs, date(2022, 9, 3)).ids == ["full"]
    # An explicit orbit still wins over coverage.
    assert choose_acquisition(acqs, date(2022, 9, 3), relative_orbit=144).ids == ["half"]


def test_trim_edges_only_near_missing_data():
    valid = np.ones((20, 20), bool)
    assert trim_edges(valid, 3).all()  # bbox border is never trimmed
    valid[:, :12] = False
    trimmed = trim_edges(valid, 3)
    inner = trimmed[5:-5]  # rows away from the array corners
    assert not inner[:, :15].any() and inner[:, 16:].all()
    seam = np.ones((40, 40), bool)
    seam[20, :] = False  # 1-pixel seam between two frames
    kept = trim_edges(seam, 3)
    assert not kept[20].any() and kept[19].all() and kept[21].all()


def test_utm_grid_for_sindh():
    assert utm_epsg(68.1, 26.6) == 32642
    assert utm_epsg(-64.0, -15.0) == 32720
    g = utm_grid([68.0, 26.5, 68.1, 26.6])
    assert g.pixel_area_m2 == 100.0
    assert 990 < g.width < 1010 and 1100 < g.height < 1120  # ~10 km x 11 km
    w, s, e, n = g.bounds_lonlat()
    assert w <= 68.0 + 1e-3 and n >= 26.6 - 1e-3
    with pytest.raises(ValueError):
        utm_grid([68.1, 26.5, 68.0, 26.6])


def test_linear_to_db():
    out = linear_to_db(np.array([1.0, 0.01, 0.0, np.nan]))
    assert out[0] == pytest.approx(0.0) and out[1] == pytest.approx(-20.0)
    assert np.isnan(out[2]) and np.isnan(out[3])


def test_flood_change_codes_and_area():
    pre = np.zeros((6, 6), bool)
    pre[0, :] = True  # river before
    post = pre.copy()
    post[2:5, 2:5] = True  # new 9-pixel flood
    post[5, 0] = True  # lone speckle pixel
    perm = np.zeros_like(pre)
    perm[2, 2] = True  # JRC says permanent water
    valid = np.ones_like(pre)
    post_valid = valid.copy()
    post_valid[0, 5] = False
    codes = flood_change(pre, post, valid, post_valid, perm, min_pixels=3)
    assert codes[3, 3] == FLOOD and codes[2, 2] == WATER_BEFORE
    assert codes[0, 0] == WATER_BEFORE and codes[0, 5] == NODATA
    assert codes[5, 0] == DRY  # removed as speckle
    assert np.count_nonzero(codes == FLOOD) == 8
    assert area_km2(codes, 100.0) == pytest.approx(8 * 100 / 1e6)


def test_exports(tmp_path):
    g = utm_grid([68.0, 26.5, 68.02, 26.52])
    codes = np.zeros(g.shape, np.uint8)
    codes[50:100, 50:100] = FLOOD
    codes[:5] = NODATA
    write_geotiff(codes, g, tmp_path / "f.tif")
    with rasterio.open(tmp_path / "f.tif") as src:
        assert src.crs.to_epsg() == 32642 and src.nodata == NODATA
        assert np.array_equal(src.read(1), codes)
    lonlat, (w, s, e, n) = to_lonlat(codes, g)
    assert np.count_nonzero(lonlat == FLOOD) > 2000 and w < 68.0 + 1e-3 < e
    summary = {"flood_km2": 0.3, "pre": {"date": "2022-07-17"}, "post": {"date": "2022-09-03"}}
    html = folium_map(codes, g, tmp_path / "map.html", summary)
    assert "leaflet" in html.lower() and "0.3 km²" in html
    preview_png(np.full(g.shape, -10.0), codes, tmp_path / "p.png", "t")
    assert (tmp_path / "p.png").stat().st_size < 1_000_000
