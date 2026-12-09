"""HTML fragments for the demo: header, result figures, map frame and empty states."""

from __future__ import annotations

import html

from theme import FLOOD, WATER

HEADER = """
<div class="page-head">
  <div>
    <h1>Flood mapping from Sentinel-1 radar</h1>
    <p>Radar sees through cloud, so it maps a flood while it is happening. Choose an area and a date
    before and after the flood: the tool compares the closest radar passes and marks water that was
    not there before.</p>
  </div>
  <div class="source">Sentinel-1 RTC · Planetary Computer</div>
</div>
"""

EMPTY_STATS = ""

EMPTY_MAP = """
<div class="map-frame map-empty">
  <div class="empty-title">No map yet</div>
  <div class="empty-hint">Choose an area and two dates, then map the flood</div>
</div>
"""


def _stat(label: str, value: str, unit: str = "", swatch: str | None = None, key: bool = False) -> str:
    dot = f'<span class="swatch" style="background:{swatch}"></span>' if swatch else ""
    unit_html = f'<span class="unit">{unit}</span>' if unit else ""
    cls = "stat stat--key" if key else "stat"
    return (
        f'<div class="{cls}"><div class="stat-label">{dot}{label}</div>'
        f'<div class="stat-value">{value}{unit_html}</div></div>'
    )


def stats_html(summary: dict) -> str:
    """The figures for one run, plus which radar passes they came from."""
    pre, post = summary["pre"], summary["post"]
    orbit = post.get("relative_orbit")
    state = post.get("orbit_state") or ""
    cards = "".join(
        [
            _stat("New flood water", f"{summary['flood_km2']:,.1f}", "km²", swatch=FLOOD, key=True),
            _stat(
                "Water before and after", f"{summary['water_before_and_after_km2']:,.1f}", "km²", swatch=WATER
            ),
            _stat("Area mapped", f"{summary['area_km2']:,.0f}", "km²"),
            _stat("Radar coverage", f"{summary['valid_fraction']:.0%}"),
        ]
    )
    sep = '<span class="sep">·</span>'
    meta = sep.join(
        [
            f"before {html.escape(pre['date'])}",
            f"after {html.escape(post['date'])}",
            f"Sentinel-1 orbit {orbit} {html.escape(state)}".strip(),
        ]
    )
    return (
        f'<div class="stats">{cards}</div>'
        f'<div class="meta">{meta}</div>'
        f'<div class="caveat">{html.escape(summary["caveat"])} '
        "Areas are model estimates, not validated.</div>"
    )


def map_html(folium_page: str) -> str:
    frame = f'<iframe srcdoc="{html.escape(folium_page)}" title="Flood map"></iframe>'
    return f'<div class="map-frame">{frame}</div>'
