"""Find Sentinel-1 RTC scenes and JRC surface water on Microsoft Planetary Computer.

Planetary Computer's STAC API is public; asset URLs are signed with short-lived tokens by the
``planetary-computer`` package, so no account or key is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S1_COLLECTION = "sentinel-1-rtc"
JRC_COLLECTION = "jrc-gsw"


@dataclass
class Acquisition:
    """All frames from one satellite pass (same platform, relative orbit and day)."""

    platform: str
    relative_orbit: int | None
    orbit_state: str | None
    day: date
    items: list = field(default_factory=list)
    # Fraction of the requested bbox inside the pass footprint (1.0 when unknown).
    coverage: float = 1.0

    @property
    def ids(self) -> list[str]:
        return [it.id for it in self.items]

    def describe(self) -> dict:
        return {
            "date": self.day.isoformat(),
            "platform": self.platform,
            "relative_orbit": self.relative_orbit,
            "orbit_state": self.orbit_state,
            "items": self.ids,
            "bbox_coverage": round(self.coverage, 3),
        }


def catalog():
    import planetary_computer
    import pystac_client

    return pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)


def group_acquisitions(items) -> list[Acquisition]:
    groups: dict[tuple, Acquisition] = {}
    for it in items:
        props = it.properties
        key = (props.get("platform", "?"), props.get("sat:relative_orbit"), it.datetime.date())
        if key not in groups:
            groups[key] = Acquisition(key[0], key[1], props.get("sat:orbit_state"), key[2])
        groups[key].items.append(it)
    return list(groups.values())


def choose_acquisition(
    acqs: list[Acquisition], target: date, relative_orbit: int | None = None, coverage_tolerance: float = 0.05
) -> Acquisition:
    """Pick the pass to use for one date.

    With ``relative_orbit`` (and at least one pass on it): the closest such pass in time.
    Comparing passes from the same orbit keeps the viewing geometry identical before and after,
    so a change in backscatter means a change on the ground, not a change in look angle.
    Otherwise: among passes that cover the area almost as well as the best one, the closest
    in time.
    """
    if not acqs:
        raise LookupError("no Sentinel-1 scenes found for this area and date window")
    pool = [a for a in acqs if a.relative_orbit == relative_orbit] if relative_orbit is not None else []
    if not pool:
        best = max(a.coverage for a in acqs)
        pool = [a for a in acqs if a.coverage >= best - coverage_tolerance]
    return min(pool, key=lambda a: (abs((a.day - target).days), a.day))


def footprint_coverage(items, bbox: list[float]) -> float:
    """Fraction of ``bbox`` covered by the union of the items' footprints."""
    import shapely
    from shapely.geometry import box, shape

    area = box(*bbox)
    union = shapely.union_all([shape(it.geometry) for it in items])
    return float(union.intersection(area).area / area.area)


def search_s1(bbox: list[float], target: date, window_days: int, cat=None) -> list[Acquisition]:
    cat = cat or catalog()
    start = datetime.combine(target - timedelta(days=window_days), datetime.min.time())
    end = datetime.combine(target + timedelta(days=window_days), datetime.max.time())
    search = cat.search(
        collections=[S1_COLLECTION], bbox=bbox, datetime=f"{start.isoformat()}Z/{end.isoformat()}Z"
    )
    acqs = group_acquisitions(search.item_collection())
    for a in acqs:
        a.coverage = footprint_coverage(a.items, bbox)
    return acqs


def search_jrc(bbox: list[float], cat=None) -> list:
    cat = cat or catalog()
    return list(cat.search(collections=[JRC_COLLECTION], bbox=bbox).item_collection())
