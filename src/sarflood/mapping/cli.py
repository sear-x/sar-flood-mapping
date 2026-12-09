"""``flood-map``: map new flood water for an area between two dates.

Example (2022 Indus floods, Sindh)::

    flood-map --bbox 67.55 26.25 68.30 26.80 --pre 2022-07-17 --post 2022-09-03 \
        --out outputs/sindh_2022

Without ``--model`` the trained weights are found or downloaded automatically
(see ``sarflood.weights``).
"""

from __future__ import annotations

import argparse
from datetime import date


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Map new flood water from Sentinel-1 radar (Planetary Computer).")
    p.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("W", "S", "E", "N"),
        help="area in degrees: west south east north",
    )
    p.add_argument("--pre", type=date.fromisoformat, required=True, help="pre-flood date YYYY-MM-DD")
    p.add_argument("--post", type=date.fromisoformat, required=True, help="post-flood date YYYY-MM-DD")
    p.add_argument("--model", default=None, help="weights file (default: found or downloaded automatically)")
    p.add_argument("--out", default="outputs/flood_map")
    p.add_argument(
        "--window-days", type=int, default=12, help="search this many days either side of each date"
    )
    p.add_argument("--orbit", type=int, default=None, help="force a Sentinel-1 relative orbit")
    p.add_argument(
        "--jrc-occurrence",
        type=int,
        default=50,
        help="JRC water occurrence (%%) at or above which a pixel counts as permanent water",
    )
    p.add_argument("--min-pixels", type=int, default=10, help="drop flood clusters smaller than this")
    p.add_argument("--threshold", type=float, default=0.5, help="water probability threshold")
    p.add_argument("--edge-trim", type=int, default=50, help="ignore this many pixels next to missing data")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    from sarflood.mapping.pipeline import run_flood_map
    from sarflood.weights import resolve_model

    s = run_flood_map(
        args.bbox,
        args.pre,
        args.post,
        resolve_model(args.model),
        args.out,
        window_days=args.window_days,
        relative_orbit=args.orbit,
        jrc_min_occurrence=args.jrc_occurrence,
        min_pixels=args.min_pixels,
        threshold=args.threshold,
        edge_trim_px=args.edge_trim,
        device=args.device,
    )
    print(f"New flood water: {s['flood_km2']:.2f} km² -> {args.out}/flood_map.tif, map.html, preview.png")


if __name__ == "__main__":
    main()
