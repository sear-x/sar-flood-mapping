"""Local demo: pick an area and two dates, see where new flood water appeared and how much.

    python app/app.py

The trained weights are downloaded automatically on first run (about 49 MB, checksum-verified);
pass ``--model`` to use another weights file.

Radar scenes are fetched live from Microsoft Planetary Computer (no account needed), so the
demo needs internet access. A 10 x 10 km area takes about half a minute on a laptop CPU.
"""

from __future__ import annotations

import argparse
import html
import tempfile
from datetime import date
from pathlib import Path

import gradio as gr

from sarflood.mapping.pipeline import run_flood_map
from sarflood.weights import resolve_model

DEMO_MAX_KM2 = 2_500  # keeps a CPU request to a few minutes
EXAMPLES = [
    # name, W, S, E, N, pre, post
    ["Sindh, Pakistan: Indus floods 2022 (v1 area)", 67.95, 26.45, 68.30, 26.75, "2022-07-17", "2022-09-03"],
    ["Sindh, Pakistan: Manchar Lake 2022", 67.55, 26.25, 67.85, 26.50, "2022-07-17", "2022-09-03"],
]


def _bbox_area_km2(w: float, s: float, e: float, n: float) -> float:
    import math

    return abs(e - w) * 111.32 * math.cos(math.radians((s + n) / 2)) * abs(n - s) * 110.57


def build(model_path: str) -> gr.Blocks:
    def analyse(w, s, e, n, pre, post, progress=gr.Progress()):  # noqa: B008 (gradio idiom)
        try:
            w, s, e, n = (float(v) for v in (w, s, e, n))
            pre_d, post_d = date.fromisoformat(str(pre).strip()), date.fromisoformat(str(post).strip())
        except ValueError as exc:
            raise gr.Error(f"Check the inputs: {exc}") from exc
        if _bbox_area_km2(w, s, e, n) > DEMO_MAX_KM2:
            raise gr.Error(f"Area too large for the demo (limit {DEMO_MAX_KM2} km²); use the flood-map CLI.")
        out = Path(tempfile.mkdtemp(prefix="floodmap_"))
        try:
            summary = run_flood_map(
                [w, s, e, n], pre_d, post_d, model_path, out, progress=lambda msg: progress(None, desc=msg)
            )
        except (LookupError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc
        text = (
            f"### New flood water: **{summary['flood_km2']:.1f} km²**\n"
            f"of {summary['area_km2']:.0f} km² mapped "
            f"({summary['valid_fraction']:.0%} had radar both times). "
            f"Water before and after (rivers, lakes): {summary['water_before_and_after_km2']:.1f} km².\n\n"
            f"Pre-flood pass **{summary['pre']['date']}**, post-flood pass **{summary['post']['date']}** "
            f"(Sentinel-1 relative orbit {summary['post']['relative_orbit']}).\n\n"
            f"_{summary['caveat']}_"
        )
        map_html = (out / "map.html").read_text(encoding="utf-8")
        iframe = (
            f'<iframe srcdoc="{html.escape(map_html)}" style="width:100%;height:520px;border:0"></iframe>'
        )
        return str(out / "preview.png"), text, iframe, str(out / "flood_map.tif")

    with gr.Blocks(title="SAR flood mapping") as demo:
        gr.Markdown(
            "## Flood mapping from Sentinel-1 radar\n"
            "Radar sees through cloud, so it can map a flood while it is happening. Enter an area "
            "(degrees) and a date before and after the flood. The tool compares the closest "
            "Sentinel-1 passes, marks water that was not there before (red), and ignores rivers "
            "and lakes that are always wet (blue)."
        )
        with gr.Row():
            w = gr.Number(label="West (lon)", value=67.95)
            s = gr.Number(label="South (lat)", value=26.45)
            e = gr.Number(label="East (lon)", value=68.30)
            n = gr.Number(label="North (lat)", value=26.75)
        with gr.Row():
            pre = gr.Textbox(label="Before the flood (YYYY-MM-DD)", value="2022-07-17")
            post = gr.Textbox(label="After the flood (YYYY-MM-DD)", value="2022-09-03")
        name = gr.Textbox(visible=False)
        button = gr.Button("Map the flood", variant="primary")
        summary = gr.Markdown()
        with gr.Row():
            preview = gr.Image(label="Flood over post-flood radar", type="filepath")
            tif = gr.File(label="GeoTIFF (0 dry, 1 new flood, 2 water before and after, 255 no data)")
        web_map = gr.HTML(label="Interactive map")
        gr.Examples(EXAMPLES, inputs=[name, w, s, e, n, pre, post], label="Examples")
        button.click(analyse, [w, s, e, n, pre, post], [preview, summary, web_map, tif])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=None, help="weights file (default: found or downloaded automatically)")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    try:
        model = resolve_model(args.model)
    except (FileNotFoundError, ValueError, OSError) as exc:
        p.error(str(exc))
    build(str(model)).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
