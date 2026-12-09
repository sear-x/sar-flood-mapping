"""Local demo: pick an area and two dates, see where new flood water appeared and how much.

    python app/app.py

The trained weights are downloaded automatically on first run (about 49 MB, checksum-verified);
pass ``--model`` to use another weights file.

Radar scenes are fetched live from Microsoft Planetary Computer (no account needed), so the
demo needs internet access. A 10 x 10 km area takes about half a minute on a laptop CPU.
"""

from __future__ import annotations

import argparse
import tempfile
from datetime import date
from pathlib import Path

import gradio as gr
import views
from theme import CSS, FORCE_DARK_JS, build_theme

from sarflood.mapping.pipeline import run_flood_map
from sarflood.weights import resolve_model

DEMO_MAX_KM2 = 2_500  # keeps a CPU request to a few minutes
EXAMPLES = [
    # name, W, S, E, N, pre, post
    ["Indus floods, Sindh 2022", 67.95, 26.45, 68.30, 26.75, "2022-07-17", "2022-09-03"],
    ["Manchar Lake, Sindh 2022", 67.55, 26.25, 67.85, 26.50, "2022-07-17", "2022-09-03"],
]


def _bbox_area_km2(w: float, s: float, e: float, n: float) -> float:
    import math

    return abs(e - w) * 111.32 * math.cos(math.radians((s + n) / 2)) * abs(n - s) * 110.57


def build(model_path: str) -> gr.Blocks:
    def analyse(w, s, e, n, pre, post, progress=gr.Progress()):  # noqa: B008 (gradio idiom)
        try:
            w, s, e, n = (float(v) for v in (w, s, e, n))
            pre_d, post_d = date.fromisoformat(str(pre).strip()), date.fromisoformat(str(post).strip())
        except (TypeError, ValueError) as exc:
            raise gr.Error(f"Check the inputs: {exc}") from exc
        if _bbox_area_km2(w, s, e, n) > DEMO_MAX_KM2:
            raise gr.Error(f"Area too large for the demo (limit {DEMO_MAX_KM2:,} km²). Use the flood-map CLI")
        out = Path(tempfile.mkdtemp(prefix="floodmap_"))
        try:
            summary = run_flood_map(
                [w, s, e, n], pre_d, post_d, model_path, out, progress=lambda msg: progress(None, desc=msg)
            )
        except (LookupError, ValueError) as exc:
            raise gr.Error(str(exc)) from exc
        folium_page = (out / "map.html").read_text(encoding="utf-8")
        return (
            views.stats_html(summary),
            views.map_html(folium_page),
            gr.update(value=str(out / "preview.png"), visible=True),
            gr.update(value=str(out / "flood_map.tif"), visible=True),
        )

    with gr.Blocks(title="SAR flood mapping") as demo:
        gr.HTML(views.HEADER, elem_classes="bare")
        with gr.Row(equal_height=False):
            with gr.Column(scale=0, min_width=340):
                gr.HTML('<div class="section-label">Area<span>degrees</span></div>', elem_classes="bare")
                with gr.Group():
                    with gr.Row():
                        w = gr.Number(label="West", value=67.95, min_width=120, elem_classes="field")
                        e = gr.Number(label="East", value=68.30, min_width=120, elem_classes="field")
                    with gr.Row():
                        s = gr.Number(label="South", value=26.45, min_width=120, elem_classes="field")
                        n = gr.Number(label="North", value=26.75, min_width=120, elem_classes="field")
                gr.HTML('<div class="section-label">Dates<span>YYYY-MM-DD</span></div>', elem_classes="bare")
                with gr.Group():
                    with gr.Row():
                        pre = gr.Textbox(
                            label="Before the flood",
                            value="2022-07-17",
                            max_lines=1,
                            min_width=120,
                            elem_classes="field",
                        )
                        post = gr.Textbox(
                            label="After the flood",
                            value="2022-09-03",
                            max_lines=1,
                            min_width=120,
                            elem_classes="field",
                        )
                button = gr.Button("Map the flood", variant="primary", size="lg")
                note = f"Up to {DEMO_MAX_KM2:,} km², a minute or two on a laptop"
                gr.HTML(f'<div class="run-note">{note}</div>', elem_classes="bare")
                gr.HTML('<div class="section-label">Examples</div>', elem_classes="bare")
                presets = [
                    gr.Button(ex[0], variant="secondary", size="sm", elem_classes="preset") for ex in EXAMPLES
                ]
            with gr.Column(scale=1):
                stats = gr.HTML(views.EMPTY_STATS)
                web_map = gr.HTML(views.EMPTY_MAP)
                with gr.Row(equal_height=False):
                    preview = gr.Image(
                        label="Flood over the post-flood radar", type="filepath", visible=False, scale=2
                    )
                    tif = gr.File(
                        label="GeoTIFF: 0 dry, 1 new flood, 2 water before and after, 255 no data",
                        visible=False,
                        scale=1,
                    )
        button.click(analyse, [w, s, e, n, pre, post], [stats, web_map, preview, tif])
        for preset, example in zip(presets, EXAMPLES, strict=True):
            preset.click(lambda ex=example: tuple(ex[1:]), None, [w, s, e, n, pre, post])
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
    build(str(model)).launch(
        server_name="127.0.0.1", server_port=args.port, theme=build_theme(), css=CSS, js=FORCE_DARK_JS
    )


if __name__ == "__main__":
    main()
