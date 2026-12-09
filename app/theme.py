"""Look of the demo: a quiet graphite interface where the flood map carries the colour.

Direction: sober, exact, field-ready; the world of survey maps and an operations desk at night.
The only colours are the map's own: flood red for new water and river blue for water that was
already there. They reappear as small swatches next to the matching numbers.
Values follow a 4 px spacing grid. Design pass guided by unslop (Damir Sokolovsky, CC BY 4.0).
"""

from __future__ import annotations

import gradio as gr

# Graphite ramp (dark) and the two map colours. Keep FLOOD/WATER in step with
# sarflood.mapping.export.RGBA so the stats and the map speak the same language.
PAGE = "#141415"
CARD = "#19191b"
RAISED = "#232325"
TEXT = "#ededed"
TEXT_2 = "#a1a1a6"
TEXT_3 = "#85858b"
HAIRLINE = "rgba(237, 237, 237, 0.08)"
FLOOD = "#d62728"
FLOOD_TEXT = "#e5484d"  # the flood red, lifted for contrast as text on the dark card
WATER = "#1f77b4"


def build_theme() -> gr.themes.Base:
    theme = gr.themes.Base(
        font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_md,
        text_size=gr.themes.sizes.text_md,
    )
    dark = {
        "body_background_fill": PAGE,
        "body_text_color": TEXT,
        "body_text_color_subdued": TEXT_2,
        "background_fill_primary": CARD,
        "background_fill_secondary": PAGE,
        "block_background_fill": CARD,
        "block_border_color": HAIRLINE,
        "block_border_width": "1px",
        "block_label_background_fill": "transparent",
        "block_label_text_color": TEXT_2,
        "block_label_border_width": "0px",
        "block_title_text_color": TEXT_2,
        "block_title_text_weight": "400",
        "block_info_text_color": TEXT_3,
        "border_color_primary": HAIRLINE,
        "border_color_accent": TEXT_2,
        "input_background_fill": RAISED,
        "input_border_color": HAIRLINE,
        "input_border_color_focus": TEXT_2,
        "input_placeholder_color": TEXT_3,
        "button_primary_background_fill": TEXT,
        "button_primary_background_fill_hover": "#ffffff",
        "button_primary_text_color": PAGE,
        "button_primary_border_color": TEXT,
        "button_secondary_background_fill": RAISED,
        "button_secondary_text_color": TEXT,
        "table_even_background_fill": CARD,
        "table_odd_background_fill": PAGE,
        "table_border_color": HAIRLINE,
        "table_row_focus": RAISED,
        "link_text_color": TEXT,
        "color_accent_soft": RAISED,
        "loader_color": TEXT_2,
        "shadow_drop": "none",
        "shadow_drop_lg": "none",
        "block_shadow": "none",
    }
    values = {}
    for key, value in dark.items():
        values[key] = value
        if hasattr(theme, f"{key}_dark"):  # some settings have no separate dark value
            values[f"{key}_dark"] = value
    values.update(
        block_radius="12px",
        input_radius="8px",
        button_large_radius="8px",
        button_large_padding="12px 20px",
        button_large_text_weight="500",
        button_large_text_size="15px",
        block_padding="16px",
        layout_gap="16px",
        button_transition="background-color 150ms cubic-bezier(0.22, 1, 0.36, 1)",
    )
    return theme.set(**values)


# Always dark: the map and the radar preview read best on a dark surround.
FORCE_DARK_JS = """
() => {
  document.body.classList.add('dark');
  document.documentElement.style.colorScheme = 'dark';
}
"""

CSS = f"""
.gradio-container {{ max-width: 1440px !important; padding: 24px 32px 48px !important; }}
footer {{ display: none !important; }}

/* HTML blocks that are pure text: no block padding of their own */
.bare {{ padding: 0 !important; min-height: 0 !important; border: 0 !important;
  background: none !important; }}
.bare .html-container {{ padding: 0 !important; }}

/* Header */
.page-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 24px;
  padding: 8px 0 24px; border-bottom: 1px solid {HAIRLINE}; margin-bottom: 8px; }}
.page-head h1 {{ font-size: 24px; line-height: 32px; font-weight: 500; margin: 0; color: {TEXT}; }}
.page-head p {{ font-size: 14px; line-height: 20px; color: {TEXT_2}; margin: 4px 0 0; max-width: 44rem; }}
.page-head .source {{ font-family: var(--font-mono); font-size: 12px; color: {TEXT_3}; white-space: nowrap; }}

/* Left panel */
.section-label {{ font-size: 13px; line-height: 20px; color: {TEXT_2}; margin: 8px 0 -8px; }}
button.preset {{ justify-content: flex-start !important; text-align: left; font-weight: 400;
  color: {TEXT_2}; }}
button.preset:hover {{ color: {TEXT}; }}
.section-label span {{ color: {TEXT_3}; font-family: var(--font-mono); font-size: 12px; margin-left: 8px; }}
.field input {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
.run-note {{ font-size: 12px; line-height: 16px; color: {TEXT_3}; margin-top: -4px; }}

/* Stats row */
.stats {{ display: grid; grid-template-columns: 1.3fr 1.3fr 1fr 1fr; gap: 12px; }}
.stat {{ background: {CARD}; border: 1px solid {HAIRLINE}; border-radius: 12px; padding: 16px 20px; }}
.stat-label {{ display: flex; align-items: center; gap: 8px; font-size: 13px; line-height: 20px;
  color: {TEXT_2}; }}
.swatch {{ width: 10px; height: 10px; border-radius: 2px; flex: none; }}
.stat-value {{ margin-top: 8px; font-size: 28px; line-height: 32px; font-weight: 500; color: {TEXT};
  font-variant-numeric: tabular-nums; }}
.stat--key .stat-value {{ font-size: 32px; color: {FLOOD_TEXT}; }}
.unit {{ font-size: 14px; color: {TEXT_2}; margin-left: 4px; font-weight: 400; }}
.meta {{ margin-top: 12px; font-family: var(--font-mono); font-size: 12px; line-height: 16px; color: {TEXT_2};
  font-variant-numeric: tabular-nums; }}
.meta .sep {{ color: {TEXT_3}; margin: 0 8px; }}
.caveat {{ margin-top: 4px; font-size: 12px; line-height: 16px; color: {TEXT_3}; }}

/* Map, the one rich element */
.map-frame {{ width: 100%; height: 560px; border: 1px solid {HAIRLINE}; border-radius: 12px; overflow: hidden;
  background: {CARD}; }}
.map-frame iframe {{ width: 100%; height: 100%; border: 0; display: block; }}
.map-empty {{ display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 8px;
  color: {TEXT_3}; font-size: 14px; }}
.map-empty .empty-title {{ color: {TEXT}; font-size: 15px; line-height: 20px; font-weight: 500; }}
.map-empty .empty-hint {{ color: {TEXT_3}; font-size: 13px; line-height: 20px; }}

@media (max-width: 900px) {{
  .gradio-container {{ padding: 16px !important; }}
  .page-head {{ flex-direction: column; gap: 8px; }}
  .stats {{ grid-template-columns: 1fr 1fr; }}
  .map-frame {{ height: 420px; }}
}}
"""
