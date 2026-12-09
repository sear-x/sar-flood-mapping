"""Command-line entry points (see ``[project.scripts]`` in pyproject.toml)."""

from __future__ import annotations

import argparse
from pathlib import Path

from sarflood.data.sen1floods11 import SPLIT_FILES, default_data_dir, read_split


def download_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Download the Sen1Floods11 hand-labelled chips and splits.")
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--splits", nargs="*", default=list(SPLIT_FILES))
    args = p.parse_args(argv)
    from sarflood.data.sen1floods11 import download

    n = download(args.data_dir, args.splits)
    print(f"{n} chips ready in {args.data_dir}")


def dem_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fetch Copernicus DEM elevation and slope for every chip.")
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    from sarflood.data.dem import prepare_dem

    chips = sorted({c for s in SPLIT_FILES for c in read_split(args.data_dir, s)})
    failed = prepare_dem(args.data_dir, chips, args.workers)
    print(f"DEM ready for {len(chips) - len(failed)}/{len(chips)} chips")
    if failed:
        raise SystemExit(f"DEM failed for {len(failed)} chips: {failed[:10]}")


def train_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run one experiment from a YAML config.")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--output-root", default="runs")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--keep-model", action="store_true")
    args = p.parse_args(argv)
    from sarflood.config import RunConfig
    from sarflood.train import run

    cfg = RunConfig.from_yaml(args.config, seed=args.seed)
    run(cfg, args.output_root, keep_model=args.keep_model, data_dir=args.data_dir)


def evaluate_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Score a saved U-Net checkpoint on Sen1Floods11 splits.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--splits", nargs="*", default=["test", "bolivia"])
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    args = p.parse_args(argv)
    import json

    import torch

    from sarflood.data.dataset import load_split
    from sarflood.evaluate import evaluate_split
    from sarflood.modeling import load_checkpoint, predict_proba

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, norm, meta = load_checkpoint(args.checkpoint, device)
    out = {}
    for split in args.splits:
        arrays = load_split(args.data_dir, split, meta["channels"])

        def predict(i, arrays=arrays):
            return predict_proba(model, norm.apply(arrays.raw[i]), device=device, overlap=0) >= 0.5

        summary, _, _ = evaluate_split(arrays, predict, split)
        out[split] = summary["overall"]
    print(json.dumps(out, indent=2))


def report_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Summarise results/<run>/metrics.json as markdown tables.")
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("docs/results_table.md"))
    p.add_argument("--order", nargs="*", default=None, help="config names in display order")
    args = p.parse_args(argv)
    from sarflood.report import build_report

    text = build_report(args.results, args.order)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)


def figures_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Failure-case and per-chip comparison figures.")
    p.add_argument("--run", type=Path, required=True, help="U-Net run dir holding preds.npz and per_chip.csv")
    p.add_argument("--otsu-run", type=Path, required=True, help="otsu_chip run dir holding per_chip.csv")
    p.add_argument("--data-dir", type=Path, default=default_data_dir())
    p.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = p.parse_args(argv)
    from sarflood.figures import failure_cases, per_chip_scatter

    chips = failure_cases(args.run, args.data_dir, args.out_dir / "failure_cases.png")
    per_chip_scatter(
        args.run / "per_chip.csv", args.otsu_run / "per_chip.csv", args.out_dir / "per_chip_iou.png"
    )
    print("failure cases:", ", ".join(chips))
