"""Run every experiment in ``configs/plan.yaml``, resumably.

A run whose ``metrics.json`` already exists is skipped, so after a crash or a lost runtime
the same command picks up where it stopped. A failed run is logged and the batch moves on;
the summary at the end lists failures.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import yaml

from sarflood.config import RunConfig


def load_plan(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def batch_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--plan", default="configs/plan.yaml")
    p.add_argument("--configs-dir", default="configs")
    p.add_argument("--output-root", default="runs")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--only", action="append", help="run only these config names (repeatable)")
    args = p.parse_args(argv)

    from sarflood.train import run  # heavy imports after argument parsing

    out_root = Path(args.output_root)
    status_path = out_root / "batch_status.jsonl"
    out_root.mkdir(parents=True, exist_ok=True)
    failures = []
    for item in load_plan(args.plan):
        name = item["config"]
        if args.only and name not in args.only:
            continue
        for i, seed in enumerate(item["seeds"]):
            cfg = RunConfig.from_yaml(Path(args.configs_dir) / f"{name}.yaml", seed=seed)
            run_dir = out_root / cfg.run_id
            if (run_dir / "metrics.json").exists():
                print(f"skip {cfg.run_id} (done)", flush=True)
                continue
            keep = bool(item.get("keep_model")) and i == 0
            started = time.time()
            event = {"run_id": cfg.run_id, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
            try:
                run(cfg, out_root, keep_model=keep, data_dir=args.data_dir)
                event["status"] = "ok"
            except Exception as exc:  # keep going: one bad run should not sink the batch
                traceback.print_exc()
                event.update(status="failed", error=repr(exc))
                failures.append(cfg.run_id)
            event["minutes"] = round((time.time() - started) / 60, 1)
            with open(status_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")
            print(f"=== {cfg.run_id}: {event['status']} ({event['minutes']} min)", flush=True)
    print("BATCH DONE" + (f"; failed: {failures}" if failures else "; all ok"), flush=True)
