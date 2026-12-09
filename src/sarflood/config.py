"""Experiment configuration: one YAML file per experiment under ``configs/``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

MODELS = ("unet", "otsu_chip", "otsu_global", "vv_threshold_oracle")


@dataclass
class RunConfig:
    name: str
    # "unet" trains a network; the others are training-free threshold baselines (see baselines.py).
    model: str = "unet"
    # Input channels, in order. See sarflood.data.features.CHANNELS for what each one is.
    channels: list[str] = field(default_factory=lambda: ["vv", "vh", "vv_minus_vh"])
    encoder: str = "resnet34"
    encoder_weights: str | None = "imagenet"
    epochs: int = 60
    # Each epoch draws this many random crops from every training chip.
    crops_per_chip: int = 4
    crop_size: int = 256
    batch_size: int = 16
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    dice_weight: float = 1.0
    num_workers: int = 2
    # "auto": bf16 autocast on Ampere+ GPUs, fp16 with loss scaling on older GPUs, fp32 on CPU.
    precision: str = "auto"
    # Cap on chips per split (None = all); only for smoke tests.
    limit: int | None = None
    seed: int = 42
    notes: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> RunConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{path}: unknown config keys {sorted(unknown)}")
        cfg = cls(**raw)
        if cfg.model not in MODELS:
            raise ValueError(f"{path}: model must be one of {MODELS}, got {cfg.model!r}")
        return cfg

    @property
    def run_id(self) -> str:
        return f"{self.name}__seed{self.seed}"

    @property
    def needs_dem(self) -> bool:
        return any(c in ("elevation", "slope") for c in self.channels)

    def to_dict(self) -> dict:
        return asdict(self)
