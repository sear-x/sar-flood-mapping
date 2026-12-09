"""U-Net construction, tiled inference and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sarflood.data.features import Normaliser


def build_unet(encoder: str, in_channels: int, encoder_weights: str | None = "imagenet") -> torch.nn.Module:
    import segmentation_models_pytorch as smp

    # smp adapts the pretrained first convolution when in_channels != 3.
    return smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights, in_channels=in_channels, classes=1)


def masked_loss(logits: torch.Tensor, target: torch.Tensor, dice_weight: float = 1.0) -> torch.Tensor:
    """BCE + soft Dice over labelled pixels only (target -1 = no data contributes nothing)."""
    logits = logits.squeeze(1).float()
    valid = (target >= 0).float()
    t = target.clamp(min=0).float()
    n_valid = valid.sum().clamp(min=1.0)
    bce = (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * valid).sum() / n_valid
    p = torch.sigmoid(logits) * valid
    inter = (p * t).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + (t * valid).sum() + 1)
    return bce + dice_weight * dice


@torch.no_grad()
def predict_proba(
    model: torch.nn.Module,
    x: np.ndarray,
    device: str | torch.device = "cpu",
    tile: int = 512,
    overlap: int = 64,
    batch_size: int = 4,
) -> np.ndarray:
    """Water probability for a normalised (C, H, W) array of any size.

    Large inputs are cut into overlapping tiles whose outputs are blended with a weight that
    falls off towards tile edges, which hides seams. Inputs are padded to a multiple of 32.
    """
    model.eval()
    c, h, w = x.shape
    tile = min(tile, max(h, w))
    tile = int(np.ceil(tile / 32) * 32)
    step = max(tile - overlap, 32)
    ph = max(tile, int(np.ceil((h - tile) / step)) * step + tile) if h > tile else tile
    pw = max(tile, int(np.ceil((w - tile) / step)) * step + tile) if w > tile else tile
    padded = np.zeros((c, ph, pw), dtype=np.float32)
    padded[:, :h, :w] = x
    ramp = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
    weight = np.minimum.outer(ramp, ramp)
    weight /= weight.max()
    acc = np.zeros((ph, pw), dtype=np.float32)
    wsum = np.zeros((ph, pw), dtype=np.float32)
    corners = [(t, c0) for t in range(0, ph - tile + 1, step) for c0 in range(0, pw - tile + 1, step)]
    for i in range(0, len(corners), batch_size):
        chunk = corners[i : i + batch_size]
        batch = torch.from_numpy(np.stack([padded[:, t : t + tile, c0 : c0 + tile] for t, c0 in chunk]))
        probs = torch.sigmoid(model(batch.to(device)).float()).squeeze(1).cpu().numpy()
        for (t, c0), p in zip(chunk, probs, strict=True):
            acc[t : t + tile, c0 : c0 + tile] += p * weight
            wsum[t : t + tile, c0 : c0 + tile] += weight
    return (acc / np.maximum(wsum, 1e-6))[:h, :w]


def save_checkpoint(path: Path, model: torch.nn.Module, meta: dict) -> None:
    """Weights stored as fp16 (half the size; loaded back as fp32) plus everything needed to reuse them."""
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, **meta}, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[torch.nn.Module, Normaliser, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)  # tensors and plain settings only
    model = build_unet(ckpt["encoder"], len(ckpt["channels"]), encoder_weights=None)
    model.load_state_dict(
        {k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()}
    )
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, Normaliser.from_dict(ckpt["normaliser"]), meta
