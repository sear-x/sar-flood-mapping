"""Find the trained weights, downloading them from the GitHub release on first use.

Lookup order when no path is given:

1. ``$SARFLOOD_MODEL`` if set
2. ``models/unet_s1.pt`` in the current folder (where training scripts put it)
3. the user cache, ``~/.cache/sarflood/unet_s1.pt``, downloaded there if missing

Downloads are checked against a SHA-256 checksum before they are used.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

RELEASE_URL = "https://github.com/sear-x/sar-flood-mapping/releases/download/weights-v2.0/unet_s1.pt"
RELEASE_SHA256 = "42e23281a3314d44c313e4fcc814be3aad0bd196b62a0ca259f0f1b16b5fd46f"
LOCAL_MODEL = Path("models/unet_s1.pt")


def cache_dir() -> Path:
    return Path(os.environ.get("SARFLOOD_CACHE", Path.home() / ".cache" / "sarflood"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha256: str) -> Path:
    """Download to ``dest`` atomically; refuse (and delete) the file if the checksum differs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading model weights (~49 MB) from {url}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=300) as resp, open(tmp, "wb") as fh:
            while block := resp.read(1 << 20):
                fh.write(block)
        got = sha256(tmp)
        if got != expected_sha256:
            raise ValueError(f"checksum mismatch for {url}: expected {expected_sha256}, got {got}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def resolve_model(path: str | Path | None = None, url: str = RELEASE_URL, sha: str = RELEASE_SHA256) -> Path:
    """Path to usable weights. An explicit path must exist; otherwise fall back as described above."""
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"model not found: {p}")
        return p
    if env := os.environ.get("SARFLOOD_MODEL"):
        return resolve_model(env)
    if LOCAL_MODEL.exists():
        return LOCAL_MODEL
    cached = cache_dir() / "unet_s1.pt"
    if cached.exists():
        return cached
    return download(url, cached, sha)
