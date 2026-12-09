"""Weight lookup and checksum-verified download, using a local file:// URL (no network)."""

import hashlib

import pytest

from sarflood import weights


def _fake_release(tmp_path):
    src = tmp_path / "release" / "unet_s1.pt"
    src.parent.mkdir()
    src.write_bytes(b"fake weights")
    return src.as_uri(), hashlib.sha256(b"fake weights").hexdigest()


def test_download_verifies_checksum(tmp_path):
    url, sha = _fake_release(tmp_path)
    dest = weights.download(url, tmp_path / "cache" / "m.pt", sha)
    assert dest.read_bytes() == b"fake weights"
    bad = tmp_path / "cache" / "bad.pt"
    with pytest.raises(ValueError, match="checksum"):
        weights.download(url, bad, "0" * 64)
    assert not bad.exists() and not bad.with_suffix(".pt.part").exists()


def test_resolve_order(tmp_path, monkeypatch):
    url, sha = _fake_release(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SARFLOOD_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("SARFLOOD_MODEL", raising=False)
    # Nothing local: downloads into the cache, then reuses it.
    got = weights.resolve_model(url=url, sha=sha)
    assert got == tmp_path / "cache" / "unet_s1.pt" and got.exists()
    assert weights.resolve_model(url="file:///nowhere", sha=sha) == got
    # A local models/unet_s1.pt wins over the cache.
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "unet_s1.pt").write_bytes(b"x")
    assert weights.resolve_model(url=url, sha=sha) == weights.LOCAL_MODEL
    # An explicit path must exist.
    with pytest.raises(FileNotFoundError):
        weights.resolve_model(tmp_path / "missing.pt")
