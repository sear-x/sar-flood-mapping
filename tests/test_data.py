import numpy as np
import pytest

from sarflood.baselines import fit_global_threshold, otsu_threshold, predict_threshold
from sarflood.data.dataset import TrainCrops, augment, load_split
from sarflood.data.dem import pixel_size_m, slope_degrees
from sarflood.data.features import Normaliser, build_channels
from sarflood.data.sen1floods11 import load_label, read_split


def test_read_split_strips_suffixes(synthetic_data):
    assert read_split(synthetic_data, "train")[0] == "Ghana_train0"
    assert len(read_split(synthetic_data, "bolivia")) == 2


def test_label_keeps_nodata(synthetic_data):
    lab = load_label(synthetic_data, "Ghana_train0")
    assert set(np.unique(lab)) == {-1, 0, 1}


def test_build_channels_ratio_and_clip():
    s1 = np.array([[[-10.0, -60.0]], [[-17.0, -70.0]]], dtype=np.float32)
    x = build_channels(s1, ["vv", "vh", "vv_minus_vh"])
    assert x.shape == (3, 1, 2)
    assert x[2, 0, 0] == pytest.approx(7.0)
    assert x[0, 0, 1] == -50.0  # clipped


def test_build_channels_dem_relative_elevation():
    s1 = np.zeros((2, 2, 2), dtype=np.float32)
    dem = np.stack([np.array([[10, 12], [14, 16]], dtype=np.float32), np.full((2, 2), 3.0, np.float32)])
    x = build_channels(s1, ["elevation", "slope"], dem)
    assert np.allclose(x[0], [[-3, -1], [1, 3]])
    with pytest.raises(ValueError):
        build_channels(s1, ["slope"])


def test_normaliser_uses_finite_values_and_fills_nan():
    a = np.array([[[1.0, 3.0, np.nan]]], dtype=np.float32)
    norm = Normaliser.fit([a])
    assert norm.mean == pytest.approx([2.0]) and norm.std == pytest.approx([1.0])
    z = norm.apply(a)
    assert np.allclose(z, [[[-1.0, 1.0, 0.0]]])
    assert Normaliser.from_dict(norm.to_dict()) == norm


def test_otsu_separates_dark_water(synthetic_data):
    arrays = load_split(synthetic_data, "test", ["vv"])
    vv, lab = arrays.vv_db[0], arrays.labels[0]
    pred = predict_threshold(vv, otsu_threshold(vv))
    valid = lab >= 0
    assert (pred[valid] == (lab[valid] == 1)).mean() > 0.95
    t = fit_global_threshold(arrays.vv_db, arrays.labels)
    assert -22 < t < -8


def test_otsu_handles_empty_and_flat_input():
    assert otsu_threshold(np.full((4, 4), np.nan)) is None
    assert otsu_threshold(np.full((4, 4), -5.0)) is None
    assert not predict_threshold(np.zeros((3, 3)), None).any()


def test_train_crops_reproducible_and_aligned(synthetic_data):
    arrays = load_split(synthetic_data, "train", ["vv", "vh"])
    x = np.stack([np.nan_to_num(a) for a in arrays.raw])
    ds = TrainCrops(x, arrays.labels, crop_size=32, crops_per_chip=2, seed=1)
    assert len(ds) == 12
    xa, ya = ds[3]
    xb, yb = ds[3]
    assert xa.shape == (2, 32, 32) and ya.shape == (32, 32)
    assert np.array_equal(xa.numpy(), xb.numpy()) and np.array_equal(ya.numpy(), yb.numpy())
    # Water pixels stay dark after cropping and augmentation: image and label moved together.
    water = ya.numpy() == 1
    assert xa.numpy()[0][water].mean() < xa.numpy()[0][ya.numpy() == 0].mean() - 8


def test_augment_moves_image_and_label_together():
    rng = np.random.default_rng(3)
    y = np.arange(16).reshape(4, 4)
    x = np.stack([y, y * 2]).astype(np.float32)
    for _ in range(8):
        xa, ya = augment(x, y, rng)
        assert np.array_equal(xa[0], ya) and np.array_equal(xa[1], ya * 2)


def test_slope_of_a_known_plane():
    yy, xx = np.mgrid[0:10, 0:10].astype(float)
    elev = xx * 10.0  # rises 10 m per 10 m pixel -> 45 degrees
    assert np.allclose(slope_degrees(elev, 10.0, 10.0), 45.0)
    dx, dy = pixel_size_m(type("T", (), {"a": 1e-4, "e": -1e-4})(), 0.0)
    assert dx == pytest.approx(11.13, rel=1e-3) and dy == pytest.approx(11.06, rel=1e-3)
