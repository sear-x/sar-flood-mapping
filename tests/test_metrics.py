import numpy as np
import pytest
import torch

from sarflood.metrics import confusion, scores, summarise
from sarflood.modeling import masked_loss


def test_confusion_ignores_unlabelled_pixels():
    label = np.array([[1, 1, 0, -1], [0, 0, 1, -1]])
    pred = np.array([[1, 0, 1, 1], [0, 0, 1, 1]], dtype=bool)
    c = confusion(pred, label)
    assert c == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}  # the two -1 pixels count nowhere


def test_scores_values_and_undefined():
    s = scores({"tp": 2, "fp": 1, "fn": 1, "tn": 2})
    assert s["iou"] == pytest.approx(0.5)
    assert s["f1"] == pytest.approx(2 / 3)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    empty = scores({"tp": 0, "fp": 0, "fn": 0, "tn": 10})
    assert empty["iou"] is None and empty["precision"] is None and empty["accuracy"] == 1.0


def test_summarise_overall_vs_per_chip():
    rows = [
        {"tp": 90, "fp": 10, "fn": 0, "tn": 0},  # IoU 0.9
        {"tp": 1, "fp": 0, "fn": 9, "tn": 90},  # IoU 0.1
        {"tp": 0, "fp": 0, "fn": 0, "tn": 100},  # undefined: no water anywhere
    ]
    s = summarise(rows)
    assert s["overall"]["iou"] == pytest.approx(91 / 110)
    assert s["per_chip_mean"]["iou"] == pytest.approx(0.5)
    assert s["n_chips"] == 3 and s["n_chips_undefined"] == 1


def test_masked_loss_ignores_nodata_targets():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 8, 8)
    target = torch.randint(0, 2, (2, 8, 8))
    masked = target.clone()
    masked[:, :4] = -1
    # Changing logits where the target is -1 must not change the loss.
    logits2 = logits.clone()
    logits2[:, :, :4] += 100
    assert masked_loss(logits, masked).item() == pytest.approx(masked_loss(logits2, masked).item(), rel=1e-5)
    assert masked_loss(logits, target).item() != pytest.approx(masked_loss(logits2, target).item())
