"""Tests for the validation-only loss-measure ambiguity screen."""

import pytest
import torch
import torch.nn.functional as F

from seedvii.train import sample_loss_weights, weighted_cross_entropy


def _toy():
    # Three subject/clip groups with deliberately unequal window counts.
    # class 0: (s1,c1)=2 windows, (s2,c1)=1; class 1: (s1,c2)=3.
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    subject = torch.tensor([1, 1, 2, 1, 1, 1])
    clip = torch.tensor([1, 1, 1, 2, 2, 2])
    return y, subject, clip


def test_window_mode_preserves_historical_unweighted_path():
    y, subject, clip = _toy()
    assert sample_loss_weights(y, subject, clip, "window") is None
    logits = torch.tensor([[2.0, -1.0], [-0.5, 1.0]])
    target = torch.tensor([0, 1])
    assert weighted_cross_entropy(logits, target) == F.cross_entropy(logits, target)


def test_clip_mode_equalises_each_subject_clip_total():
    y, subject, clip = _toy()
    w = sample_loss_weights(y, subject, clip, "clip")
    pair = subject * 10 + clip
    totals = torch.stack([w[pair == key].sum() for key in torch.unique(pair)])
    assert torch.allclose(totals, totals[0].expand_as(totals))
    assert w.mean().item() == pytest.approx(1.0)


def test_class_mode_equalises_total_emotion_weight():
    y, subject, clip = _toy()
    w = sample_loss_weights(y, subject, clip, "class")
    totals = torch.stack([w[y == cls].sum() for cls in torch.unique(y)])
    assert torch.allclose(totals, totals[0].expand_as(totals))


def test_clip_class_equalises_classes_and_clips_within_class():
    y, subject, clip = _toy()
    w = sample_loss_weights(y, subject, clip, "clip_class")
    pair = subject * 10 + clip

    class_totals = torch.stack([w[y == cls].sum() for cls in torch.unique(y)])
    assert torch.allclose(class_totals, class_totals[0].expand_as(class_totals))

    class0_pairs = torch.unique(pair[y == 0])
    clip_totals = torch.stack([w[pair == key].sum() for key in class0_pairs])
    assert torch.allclose(clip_totals, clip_totals[0].expand_as(clip_totals))


def test_weighted_cross_entropy_is_weight_normalised():
    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0], [2.0, 0.0]])
    target = torch.tensor([0, 1, 1])
    weight = torch.tensor([1.0, 1.0, 4.0])
    expected = (F.cross_entropy(logits, target, reduction="none") * weight).sum() / weight.sum()
    assert weighted_cross_entropy(logits, target, weight) == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["bad", "", "subject"])
def test_unknown_weighting_mode_fails_closed(mode):
    y, subject, clip = _toy()
    with pytest.raises(ValueError, match="loss_weighting"):
        sample_loss_weights(y, subject, clip, mode)

