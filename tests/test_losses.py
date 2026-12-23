import torch
import torch.nn.functional as F

from facadeseg_rt.losses import class_weights, combined_loss, segmentation_loss, soiling_loss
from facadeseg_rt.model import Logits
from facadeseg_rt.taxonomy import IGNORE, Soiling


def test_ignored_pixels_do_not_affect_the_loss() -> None:
    torch.manual_seed(0)
    logits, target = torch.randn(2, 5, 8, 8), torch.randint(0, 5, (2, 8, 8))
    target[:, :4] = IGNORE
    changed = logits.clone()
    changed[:, :, :4] = torch.randn(2, 5, 4, 8) * 50
    assert torch.allclose(segmentation_loss(logits, target), segmentation_loss(changed, target))


def test_ignored_pixels_get_no_gradient() -> None:
    logits = torch.randn(1, 2, 4, 4, requires_grad=True)
    target = torch.zeros(1, 4, 4, dtype=torch.uint8)
    target[0, 0, 0] = IGNORE
    segmentation_loss(logits, target).backward()
    assert logits.grad is not None
    assert logits.grad[0, :, 0, 0].abs().sum() == 0
    assert logits.grad[0, :, 1, 1].abs().sum() > 0


def test_batch_without_one_label_type_trains_safely() -> None:
    parts, soiling = torch.randn(2, 5, 8, 8, requires_grad=True), torch.randn(2, 2, 8, 8, requires_grad=True)
    missing = torch.full((2, 8, 8), IGNORE, dtype=torch.uint8)
    loss, terms = combined_loss(Logits(parts, soiling), torch.randint(0, 5, (2, 8, 8)), missing)
    loss.backward()
    assert torch.isfinite(loss)
    assert terms["soiling"] == 0
    assert soiling.grad is not None and soiling.grad.abs().sum() == 0
    assert parts.grad is not None and torch.isfinite(parts.grad).all()


def test_cross_entropy_term_matches_pytorch() -> None:
    torch.manual_seed(1)
    logits, target = torch.randn(1, 3, 6, 6), torch.randint(0, 3, (1, 6, 6))
    weights = torch.tensor([0.5, 1.0, 2.0])
    probabilities, truth = logits.softmax(1), F.one_hot(target, 3).movedim(-1, 1)
    overlap = (probabilities * truth).sum((0, 2, 3))
    dice = 1 - (2 * overlap / (probabilities + truth).sum((0, 2, 3))).mean()
    expected = F.cross_entropy(logits, target, weight=weights) + dice
    assert torch.allclose(segmentation_loss(logits, target, weights), expected)


def test_rare_classes_weigh_more() -> None:
    weights = class_weights({"wall": 0.6, "door": 0.01}, ["wall", "door"])
    assert weights[1] > weights[0]
    assert torch.isclose(weights.mean(), torch.tensor(1.0))


def test_dirt_without_clean_labels_is_only_compared_within_its_photo() -> None:
    torch.manual_seed(2)
    logits = torch.randn(1, 2, 8, 8)
    target = torch.full((1, 8, 8), IGNORE, dtype=torch.uint8)
    target[0, :2] = Soiling.SOILED
    dirtier_overall = logits.clone()
    dirtier_overall[:, Soiling.SOILED] += 5
    assert torch.allclose(soiling_loss(logits, target), soiling_loss(dirtier_overall, target))
    dirtier_where_marked = logits.clone()
    dirtier_where_marked[0, Soiling.SOILED, :2] += 5
    assert soiling_loss(dirtier_where_marked, target) < soiling_loss(logits, target)


def test_dirt_with_clean_labels_keeps_the_plain_loss() -> None:
    torch.manual_seed(3)
    logits, target = torch.randn(2, 2, 8, 8), torch.randint(0, 2, (2, 8, 8), dtype=torch.uint8)
    target[:, :2] = IGNORE
    assert torch.equal(soiling_loss(logits, target), segmentation_loss(logits, target))
