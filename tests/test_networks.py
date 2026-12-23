import pytest
import torch
from torch import Tensor

from facadeseg_rt.networks import build, training_loss
from facadeseg_rt.pidnet import PidNet, _translate, boundary_loss
from facadeseg_rt.taxonomy import IGNORE, Part, Soiling

WEIGHTS = {"parts": torch.ones(len(Part)), "soiling": torch.ones(len(Soiling))}


def batch() -> tuple[Tensor, Tensor, Tensor]:
    torch.manual_seed(0)
    parts = torch.full((2, 128, 128), int(Part.WALL), dtype=torch.uint8)
    parts[:, 30:70, 30:70] = int(Part.WINDOW)
    soiling = torch.zeros((2, 128, 128), dtype=torch.uint8)
    soiling[:, 90:] = 1
    return torch.rand(2, 3, 128, 128) * 255, parts, soiling


@pytest.mark.parametrize("encoder", ["mobilenetv3_large_100.ra_in1k", "pidnet-s"])
def test_every_layer_that_can_learn_gets_a_gradient(encoder: str) -> None:
    model = build(encoder, 32, pretrained=False).train()
    images, parts, soiling = batch()
    loss, _ = training_loss(model, images, parts, soiling, WEIGHTS)
    loss.backward()  # type: ignore[no-untyped-call]
    assert not [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]


@pytest.mark.parametrize("missing", ["parts", "soiling", "both"])
def test_missing_labels_are_safe_for_the_extra_losses(missing: str) -> None:
    model = build("pidnet-s", 32, pretrained=False).train()
    images, parts, soiling = batch()
    if missing != "soiling":
        parts[:] = IGNORE
    if missing != "parts":
        soiling[:] = IGNORE
    loss, _ = training_loss(model, images, parts, soiling, WEIGHTS)
    loss.backward()  # type: ignore[no-untyped-call]
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_boundary_loss_prefers_real_edges() -> None:
    parts = torch.zeros((1, 64, 64), dtype=torch.uint8)
    parts[:, :, 32:] = 1
    right, wrong = torch.full((1, 1, 64, 64), -5.0), torch.full((1, 1, 64, 64), -5.0)
    right[..., 30:34], wrong[..., 5:9] = 5.0, 5.0
    assert boundary_loss(right, parts) < 0.1 * boundary_loss(wrong, parts)


def test_edges_next_to_unlabelled_pixels_are_not_taught() -> None:
    parts = torch.zeros((1, 64, 64), dtype=torch.uint8)
    parts[:, :, 32:] = IGNORE
    certain = torch.full((1, 1, 64, 64), -20.0)
    assert boundary_loss(certain, parts) < 1e-3


def test_published_weight_names_have_a_place() -> None:
    names = (
        "stem.0.conv.weight",
        "stem.1.bn.running_mean",
        "stem.4.0.downsample.conv.weight",
        "i_branch_layers.2.1.conv3.bn.weight",
        "p_branch_layers.0.1.conv2.conv.weight",
        "compression_2.bn.bias",
        "pag_1.f_i.conv.weight",
    )
    own = PidNet(pretrained=False).state_dict()
    assert all(_translate(n) in own for n in names)


def test_teacher_encoder_stays_frozen_and_sizes_are_free() -> None:
    model = build("vit_small_patch14_dinov2.lvd142m", 32, pretrained=False).train()
    assert not model.encoder.training
    assert not any(p.requires_grad for p in model.encoder.parameters())
    with torch.inference_mode():
        parts, soiling = model.eval()(torch.rand(1, 3, 96, 160) * 255)
    assert parts.shape == (1, len(Part), 24, 40)
    assert soiling.shape == (1, len(Soiling), 24, 40)
