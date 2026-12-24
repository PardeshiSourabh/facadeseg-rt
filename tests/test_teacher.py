from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from facadeseg_rt.errors import DataError, LicenceError
from facadeseg_rt.losses import imitation_loss
from facadeseg_rt.model import Logits
from facadeseg_rt.train import train
from test_training import CONFIG, REGISTRY


def _logits(seed: int, size: int = 16) -> Logits:
    random = torch.Generator().manual_seed(seed)
    return Logits(*(torch.randn(2, classes, size, size, generator=random) for classes in (5, 2)))


def test_imitation_costs_nothing_only_when_the_answers_match() -> None:
    same, other = _logits(0), _logits(1)
    assert imitation_loss(same, same).item() == pytest.approx(0, abs=1e-6)
    assert imitation_loss(same, other).item() > 0.1
    shifted = Logits(*(x + 3 for x in same))
    assert imitation_loss(shifted, same).item() == pytest.approx(0, abs=1e-5)


def test_imitation_moves_every_pixel_towards_the_teacher() -> None:
    teacher = _logits(1)
    ours = Logits(*(x.requires_grad_() for x in _logits(0, size=8)))
    before = imitation_loss(ours, teacher)
    before.backward()  # type: ignore[no-untyped-call]
    grads: list[Tensor] = [x.grad for x in ours if x.grad is not None]
    assert len(grads) == 2 and all((g.abs().sum(1) > 0).all() for g in grads)
    moved = Logits(*(x.detach() - 20 * g for x, g in zip(ours, grads, strict=True)))
    assert imitation_loss(moved, teacher) < before


def test_small_network_learns_from_its_teacher_and_inherits_its_limits(
    make_dataset: Callable[..., Path], tmp_path: Path
) -> None:
    root = make_dataset("drawn")
    registry = tmp_path / "datasets.toml"
    free = REGISTRY.format(name="drawn", licence="CC BY 4.0", commercial="true")
    blocked = REGISTRY.format(name="limited", licence="CC BY-NC 4.0", commercial="false")
    registry.write_text(free + blocked)
    options = {"root": root, "runs": tmp_path / "runs", "registry": registry, "device": "cpu"}
    big = replace(CONFIG, name="big", steps=1, check_every=1)
    small = replace(big, name="small", teacher="big")
    with pytest.raises(DataError, match="Train big first"):
        train(small, **options)  # type: ignore[arg-type]
    taught_by = train(big, **options)  # type: ignore[arg-type]
    alone = torch.load(train(replace(big, name="alone"), **options), weights_only=True)  # type: ignore[arg-type]
    taught = torch.load(train(small, **options), weights_only=True)  # type: ignore[arg-type]
    assert taught["datasets"] == ["drawn"]
    assert any(not torch.equal(alone["model"][k], v) for k, v in taught["model"].items())
    state = torch.load(taught_by, weights_only=True)
    torch.save({**state, "datasets": ["drawn", "limited"]}, taught_by)
    with pytest.raises(LicenceError, match="limited"):
        train(replace(small, name="blocked"), **options)  # type: ignore[arg-type]
