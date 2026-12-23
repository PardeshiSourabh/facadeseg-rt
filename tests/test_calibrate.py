import pytest
import torch

from facadeseg_rt.calibrate import fit_line, fit_temperature
from facadeseg_rt.model import Deployed, FacadeNet, Scaling


def test_temperature_undoes_known_overconfidence() -> None:
    torch.manual_seed(0)
    honest = torch.randn(40000, 4) * 2
    labels = torch.distributions.Categorical(logits=honest).sample()
    assert fit_temperature(honest * 3, labels) == pytest.approx(3, rel=0.05)


def test_line_undoes_known_scale_and_shift() -> None:
    torch.manual_seed(0)
    honest = torch.randn(80000) * 2 - 1
    labels = (torch.rand(80000) < honest.sigmoid()).float()
    scale, shift = fit_line((honest + 2) * 4, labels)
    assert (scale, shift) == (pytest.approx(0.25, rel=0.06), pytest.approx(-2, rel=0.06))


def test_scaling_changes_confidence_but_not_the_chosen_part() -> None:
    torch.manual_seed(0)
    model, image = FacadeNet(width=32, pretrained=False).eval(), torch.rand(1, 3, 64, 96) * 255
    with torch.inference_mode():
        plain, scaled = Deployed(model)(image), Deployed(model, Scaling(3.0, 0.5, -1.0))(image)
    assert torch.equal(plain[0], scaled[0])
    assert (scaled[1] < plain[1]).all()
    assert torch.allclose(scaled[2], (0.5 * plain[2].logit() - 1.0).sigmoid(), atol=1e-5)
