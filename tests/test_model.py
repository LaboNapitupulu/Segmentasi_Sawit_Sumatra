import numpy as np
import pytest

torch = pytest.importorskip("torch")

from oilpalm.losses import bce_dice_loss
from oilpalm.model import Ensemble, UNet
from oilpalm.training import seed_everything, select


def test_band_variants_share_all_weights_except_first_layer():
    seed_everything(42)
    four = UNet(4)
    seed_everything(42)
    ten = UNet(10)
    other = ten.state_dict()
    for key, value in four.state_dict().items():
        if key != "enc.0.0.weight":
            assert torch.equal(value, other[key]), key
    sizes = [sum(p.numel() for p in m.parameters()) for m in (four, ten)]
    assert sizes[1] - sizes[0] == 864
    with torch.inference_mode():
        assert ten(torch.ones(1, 10, 128, 128)).shape == (1, 128, 128)


def test_loss_skips_ignored_pixels():
    target = torch.tensor([[0, 1, 255]])
    weight = torch.tensor(1.0)
    a = bce_dice_loss(torch.tensor([[-2.0, 3.0, 50.0]]), target, weight)
    b = bce_dice_loss(torch.tensor([[-2.0, 3.0, -50.0]]), target, weight)
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        bce_dice_loss(torch.zeros(1, 3), torch.full((1, 3), 255), weight)


def test_ensemble_averages_probabilities():
    class Constant(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value

        def forward(self, x):
            return torch.full_like(x[:, 0], self.value)

    output = Ensemble([Constant(0.0), Constant(100.0)])(torch.zeros(2, 10, 4, 4))
    assert torch.allclose(output, torch.full((2, 4, 4), 0.75))


def test_selection_uses_inner_scores_and_prefers_four_bands_on_ties():
    folds = [
        dict(outer_fold=o, inner_folds=[dict(inner_fold=1), dict(inner_fold=2)])
        for o in (1, 2, 3)
    ]

    def read_fit(outer, condition, inner):
        ten = condition == "ten_bands"
        score = 0.5 + ten * 4e-7 if outer == 2 else 0.4 + ten * 0.05
        return dict(best_epoch=outer * 2 + inner + ten * 4, validation_miou=score)

    chosen = select(folds, read_fit)
    assert [s["shared_epochs"] for s in chosen["outer"]] == [5, 7, 9]
    assert chosen["outer"][1]["selected"] == "four_bands"
    assert chosen["full_data"]["selected"] == "ten_bands"
    assert chosen["full_data"]["shared_epochs"] == 7
