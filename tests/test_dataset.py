import numpy as np
import pytest

from oilpalm.config import FOUR_BAND_INDEX, IGNORE, load_experiment
from oilpalm.dataset import (
    fill_unobserved,
    grid_ids,
    load_grid_table,
    normalization,
)


def sample(channels=10, size=5):
    image = np.random.default_rng(5).normal(size=(channels, size, size))
    target = (np.indices((size, size)).sum(axis=0) % 2).astype(np.uint8)
    target[0, 0] = IGNORE
    return image.astype(np.float32), target


def test_normalization_ignores_unlabelled_pixels():
    image, target = sample()
    expected = normalization({2: (image, target)}, [2])
    image[:, 0, 0] = 1e8
    assert normalization({2: (image, target)}, [2]) == expected
    np.testing.assert_allclose(
        expected["mean"], image[:, target != IGNORE].mean(axis=1), rtol=1e-6
    )


def test_normalization_rejects_constant_band():
    target = np.array([[0, 1], [0, 1]], np.uint8)
    with pytest.raises(ValueError, match="Constant"):
        normalization({1: (np.ones((10, 2, 2), np.float32), target)}, [1])


def test_unobserved_pixels_become_training_mean():
    observed = np.array([[True, False]])
    image = np.array([[[1.0, np.nan]]], np.float32)
    filled = fill_unobserved(image, observed, dict(mean=[2.0]))
    assert filled.tolist() == [[[1.0, 2.0]]]


def test_patches_keep_image_and_target_aligned():
    pytest.importorskip("torch")
    from oilpalm.patches import PatchDataset

    target = np.zeros((128, 128), np.uint8)
    target[:40, :70] = 1
    dataset = PatchDataset(
        {1: (target[None].astype(np.float32), target)}, dict(mean=[0.0], std=[1.0])
    )
    for _ in range(12):
        image, label = dataset[0]
        assert np.array_equal(image[0].numpy(), label.numpy())


def test_cohort_table_matches_registered_design():
    rows = load_grid_table()
    primary = [r for r in rows if r["primary_eligible"]]
    assert len(rows) == 25 and len({r["group_id"] for r in rows}) == 17
    assert len(primary) == 11 and len({r["group_id"] for r in primary}) == 9
    assert FOUR_BAND_INDEX == (0, 1, 2, 6)


def test_geographic_folds_never_share_groups():
    rows = load_grid_table()
    tested = []
    for fold in load_experiment()["folds"]:
        train, test = set(fold["outer_training_groups"]), set(fold["outer_test_groups"])
        assert not train & test
        assert not set(grid_ids(rows, train)) & set(grid_ids(rows, test))
        tested += test
        for inner in fold["inner_folds"]:
            fitted, held = set(inner["training_groups"]), set(
                inner["validation_groups"]
            )
            assert not fitted & held and fitted | held == train
    assert sorted(tested) == sorted({r["group_id"] for r in rows})
