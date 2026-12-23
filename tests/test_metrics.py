import numpy as np

from oilpalm.metrics import (
    class_errors,
    evaluate_groups,
    group_bootstrap,
    paired_block_bootstrap,
    scores,
)


def test_scores_from_confusion_matrix():
    result = scores([[38, 22], [8, 52]])
    assert result["accuracy"] == 0.75
    assert round(result["miou"], 4) == 0.5965
    assert scores([[3, 0], [0, 0]])["miou"] is None


def test_groups_are_weighted_equally_not_by_pixels():
    rows = [
        dict(grid_id=1, group_id="A", primary_eligible=True),
        dict(grid_id=2, group_id="B", primary_eligible=True),
        dict(grid_id=3, group_id="B", primary_eligible=False),
    ]
    grids = {
        1: (None, np.array([[0, 1]], np.uint8)),
        2: (None, np.array([[0, 0, 0, 1]], np.uint8)),
    }
    probabilities = {1: np.array([[0.0, 1.0]]), 2: np.array([[0.0, 1.0, 1.0, 1.0]])}
    result = evaluate_groups(probabilities, grids, rows, ["A", "B"])
    assert set(result["per_grid"]) == {1, 2}
    assert np.isclose(result["miou"], (1 + 1 / 3) / 2)


def test_class_errors_separate_false_positives_and_negatives():
    records = class_errors(
        np.array([[0.8, 0.2], [0.1, 0.9]]),
        np.array([[9, 9], [1, 2]], np.uint8),
        np.array([[0, 0], [1, 1]], np.uint8),
    )
    by_class = {r["class_id"]: r for r in records}
    assert by_class[9]["errors"] == 1
    assert by_class[9]["error_type"] == "false_positive"
    assert by_class[1]["error_type"] == "false_negative"
    assert by_class[2]["errors"] == 0


def test_bootstrap_is_reproducible_and_zero_for_identical_models():
    assert group_bootstrap([0.1, 0.4, 0.7]) == group_bootstrap([0.1, 0.4, 0.7])
    blocks = np.array([[[1, 0], [0, 1]], [[2, 1], [0, 1]], [[0, 1], [1, 2]]])
    result = paired_block_bootstrap(
        dict(four_bands=blocks, ten_bands=blocks), repetitions=200
    )
    for interval in result["difference"].values():
        assert interval == dict(lower=0.0, upper=0.0)
