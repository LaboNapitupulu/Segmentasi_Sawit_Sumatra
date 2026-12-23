"""Rebuild every published result from saved checkpoints and predictions."""

from __future__ import annotations

import statistics

import numpy as np
import torch

from .config import CONDITIONS, DATA, FOUR_BAND_INDEX, POINTS, THRESHOLD
from .inference import predict_patches, torch_forward
from .io import read_csv, read_json
from .metrics import (
    METRICS,
    class_errors,
    evaluate_groups,
    group_bootstrap,
    paired_block_bootstrap,
    scores,
)
from .model import Ensemble, load_checkpoint
from .training import fit_directory, fold_predictions, seed_everything


def outer_evaluation(cohort, experiment, selection):
    """Held-out scores per group and grid for each seed and condition."""
    group_rows, grid_rows = [], []
    chosen = {s["outer_fold"]: s["selected"] for s in selection["outer"]}
    for fold in experiment["folds"]:
        outer, groups = fold["outer_fold"], fold["outer_test_groups"]
        training = [
            r for r in cohort.rows if r["group_id"] in fold["outer_training_groups"]
        ]
        palm = sum(int(r["palm_pixels"]) for r in training)
        nonpalm = sum(int(r["nonpalm_pixels"]) for r in training)
        for seed in experiment["seeds"]:
            reports = {}
            for condition in CONDITIONS:
                predictions = fold_predictions(
                    cohort,
                    condition,
                    fit_directory(condition, outer, seed=seed),
                    groups,
                )
                reports[condition] = evaluate_groups(
                    predictions, cohort.grids[condition], cohort.rows, groups
                )
            constant = {
                g: np.full(p.shape, float(palm > nonpalm), np.float32)
                for g, p in predictions.items()
            }
            reports["inner_selected"] = reports[chosen[outer]]
            reports["majority_class"] = evaluate_groups(
                constant, cohort.grids["ten_bands"], cohort.rows, groups
            )
            for condition, report in reports.items():
                key = dict(outer_fold=outer, seed=seed, condition=condition)
                group_rows += [
                    dict(key, group_id=g, **v) for g, v in report["per_group"].items()
                ]
                grid_rows += [
                    dict(key, grid_id=g, **v) for g, v in report["per_grid"].items()
                ]
    return group_rows, grid_rows


def summarize(group_rows, seeds):
    """Mean over groups for each seed, then mean and sample SD over seeds."""
    per_seed, summary = [], []
    for condition in (*CONDITIONS, "inner_selected", "majority_class"):
        values = []
        for seed in seeds:
            rows = [
                r
                for r in group_rows
                if r["condition"] == condition and r["seed"] == seed
            ]
            means = {m: statistics.mean(r[m] for r in rows) for m in METRICS}
            values.append(dict(condition=condition, seed=seed, **means))
        per_seed += values
        entry = dict(condition=condition)
        for m in METRICS:
            entry[f"{m}_mean"] = statistics.mean(v[m] for v in values)
            entry[f"{m}_sd"] = statistics.stdev(v[m] for v in values)
        summary.append(entry)
    return per_seed, summary


def inner_class_errors(cohort, experiment):
    """Inner-validation errors pooled by source land-cover class and condition."""
    totals = {}
    for fold in experiment["folds"]:
        for condition in CONDITIONS:
            for inner in fold["inner_folds"]:
                directory = fit_directory(
                    condition, fold["outer_fold"], inner["inner_fold"]
                )
                predictions = fold_predictions(
                    cohort, condition, directory, inner["validation_groups"]
                )
                for g, probability in predictions.items():
                    target = cohort.grids[condition][g][1]
                    for r in class_errors(
                        probability, cohort.original_class[g], target
                    ):
                        key = condition, r["class_id"], r["error_type"]
                        pixels, errors = totals.get(key, (0, 0))
                        totals[key] = pixels + r["pixels"], errors + r["errors"]
    return [
        dict(
            condition=condition,
            class_id=code,
            error_type=kind,
            pixels=pixels,
            errors=errors,
            error_fraction=errors / pixels,
        )
        for (condition, code, kind), (pixels, errors) in sorted(totals.items())
    ]


def load_ensemble(condition, seeds, device):
    directories = [fit_directory(condition, seed=s) for s in seeds]
    norms = [read_json(d / "normalization.json") for d in directories]
    if any(n != norms[0] for n in norms):
        raise RuntimeError("Ensemble members must share one normalization")
    models = [load_checkpoint(d / "model.pt", device) for d in directories]
    return Ensemble(models).to(device).eval(), norms[0]


def confirmation(seeds):
    """Predict the 120 public 2019 reference points with both refit ensembles."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(42)
    points = read_csv(DATA / "confirmation_points.csv")
    predictions = []
    for condition in CONDITIONS:
        ensemble, norm = load_ensemble(condition, seeds, device)
        forward = torch_forward(ensemble, device, sigmoid=False)
        for point in points:
            path = POINTS / f"point_{int(point['point_id']):05d}.npz"
            with np.load(path) as chip:
                image, observed = chip["image"], chip["observed"]
            if condition == "four_bands":
                image = image[list(FOUR_BAND_INDEX)]
            center = predict_patches(forward, image, observed, norm)[64, 64]
            predictions.append(
                dict(
                    condition=condition,
                    point_id=int(point["point_id"]),
                    lon=float(point["lon"]),
                    lat=float(point["lat"]),
                    province=point["province"],
                    reference_class=int(point["reference_class"]),
                    target=int(point["target"]),
                    probability=float(center),
                    predicted=int(center >= THRESHOLD),
                )
            )
    return predictions


def point_confusion(rows):
    index = [2 * r["target"] + r["predicted"] for r in rows]
    return np.bincount(index, minlength=4).reshape(2, 2)


def confirmation_summary(predictions):
    return {
        c: scores(point_confusion([r for r in predictions if r["condition"] == c]))
        for c in CONDITIONS
    }


def uncertainty(group_rows, predictions):
    """Bootstrap intervals over geographic groups and one-degree point blocks."""
    means = {}
    for r in group_rows:
        means.setdefault(r["condition"], {}).setdefault(r["group_id"], []).append(
            r["miou"]
        )
    table = {
        c: np.array([np.mean(v) for _, v in sorted(groups.items())])
        for c, groups in means.items()
    }

    def block(r):
        return int(np.floor(r["lon"])), int(np.floor(r["lat"]))

    blocks = sorted({block(r) for r in predictions})
    matrices = {
        c: np.stack(
            [
                point_confusion(
                    [r for r in predictions if r["condition"] == c and block(r) == b]
                )
                for b in blocks
            ]
        )
        for c in CONDITIONS
    }
    return dict(
        group_miou={c: group_bootstrap(v) for c, v in table.items()},
        group_miou_difference=dict(
            ten_minus_four=group_bootstrap(table["ten_bands"] - table["four_bands"]),
            inner_selected_minus_four=group_bootstrap(
                table["inner_selected"] - table["four_bands"]
            ),
        ),
        confirmation_points=paired_block_bootstrap(matrices),
        note="Descriptive 95% percentile intervals, 10,000 resamples of nine "
        "geographic groups or one-degree blocks. They do not estimate map accuracy "
        "for the whole island.",
    )
