"""Confusion-matrix metrics, geographic aggregation and bootstrap intervals."""

from __future__ import annotations

import numpy as np

from .config import IGNORE, THRESHOLD

METRICS = (
    "miou",
    "iou_palm",
    "iou_nonpalm",
    "precision",
    "recall",
    "f1",
    "accuracy",
)


def confusion(target, probability, threshold=THRESHOLD):
    """Rows are the reference (non-palm, palm); columns are the prediction."""
    valid = target != IGNORE
    index = 2 * target[valid].astype(np.int64) + (probability[valid] >= threshold)
    return np.bincount(index, minlength=4).reshape(2, 2)


def scores(matrix):
    """Metrics of one confusion matrix; undefined ratios are None."""
    tn, fp, fn, tp = np.asarray(matrix, dtype=np.float64).ravel()

    def ratio(a, b):
        return float(a / b) if b else None

    palm, nonpalm = ratio(tp, tp + fp + fn), ratio(tn, tn + fp + fn)
    defined = palm is not None and nonpalm is not None
    return dict(
        iou_palm=palm,
        iou_nonpalm=nonpalm,
        miou=(palm + nonpalm) / 2 if defined else None,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        accuracy=ratio(tp + tn, tn + fp + fn + tp),
        valid_pixels=int(np.sum(matrix)),
        confusion=np.asarray(matrix, dtype=np.int64).tolist(),
    )


def evaluate_groups(probabilities, grids, rows, groups):
    """Score primary grids and pool their pixels within each geographic group."""
    per_grid, pooled = {}, {}
    for row in rows:
        if row["primary_eligible"] and row["group_id"] in groups:
            gid = row["grid_id"]
            matrix = confusion(grids[gid][1], probabilities[gid])
            per_grid[gid] = dict(group_id=row["group_id"], **scores(matrix))
            pooled[row["group_id"]] = pooled.get(row["group_id"], 0) + matrix
    per_group = {group: scores(matrix) for group, matrix in pooled.items()}
    if not per_group or any(v["miou"] is None for v in per_group.values()):
        raise ValueError("Every evaluated group needs both classes")
    mean = float(np.mean([v["miou"] for v in per_group.values()]))
    return dict(per_grid=per_grid, per_group=per_group, miou=mean)


def class_errors(probability, original_class, target):
    """Error fraction per source land-cover class (1-2 palm, 3-15 non-palm)."""
    if not probability.shape == original_class.shape == target.shape:
        raise ValueError("Diagnostic arrays differ in shape")
    records = []
    for code in range(1, 16):
        mask = (original_class == code) & (target != IGNORE)
        pixels = int(mask.sum())
        if not pixels:
            continue
        positive = int((probability[mask] >= THRESHOLD).sum())
        errors = pixels - positive if code <= 2 else positive
        records.append(
            dict(
                class_id=code,
                pixels=pixels,
                errors=errors,
                error_type="false_negative" if code <= 2 else "false_positive",
            )
        )
    return records


def group_bootstrap(values, seed=91827, repetitions=10000):
    """Percentile interval of a mean, resampling geographic groups."""
    values = np.asarray(values, np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Finite group-level values are required")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(repetitions, len(values)))
    lower, upper = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return dict(estimate=float(values.mean()), lower=float(lower), upper=float(upper))


def paired_block_bootstrap(matrices, seed=45118, repetitions=10000):
    """Percentile intervals for two models, resampling shared spatial blocks."""
    four, ten = (np.asarray(matrices[c]) for c in ("four_bands", "ten_bands"))
    if four.shape != ten.shape or four.shape[1:] != (2, 2):
        raise ValueError("Matching block confusion matrices are required")
    rng = np.random.default_rng(seed)
    names = ("miou", "accuracy", "iou_palm", "f1")
    draws = {
        k: {m: [] for m in names} for k in ("four_bands", "ten_bands", "difference")
    }
    for _ in range(repetitions):
        index = rng.integers(0, len(four), len(four))
        a, b = scores(four[index].sum(axis=0)), scores(ten[index].sum(axis=0))
        for m in names:
            if a[m] is not None:
                draws["four_bands"][m].append(a[m])
            if b[m] is not None:
                draws["ten_bands"][m].append(b[m])
            if a[m] is not None and b[m] is not None:
                draws["difference"][m].append(b[m] - a[m])
    return {
        key: {
            m: dict(
                lower=float(np.quantile(values, 0.025)),
                upper=float(np.quantile(values, 0.975)),
            )
            for m, values in table.items()
        }
        for key, table in draws.items()
    }
