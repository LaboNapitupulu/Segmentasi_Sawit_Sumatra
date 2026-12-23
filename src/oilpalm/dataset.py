"""Cohort loading, training-only normalization and padding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CONDITIONS, DATA, FOUR_BAND_INDEX, GRIDS, IGNORE, PATCH_SIZE
from .io import read_csv


@dataclass
class Cohort:
    """Grid metadata and arrays; both band sets share targets and masks."""

    rows: list
    grids: dict  # condition -> grid id -> (image, target)
    observed: dict
    original_class: dict


def load_grid_table():
    rows = read_csv(DATA / "grids.csv")
    for row in rows:
        row["grid_id"] = int(row["grid_id"])
        row["primary_eligible"] = row["primary_eligible"] == "True"
    return rows


def load_cohort():
    rows = load_grid_table()
    grids = {condition: {} for condition in CONDITIONS}
    observed, original_class = {}, {}
    for row in rows:
        gid = row["grid_id"]
        path = GRIDS / f"grid_{gid:02d}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run scripts/download_data.py")
        with np.load(path) as sample:
            image, target = sample["image"], sample["target"]
            observed[gid] = sample["observed"]
            original_class[gid] = sample["original_class"]
        grids["ten_bands"][gid] = image, target
        grids["four_bands"][gid] = image[list(FOUR_BAND_INDEX)].copy(), target
    return Cohort(rows, grids, observed, original_class)


def grid_ids(rows, groups, primary=False):
    return sorted(
        r["grid_id"]
        for r in rows
        if r["group_id"] in groups and (not primary or r["primary_eligible"])
    )


def normalization(grids, ids):
    """Per-band mean/std and class weight from valid pixels of the given grids."""
    if not ids:
        raise ValueError("At least one training grid is required")
    channels = grids[ids[0]][0].shape[0]
    sums = np.zeros(channels, np.float64)
    squares = np.zeros(channels, np.float64)
    counts = np.zeros(2, np.int64)
    total = 0
    for gid in sorted(ids):
        image, target = grids[gid]
        if image.shape[0] != channels or image.shape[1:] != target.shape:
            raise ValueError("Inconsistent image and target shapes")
        valid = target != IGNORE
        values = image[:, valid].astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Training pixels must be finite")
        sums += values.sum(axis=1)
        squares += (values * values).sum(axis=1)
        counts += np.bincount(target[valid], minlength=2)
        total += values.shape[1]
    if not total or not np.all(counts > 0):
        raise ValueError("Both classes are required for training")
    mean = sums / total
    std = np.sqrt(np.maximum(squares / total - mean * mean, 0))
    if np.any(std <= 0):
        raise ValueError("Constant training band")
    return dict(
        training_grid_ids=sorted(ids),
        training_valid_pixels=total,
        mean=mean.tolist(),
        std=std.tolist(),
        class_counts=counts.tolist(),
        positive_weight=float(counts[0] / counts[1]),
    )


def fill_unobserved(image, observed, norm):
    """Replace unobserved pixels by the training mean, i.e. zero once normalized."""
    mean = np.asarray(norm["mean"], np.float32)[:, None, None]
    return np.where(observed[None], image, mean).astype(np.float32)


def pad_image(image, size=PATCH_SIZE):
    height, width = image.shape[1:]
    return np.pad(
        image, ((0, 0), (0, -height % size), (0, -width % size)), mode="reflect"
    )


def pad_target(target, size=PATCH_SIZE):
    height, width = target.shape
    return np.pad(
        target, ((0, -height % size), (0, -width % size)), constant_values=IGNORE
    )
