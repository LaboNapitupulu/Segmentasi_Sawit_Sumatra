"""Nested geographic cross-validation with resumable fits."""

from __future__ import annotations

import os
import random
import statistics
import time
from datetime import datetime, timezone

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ARTIFACTS, CONDITIONS, IGNORE
from .dataset import fill_unobserved, grid_ids, normalization
from .inference import predict_patches, torch_forward
from .io import read_json, write_json
from .losses import bce_dice_loss
from .metrics import evaluate_groups
from .model import UNet, load_checkpoint
from .patches import PatchDataset


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def fit_directory(condition, outer=None, inner=None, seed=None):
    """Outer fold, inner fold within it, or full-data refit when outer is None."""
    if outer is None:
        return ARTIFACTS / "refit" / condition / f"seed_{seed}"
    leaf = f"inner_{inner}" if inner else f"seed_{seed}"
    return ARTIFACTS / f"outer_{outer:02d}" / condition / leaf


def fit(
    cohort,
    condition,
    settings,
    directory,
    train_groups,
    seed,
    validation_groups=(),
    epochs=None,
):
    """Train one model; early stopping applies when validation groups are given."""
    receipt = directory / "fit.json"
    if receipt.is_file():
        return read_json(receipt)
    if bool(validation_groups) == bool(epochs):
        raise ValueError("Pass either validation groups or a fixed epoch count")
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grids = cohort.grids[condition]
    ids = grid_ids(cohort.rows, train_groups)
    norm = normalization(grids, ids)
    inputs = {
        g: (fill_unobserved(grids[g][0], cohort.observed[g], norm), grids[g][1])
        for g in ids
    }
    loader = DataLoader(
        PatchDataset(inputs, norm),
        batch_size=settings["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = UNet(len(norm["mean"]), settings["base_channels"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    weight = torch.tensor(norm["positive_weight"], dtype=torch.float32, device=device)
    write_json(directory / "normalization.json", norm)
    history, best, best_epoch, waiting = [], -float("inf"), 0, 0
    start = time.monotonic()

    def checkpoint(epoch):
        torch.save(
            dict(
                state_dict=model.state_dict(),
                epoch=epoch,
                channels=len(norm["mean"]),
                condition=condition,
            ),
            directory / "model.pt",
        )

    for epoch in range(1, (epochs or settings["max_epochs"]) + 1):
        model.train()
        total, pixels = 0.0, 0
        for image, target in loader:
            image, target = image.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = bce_dice_loss(model(image), target, weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            count = int((target != IGNORE).sum())
            total += float(loss.detach()) * count
            pixels += count
        entry = dict(epoch=epoch, train_loss=total / pixels)
        if validation_groups:
            predictions = predict_grids(
                model, cohort, condition, norm, validation_groups, device
            )
            score = evaluate_groups(predictions, grids, cohort.rows, validation_groups)[
                "miou"
            ]
            entry["validation_miou"] = score
            if score > best + settings["minimum_improvement"]:
                best, best_epoch, waiting = score, epoch, 0
                checkpoint(epoch)
            else:
                waiting += 1
        history.append(entry)
        print(directory.relative_to(ARTIFACTS).as_posix(), entry, flush=True)
        if validation_groups and waiting >= settings["patience"]:
            break
    if epochs:
        best_epoch = epochs
        checkpoint(epochs)
    write_json(directory / "history.json", history)
    record = dict(
        condition=condition,
        seed=seed,
        training_groups=list(train_groups),
        validation_groups=list(validation_groups),
        best_epoch=best_epoch,
        epochs_completed=len(history),
        validation_miou=best if validation_groups else None,
        parameter_count=sum(p.numel() for p in model.parameters()),
        training_seconds=time.monotonic() - start,
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
    write_json(receipt, record)
    return record


def predict_grids(model, cohort, condition, norm, groups, device):
    """Probability maps for the primary grids of the given groups."""
    forward = torch_forward(model, device)
    return {
        g: predict_patches(
            forward, cohort.grids[condition][g][0], cohort.observed[g], norm
        )
        for g in grid_ids(cohort.rows, groups, primary=True)
    }


def fold_predictions(cohort, condition, directory, groups):
    """Cached probability maps of a saved fit."""
    cache = directory / "predictions"
    ids = grid_ids(cohort.rows, groups, primary=True)
    paths = {g: cache / f"grid_{g:02d}.npz" for g in ids}
    if not all(p.is_file() for p in paths.values()):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        seed_everything(42)
        model = load_checkpoint(directory / "model.pt", device)
        norm = read_json(directory / "normalization.json")
        predictions = predict_grids(model, cohort, condition, norm, groups, device)
        cache.mkdir(exist_ok=True)
        for g, probability in predictions.items():
            np.savez_compressed(paths[g], probability=probability)
    result = {}
    for g, path in paths.items():
        with np.load(path) as saved:
            result[g] = saved["probability"]
    return result


def select(folds, read_fit, tolerance=1e-6):
    """Choose the band set and shared epochs from inner validation only.

    Both conditions train for the median of the pooled best epochs, so the final
    comparison does not mix band effects with training length. Ties prefer the
    smaller four-band input.
    """

    def choose(scores, epochs):
        best = max(scores.values())
        return dict(
            scores=scores,
            selected=next(c for c in CONDITIONS if scores[c] >= best - tolerance),
            best_epochs=epochs,
            shared_epochs=max(1, int(statistics.median(epochs))),
        )

    outer, every_score, every_epoch = [], {c: [] for c in CONDITIONS}, []
    for fold in folds:
        epochs, scores = [], {}
        for condition in CONDITIONS:
            fits = [
                read_fit(fold["outer_fold"], condition, inner["inner_fold"])
                for inner in fold["inner_folds"]
            ]
            scores[condition] = statistics.mean(f["validation_miou"] for f in fits)
            epochs += [f["best_epoch"] for f in fits]
            every_score[condition] += [f["validation_miou"] for f in fits]
        outer.append(dict(outer_fold=fold["outer_fold"], **choose(scores, epochs)))
        every_epoch += epochs
    pooled = {c: statistics.mean(v) for c, v in every_score.items()}
    return dict(outer=outer, full_data=choose(pooled, every_epoch))


def run_experiment(cohort, experiment):
    """Inner fits, locked selection, outer fits and full-data refits (36 models)."""
    settings, folds = experiment["training"], experiment["folds"]
    for fold in folds:
        for condition in CONDITIONS:
            for inner in fold["inner_folds"]:
                fit(
                    cohort,
                    condition,
                    settings,
                    fit_directory(condition, fold["outer_fold"], inner["inner_fold"]),
                    inner["training_groups"],
                    experiment["inner_seed"],
                    validation_groups=inner["validation_groups"],
                )
    selection = load_selection(folds)
    write_json(ARTIFACTS / "selection.json", selection)
    epochs = {s["outer_fold"]: s["shared_epochs"] for s in selection["outer"]}
    for condition in CONDITIONS:
        for seed in experiment["seeds"]:
            for fold in folds:
                outer = fold["outer_fold"]
                fit(
                    cohort,
                    condition,
                    settings,
                    fit_directory(condition, outer, seed=seed),
                    fold["outer_training_groups"],
                    seed,
                    epochs=epochs[outer],
                )
            fit(
                cohort,
                condition,
                settings,
                fit_directory(condition, seed=seed),
                sorted({r["group_id"] for r in cohort.rows}),
                seed,
                epochs=selection["full_data"]["shared_epochs"],
            )
    return selection


def load_selection(folds):
    return select(folds, lambda o, c, i: read_json(fit_directory(c, o, i) / "fit.json"))
