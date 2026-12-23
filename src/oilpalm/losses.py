"""Masked binary segmentation loss."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .config import IGNORE


def soft_dice(logits, labels, smooth=1.0):
    """Dice loss averaged over both classes and all valid pixels in the batch."""
    palm = logits.sigmoid()
    probabilities = torch.stack((1 - palm, palm))
    targets = torch.stack((1 - labels, labels))
    intersection = (probabilities * targets).sum(dim=1)
    denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
    return 1 - ((2 * intersection + smooth) / (denominator + smooth)).mean()


def bce_dice_loss(logits, target, positive_weight):
    """Equal mix of class-weighted BCE and soft Dice, skipping ignored pixels."""
    if logits.shape != target.shape:
        raise ValueError("Logits and target differ in shape")
    valid = target != IGNORE
    values, labels = logits[valid], target[valid]
    if not values.numel():
        raise ValueError("The loss needs at least one valid pixel")
    if torch.any((labels != 0) & (labels != 1)):
        raise ValueError("Targets must be 0, 1 or the ignore value")
    labels = labels.to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(values, labels, pos_weight=positive_weight)
    return 0.5 * bce + 0.5 * soft_dice(values, labels)
