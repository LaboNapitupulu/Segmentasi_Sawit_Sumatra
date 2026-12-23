"""Patch sampling and augmentation for training."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import IGNORE, PATCH_SIZE
from .dataset import pad_image, pad_target


class PatchDataset(Dataset):
    """Non-overlapping patches with random rotation and horizontal flip."""

    def __init__(self, grids, norm, minimum_valid=64):
        size = PATCH_SIZE
        self.data = {g: (pad_image(x), pad_target(y)) for g, (x, y) in grids.items()}
        self.mean = np.asarray(norm["mean"], np.float32)[:, None, None]
        self.std = np.asarray(norm["std"], np.float32)[:, None, None]
        self.patches = [
            (gid, y, x)
            for gid, (_, target) in self.data.items()
            for y in range(0, target.shape[0], size)
            for x in range(0, target.shape[1], size)
            if (target[y : y + size, x : x + size] != IGNORE).sum() >= minimum_valid
        ]
        if not self.patches:
            raise ValueError("No patch has enough valid pixels")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        gid, y, x = self.patches[index]
        window = slice(y, y + PATCH_SIZE), slice(x, x + PATCH_SIZE)
        image, target = self.data[gid]
        image = (image[(slice(None), *window)] - self.mean) / self.std
        target = target[window].astype(np.int64)
        turns = np.random.randint(4)
        image, target = np.rot90(image, turns, (1, 2)), np.rot90(target, turns)
        if np.random.random() < 0.5:
            image, target = image[:, :, ::-1], target[:, ::-1]
        return torch.from_numpy(image.copy()), torch.from_numpy(target.copy())
