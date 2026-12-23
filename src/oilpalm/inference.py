"""Patch-wise inference for arrays and GeoTIFF files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import BANDS, NODATA, ONNX_MODEL, PATCH_SIZE, THRESHOLD
from .dataset import fill_unobserved, pad_image
from .io import read_json, sha256


def predict_patches(forward, image, observed, norm, batch_size=8):
    """Apply ``forward`` to normalized patches and stitch the probabilities.

    ``forward`` maps a float32 array (batch, band, 128, 128) to probabilities.
    Only the source mask is used, never the labels.
    """
    if image.shape[1:] != observed.shape or observed.dtype != np.bool_:
        raise ValueError("A boolean mask matching the image is required")
    if image.shape[0] != len(norm["mean"]):
        raise ValueError(f"Expected {len(norm['mean'])} bands, got {image.shape[0]}")
    if not observed.any() or not np.isfinite(image[:, observed]).all():
        raise ValueError("Observed pixels must exist and be finite")
    mean = np.asarray(norm["mean"], np.float32)[:, None, None]
    std = np.asarray(norm["std"], np.float32)[:, None, None]
    prepared = (pad_image(fill_unobserved(image, observed, norm)) - mean) / std
    height, width = prepared.shape[1:]
    size = PATCH_SIZE
    corners = [(y, x) for y in range(0, height, size) for x in range(0, width, size)]
    result = np.empty((height, width), np.float32)
    for start in range(0, len(corners), batch_size):
        batch = corners[start : start + batch_size]
        stacked = np.stack([prepared[:, y : y + size, x : x + size] for y, x in batch])
        for part, (y, x) in zip(forward(stacked.astype(np.float32)), batch):
            result[y : y + size, x : x + size] = part
    result = result[: observed.shape[0], : observed.shape[1]]
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise RuntimeError("The model returned invalid probabilities")
    return result


def torch_forward(model, device, sigmoid=True):
    """Wrap a PyTorch model for :func:`predict_patches`."""
    import torch

    model.eval()

    def forward(batch):
        with torch.inference_mode():
            output = model(torch.from_numpy(batch).to(device))
            return (output.sigmoid() if sigmoid else output).cpu().numpy()

    return forward


def onnx_forward(path=ONNX_MODEL, expected_sha256=None):
    """Wrap the released ONNX ensemble, which takes one patch at a time."""
    import onnxruntime

    if expected_sha256 and sha256(path) != expected_sha256:
        raise RuntimeError(f"Checksum mismatch: {path}")
    session = onnxruntime.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    name = session.get_inputs()[0].name

    def forward(batch):
        return np.concatenate([session.run(None, {name: p[None]})[0] for p in batch])

    return forward


def predict_geotiff(source, output_prefix, scale=1.0, model=ONNX_MODEL):
    """Write ``<prefix>_probability.tif`` and ``<prefix>_classes.tif``."""
    import rasterio

    model, prefix = Path(model), Path(output_prefix)
    metadata = read_json(model.with_name("metadata.json"))
    outputs = [
        prefix.with_name(f"{prefix.name}_{kind}.tif")
        for kind in ("probability", "classes")
    ]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Output already exists; choose another prefix")
    with rasterio.open(source) as raster:
        t = raster.transform
        if raster.count != len(BANDS):
            raise ValueError(f"Expected bands in this order: {', '.join(BANDS)}")
        if raster.crs is None or not raster.crs.is_projected:
            raise ValueError("A projected coordinate system in metres is required")
        north_up = t.b == t.d == 0 and np.isclose(t.a, 10) and np.isclose(t.e, -10)
        if not north_up or not np.isclose(raster.crs.linear_units_factor[1], 1):
            raise ValueError("A north-up 10 m grid is required")
        image = raster.read().astype(np.float32) * np.float32(scale)
        observed = (raster.read_masks() > 0).all(axis=0)
        observed &= np.isfinite(image).all(axis=0)
        profile = raster.profile.copy()
    if observed.any() and image[:, observed].max() > 3:
        raise ValueError("Values exceed reflectance range; use --scale 0.0001 for DN")
    forward = onnx_forward(model, metadata["onnx_sha256"])
    probability = predict_patches(forward, image, observed, metadata)
    layers = (
        (np.where(observed, probability, NODATA), "float32", NODATA),
        (np.where(observed, probability >= THRESHOLD, 255), "uint8", 255),
    )
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for path, (values, dtype, nodata) in zip(outputs, layers):
        profile.update(
            driver="GTiff",
            count=1,
            dtype=dtype,
            nodata=nodata,
            compress="deflate",
            predictor=1,
        )
        with rasterio.open(path, "w", **profile) as target:
            target.write(values.astype(dtype), 1)
    return outputs
