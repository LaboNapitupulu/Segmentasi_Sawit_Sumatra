"""Download the registered Sentinel-2 inputs from Google Earth Engine."""

from __future__ import annotations

import io
import urllib.request

import numpy as np
from pyproj import CRS, Transformer

from .config import (
    BANDS,
    DATA,
    GRIDS,
    MASKS,
    NATIVE_10M_BANDS,
    NODATA,
    POINTS,
    RESAMPLED_BANDS,
)
from .dataset import load_grid_table
from .io import read_csv

COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CONFIRMATION_DATES = "2019-07-01", "2020-01-01"
CLEAR_THRESHOLD = 0.6


def initialize(project):
    import ee

    ee.Initialize(project=project)
    return ee


def stack_bands(scene):
    """Ten bands in model order; 20 m bands are bilinearly resampled."""
    native = scene.select(list(NATIVE_10M_BANDS))
    resampled = scene.select(list(RESAMPLED_BANDS)).resample("bilinear")
    return native.addBands(resampled).select(list(BANDS))


def download(image, epsg, transform, size):
    url = image.getDownloadURL(
        dict(
            format="NPY",
            crs=f"EPSG:{epsg}",
            crs_transform=list(transform),
            dimensions=[size, size],
        )
    )
    with urllib.request.urlopen(url, timeout=180) as response:
        return np.load(io.BytesIO(response.read()), allow_pickle=False)


def split_bands(arrays):
    image = np.stack([arrays[b] for b in BANDS]).astype(np.float32)
    return image, np.isfinite(image).all(axis=0) & (image != NODATA).all(axis=0)


def download_grids(ee):
    """Fetch the exact scene of each grid and attach the published label masks."""
    GRIDS.mkdir(parents=True, exist_ok=True)
    for row in load_grid_table():
        name = f"grid_{row['grid_id']:02d}.npz"
        if (GRIDS / name).is_file():
            continue
        with np.load(MASKS / name) as saved:
            masks = {key: saved[key] for key in saved.files}
        scene = ee.Image(f"{COLLECTION}/{row['scene_id']}")
        image = stack_bands(scene).multiply(0.0001).toFloat().unmask(NODATA, False)
        epsg = CRS.from_wkt(str(masks["crs"])).to_epsg()
        arrays = download(
            image, epsg, masks["transform"].tolist()[:6], masks["target"].shape[0]
        )
        image, valid = split_bands(arrays)
        if not valid[masks["observed"]].all():
            raise RuntimeError(f"{name}: source pixels differ from the label mask")
        image[:, ~masks["observed"]] = 0
        np.savez_compressed(GRIDS / name, image=image, **masks)
        print("downloaded", name, flush=True)


def download_confirmation(ee):
    """Fetch cloud-masked median composites around the 2019 reference points."""
    POINTS.mkdir(parents=True, exist_ok=True)

    def clear(scene):
        image = stack_bands(scene)
        quality = scene.select("cs_cdf").gte(CLEAR_THRESHOLD)
        return image.updateMask(quality.And(image.mask().reduce(ee.Reducer.min())))

    for row in read_csv(DATA / "confirmation_points.csv"):
        path = POINTS / f"point_{int(row['point_id']):05d}.npz"
        if path.is_file():
            continue
        lon, lat = float(row["lon"]), float(row["lat"])
        epsg = (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1
        x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
        transform = [10, 0, x - 645, 0, -10, y + 645]
        scenes = (
            ee.ImageCollection(COLLECTION)
            .filterBounds(ee.Geometry.Point([lon, lat]))
            .filterDate(*CONFIRMATION_DATES)
            .linkCollection(ee.ImageCollection(CLOUD_SCORE), ["cs_cdf"])
            .map(clear)
        )
        image = scenes.median().multiply(0.0001).toFloat().unmask(NODATA, False)
        image, valid = split_bands(download(image, epsg, transform, 128))
        image[:, ~valid] = 0
        np.savez_compressed(
            path, image=image, observed=valid, transform=transform, epsg=epsg
        )
        print("downloaded", path.name, flush=True)
