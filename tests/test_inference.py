import numpy as np
import pytest

pytest.importorskip("onnxruntime")
import rasterio

from oilpalm.config import ROOT, THRESHOLD
from oilpalm.inference import predict_geotiff, predict_patches

EXAMPLES = ROOT / "web" / "public" / "examples"


def test_released_model_reproduces_stored_prediction(tmp_path):
    source = EXAMPLES / "referensi.tif"
    probability, classes = predict_geotiff(source, tmp_path / "output")
    expected = np.fromfile(EXAMPLES / "referensi.probability.f32", "<f4")
    with rasterio.open(source) as a, rasterio.open(probability) as b:
        assert (a.crs, a.transform) == (b.crs, b.transform)
        values = b.read(1).ravel()
    valid = np.isfinite(expected)
    np.testing.assert_allclose(values[valid], expected[valid], atol=1e-4)
    with rasterio.open(classes) as c:
        labels = c.read(1).ravel()
    np.testing.assert_array_equal(labels[valid], values[valid] >= THRESHOLD)
    with pytest.raises(FileExistsError):
        predict_geotiff(source, tmp_path / "output")


def test_wrong_band_count_is_rejected(tmp_path):
    path = tmp_path / "rgb.tif"
    profile = dict(driver="GTiff", width=4, height=4, count=3, dtype="float32")
    transform = rasterio.transform.from_origin(500000, 100000, 10, 10)
    with rasterio.open(path, "w", crs="EPSG:32647", transform=transform, **profile):
        pass
    with pytest.raises(ValueError, match="bands"):
        predict_geotiff(path, tmp_path / "output")


def test_predictions_do_not_depend_on_unobserved_values():
    observed = np.ones((129, 131), bool)
    observed[0, 0] = False
    image = np.random.default_rng(1).random((3, 129, 131)).astype(np.float32)
    norm = dict(mean=[0.0] * 3, std=[1.0] * 3)
    image[:, 0, 0] = np.nan
    result = predict_patches(lambda batch: batch[:, 0], image, observed, norm)
    assert result.shape == observed.shape and result[0, 0] == 0
    np.testing.assert_array_equal(result[observed], image[0][observed])
    with pytest.raises(ValueError):
        predict_patches(lambda batch: batch[:, 0], image, observed.astype(int), norm)
