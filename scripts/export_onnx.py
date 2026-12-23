"""Export the refit ten-band ensemble to ONNX and check numerical parity."""

import argparse
from pathlib import Path

import numpy as np
import torch

from oilpalm.config import BANDS, ONNX_MODEL, PATCH_SIZE, THRESHOLD, load_experiment
from oilpalm.evaluation import load_ensemble
from oilpalm.inference import onnx_forward, torch_forward
from oilpalm.io import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ONNX_MODEL)
    args = parser.parse_args()
    device = torch.device("cpu")
    ensemble, norm = load_ensemble("ten_bands", load_experiment()["seeds"], device)
    shape = 1, len(BANDS), PATCH_SIZE, PATCH_SIZE
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        ensemble,
        torch.zeros(shape),
        str(args.output),
        opset_version=17,
        input_names=["reflectance_normalized"],
        output_names=["probability"],
        dynamo=False,
    )
    sample = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    expected = torch_forward(ensemble, device, sigmoid=False)(sample)
    difference = float(np.abs(onnx_forward(args.output)(sample) - expected).max())
    if difference > 1e-5:
        raise SystemExit(f"ONNX output differs by {difference:.2e}")
    path = args.output.with_name("metadata.json")
    metadata = read_json(path) if path.is_file() else {}
    metadata.update(
        bands=list(BANDS),
        mean=norm["mean"],
        std=norm["std"],
        threshold=THRESHOLD,
        patch_size=PATCH_SIZE,
        onnx_sha256=sha256(args.output),
    )
    write_json(path, metadata)
    print(f"{args.output}: maximum difference {difference:.2e}")


if __name__ == "__main__":
    main()
