"""Segment a ten-band Sentinel-2 GeoTIFF with the released ONNX ensemble."""

import argparse
from pathlib import Path

from oilpalm.inference import predict_geotiff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="10 m UTM GeoTIFF, ten bands")
    parser.add_argument("output_prefix", type=Path)
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="1 for surface reflectance, 0.0001 for integer digital numbers",
    )
    args = parser.parse_args()
    for path in predict_geotiff(args.input, args.output_prefix, args.scale):
        print(path)


if __name__ == "__main__":
    main()
