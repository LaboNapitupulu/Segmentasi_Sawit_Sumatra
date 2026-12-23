"""Download model inputs from Google Earth Engine.

Requires an Earth Engine account and a prior ``earthengine authenticate``.
"""

import argparse
import os

from oilpalm.acquisition import download_confirmation, download_grids, initialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project",
        default=os.environ.get("EARTHENGINE_PROJECT"),
        help="Google Cloud project; defaults to $EARTHENGINE_PROJECT",
    )
    args = parser.parse_args()
    if not args.project:
        parser.error("--project or EARTHENGINE_PROJECT is required")
    ee = initialize(args.project)
    download_grids(ee)
    download_confirmation(ee)


if __name__ == "__main__":
    main()
