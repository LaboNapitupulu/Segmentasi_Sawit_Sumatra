"""Recompute the published result tables from saved models.

By default the tables in ``results/`` are compared with the new values and left
untouched. Pass ``--write`` to replace them.
"""

import argparse
import math

from oilpalm.config import RESULTS, load_experiment
from oilpalm.dataset import load_cohort
from oilpalm.evaluation import (
    confirmation,
    confirmation_summary,
    inner_class_errors,
    outer_evaluation,
    summarize,
    uncertainty,
)
from oilpalm.io import read_csv, read_json, write_csv, write_json
from oilpalm.training import load_selection


def compute():
    experiment = load_experiment()
    cohort = load_cohort()
    selection = load_selection(experiment["folds"])
    groups, grids = outer_evaluation(cohort, experiment, selection)
    per_seed, summary = summarize(groups, experiment["seeds"])
    points = confirmation(experiment["seeds"])
    return {
        "summary.csv": summary,
        "per_seed.csv": per_seed,
        "group_metrics.csv": groups,
        "grid_metrics.csv": grids,
        "class_errors.csv": inner_class_errors(cohort, experiment),
        "confirmation_predictions.csv": points,
        "confirmation_summary.json": confirmation_summary(points),
        "uncertainty.json": uncertainty(groups, points),
        "selection.json": selection,
    }


def same(a, b, tolerance):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, tolerance) for x, y in zip(a, b))
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=tolerance)
    except (TypeError, ValueError):
        return str(a) == str(b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    different = []
    for name, value in compute().items():
        path = RESULTS / name
        table = path.suffix == ".csv"
        if args.write:
            (write_csv if table else write_json)(path, value)
            continue
        matches = same(value, (read_csv if table else read_json)(path), args.tolerance)
        print("match" if matches else "DIFFERENT", name)
        if not matches:
            different.append(name)
    if different:
        raise SystemExit(f"Results differ: {', '.join(different)}")


if __name__ == "__main__":
    main()
