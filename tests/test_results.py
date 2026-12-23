"""The published tables must agree with each other and with the README."""

import json
import statistics

import pytest

from oilpalm.config import RESULTS, ROOT
from oilpalm.io import read_csv, read_json
from oilpalm.metrics import scores


def test_summary_follows_from_group_confusion_matrices():
    rows = read_csv(RESULTS / "group_metrics.csv")
    for entry in read_csv(RESULTS / "summary.csv"):
        seeds = {}
        for r in rows:
            if r["condition"] == entry["condition"]:
                value = scores(json.loads(r["confusion"]))["miou"]
                seeds.setdefault(r["seed"], []).append(value)
        assert len(seeds) == 3 and all(len(v) == 9 for v in seeds.values())
        means = [statistics.mean(v) for v in seeds.values()]
        assert float(entry["miou_mean"]) == pytest.approx(statistics.mean(means))
        assert float(entry["miou_sd"]) == pytest.approx(statistics.stdev(means))


def test_confirmation_summary_matches_point_predictions():
    rows = read_csv(RESULTS / "confirmation_predictions.csv")
    for condition, summary in read_json(RESULTS / "confirmation_summary.json").items():
        subset = [r for r in rows if r["condition"] == condition]
        correct = sum(r["target"] == r["predicted"] for r in subset)
        assert len(subset) == 120
        assert summary["accuracy"] == pytest.approx(correct / 120)


def test_readme_reports_current_results():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for entry in read_csv(RESULTS / "summary.csv"):
        for key in ("miou_mean", "miou_sd"):
            if float(entry[key]):
                assert f"{float(entry[key]):.4f}".replace(".", ",") in text
