"""Collect held-out scores for the example regions from the result tables."""

import csv
import json
import statistics
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
RESULTS = WEB.parent / "results" / "grid_metrics.csv"
METRICS = ("accuracy", "miou", "iou_palm", "iou_nonpalm", "precision", "recall", "f1")
NO_SCORE = (
    "Grid ini tidak termasuk 11 grid evaluasi geografis utama. "
    "Belum tersedia akurasi uji untuk lokasi ini."
)
REFERENCE = (
    "Cuplikan referensi 2019 ini tidak memiliki evaluasi piksel lengkap. Akurasi 75% "
    "pada 120 titik adalah hasil kumpulan titik lintas lokasi, bukan akurasi cuplikan ini."
)


def region(example, rows):
    grid = example.get("grid_id")
    entry = dict(name=example["name"], grid_id=grid)
    seeds = [r for r in rows if r["grid_id"] == str(grid)]
    if not seeds:
        return dict(entry, status="unavailable", reason=NO_SCORE if grid else REFERENCE)
    seeds.sort(key=lambda r: int(r["seed"]))
    values = {m: [float(r[m]) for r in seeds] for m in METRICS}
    return dict(
        entry,
        status="available",
        reason=None,
        outer=int(seeds[0]["outer_fold"]),
        group=seeds[0]["group_id"],
        valid_pixels=int(seeds[0]["valid_pixels"]),
        metrics={
            m: dict(mean=statistics.mean(v), sd=statistics.stdev(v))
            for m, v in values.items()
        },
        seeds=[
            dict(
                seed=int(r["seed"]),
                **{m: float(r[m]) for m in METRICS},
                confusion=json.loads(r["confusion"]),
            )
            for r in seeds
        ],
    )


def main():
    with RESULTS.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["condition"] == "ten_bands"]
    path = WEB / "public" / "examples" / "manifest.json"
    examples = json.loads(path.read_text(encoding="utf-8"))
    result = dict(
        condition="ten_bands",
        protocol="held-out geographic test; mean and sample SD over 3 seeds",
        source="results/grid_metrics.csv",
        scope="Scores of held-out models, not of the refit model shown in the browser.",
        regions={e["id"]: region(e, rows) for e in examples},
    )
    text = json.dumps(result, indent=2, ensure_ascii=False)
    output = WEB / "public" / "evaluations.json"
    output.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
