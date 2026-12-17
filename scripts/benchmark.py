"""Run from the repository root: python -m scripts.benchmark"""

import csv
import json
import platform
import sys
from dataclasses import asdict, replace
from statistics import mean

import cv2 as cv
import numpy as np

from inklab.data import ROOT, records, sample
from inklab.metrics import evaluate
from inklab.pipeline import Settings, process

OUT = ROOT / "experiments"
CONFIGS = {
    "Default": {},
    "Raw + global": dict(
        denoise="none", illumination=False, clip=0, threshold="global", deskew="none"
    ),
    "Gaussian 3": dict(denoise="gaussian"),
    "Bilateral 3": dict(denoise="bilateral"),
    "Median 5": dict(kernel=5),
    "No filter": dict(denoise="none"),
    "Global 150": dict(threshold="global"),
    "Otsu": dict(threshold="otsu"),
    "Local C=12": dict(offset=12),
    "Local C=32": dict(offset=32),
    "Close 19": dict(join=19),
    "Close 65": dict(join=65),
    "Opening 3": dict(opening=3),
    "Hough": dict(deskew="hough"),
    "No correction": dict(illumination=False),
}


def summarize(rows):
    metrics = (
        "precision",
        "recall",
        "f1",
        "ink_f1",
        "psnr",
        "ssim",
        "mse",
        "angle_error",
        "ms",
    )
    return dict(n=len(rows), **{k: round(mean(r[k] for r in rows), 5) for k in metrics})


def main():
    rows = []
    entries = [e for e in records() if e["split"] == "test"]
    process(sample(records()[0]))  # warm up OpenCV
    for entry in entries:
        image = sample(entry)
        for label, diff in CONFIGS.items():
            result = process(image, replace(Settings(), **diff))
            scores = evaluate(entry, *result)
            rows.append(
                dict(
                    sample=entry["id"],
                    condition=entry["condition"],
                    config=label,
                    lines=result[1]["lines"],
                    ms=result[1]["ms"],
                    **scores,
                )
            )
        print(entry["id"], flush=True)
    with (OUT / "measurements.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    default = [r for r in rows if r["config"] == "Default"]
    summary = dict(
        environment=dict(
            python=sys.version.split()[0],
            opencv=cv.__version__,
            numpy=np.__version__,
            system=platform.system(),
            machine=platform.machine(),
        ),
        defaults=asdict(Settings()),
        changes=CONFIGS,
        configs={k: summarize([r for r in rows if r["config"] == k]) for k in CONFIGS},
        conditions={
            k: summarize([r for r in default if r["condition"] == k])
            for k in ("shadow", "blur", "noise", "faint")
        },
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
