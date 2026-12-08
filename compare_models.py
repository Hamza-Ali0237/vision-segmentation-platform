"""
Paired comparison of two models scored on the same test images.

Usage:
    python compare_models.py --a outputs/eval/unet/per_image_metrics.csv \
        --b outputs/eval/segnet/per_image_metrics.csv --out outputs/comparison.json

Differences are B minus A, per image. The interval is a percentile bootstrap
over images.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import bootstrap_ci


def read_rows(path):
    with open(path, newline="") as f:
        return {row["filename"]: row for row in csv.DictReader(f)}


def compare(path_a, path_b, seed=42, n_resamples=10000):
    a, b = read_rows(path_a), read_rows(path_b)
    if a.keys() != b.keys():
        raise ValueError("the two files do not list the same test images")
    names = sorted(a)
    result = {"difference": "b minus a", "n_images": len(names),
              "seed": seed, "bootstrap_resamples": n_resamples}
    for metric in ("dice", "iou"):
        diff = [float(b[n][metric]) - float(a[n][metric]) for n in names]
        result[f"{metric}_diff_mean"] = float(np.mean(diff))
        result[f"{metric}_diff_ci95"] = bootstrap_ci(diff, n_resamples, seed)
        result[f"{metric}_b_higher"] = sum(d > 0 for d in diff)
    return result


def main():
    parser = argparse.ArgumentParser(description="Compare two per_image_metrics.csv files")
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--out", default="outputs/comparison.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = compare(args.a, args.b, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
