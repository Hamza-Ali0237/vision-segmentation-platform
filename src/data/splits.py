"""
Build a fixed train/val/test split (about 80/10/10) and save it to JSON.

Stratified by source hospital and TB label, grouped by patient id, both read
from MetaData.csv. The dataset has one image per id.

Usage:
    python -m src.data.splits --images-dir <dir> --masks-dir <dir> \
        --metadata MetaData.csv --out outputs/splits.json
"""

import argparse
import csv
import json
import os
from pathlib import Path

from sklearn.model_selection import train_test_split

PARTS = ("train", "val", "test")


def make_splits(images_dir: str, masks_dir: str, metadata_csv: str, seed: int) -> dict:
    files = sorted(set(os.listdir(images_dir)) & set(os.listdir(masks_dir)))
    with open(metadata_csv, newline="", encoding="utf-8-sig") as f:
        meta = {row["id"]: row for row in csv.DictReader(f)}

    group_of = {name: os.path.splitext(name)[0] for name in files}
    missing = [g for g in group_of.values() if g not in meta]
    if missing:
        raise ValueError(f"{len(missing)} images have no metadata row, e.g. {missing[:5]}")
    stratum = {g: f"{meta[g]['county']}_{meta[g]['ptb']}" for g in group_of.values()}

    def cut(groups, test_size):
        return train_test_split(
            groups,
            test_size=test_size,
            random_state=seed,
            stratify=[stratum[g] for g in groups],
        )

    # split patient ids, not files, so one id never lands in two parts
    train, rest = cut(sorted(stratum), 0.2)
    val, test = cut(rest, 0.5)

    splits = {"seed": seed}
    for part, groups in zip(PARTS, (train, val, test)):
        chosen = set(groups)
        splits[part] = [name for name in files if group_of[name] in chosen]
    return splits


def save_splits(splits: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f, indent=2)
        f.write("\n")


def load_splits(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Create it with: python -m src.data.splits")
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Write the train/val/test split")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--out", default="outputs/splits.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if os.path.exists(args.out):
        print(f"{args.out} already exists, keeping it")
        return
    splits = make_splits(args.images_dir, args.masks_dir, args.metadata, args.seed)
    save_splits(splits, args.out)
    print(f"{args.out}: " + ", ".join(f"{p}={len(splits[p])}" for p in PARTS))


if __name__ == "__main__":
    main()
