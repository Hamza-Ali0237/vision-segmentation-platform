import csv
import json

import numpy as np
import torch

from evaluate import dice_iou, evaluate
from src.data.splits import make_splits, save_splits
from src.scripts.protocols import build_model
from tests.synthetic import write_dataset


def test_dice_iou_known_values():
    pred = np.array([1, 1, 0, 0], dtype=bool)
    true = np.array([1, 0, 1, 0], dtype=bool)
    assert dice_iou(pred, true) == (0.5, 1 / 3)
    assert dice_iou(true, true) == (1.0, 1.0)
    assert dice_iou(np.zeros(4, bool), np.zeros(4, bool)) == (1.0, 1.0)


def test_evaluate_writes_outputs(tmp_path, config):
    images, masks, metadata = write_dataset(tmp_path / "data")
    splits = tmp_path / "splits.json"
    save_splits(make_splits(images, masks, metadata, seed=42), splits)

    torch.manual_seed(0)
    checkpoint = tmp_path / "best_segnet.pth"
    torch.save({"epoch": 3, "arch": "segnet", "config": config,
                "model_state_dict": build_model("segnet", config).state_dict()}, checkpoint)

    out = tmp_path / "eval"
    evaluate(checkpoint, images, masks, splits, out, device="cpu", n_resamples=200)

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["n_test_images"] == len(metrics["per_image"]) == 4
    for key in ("dice", "iou"):
        low, high = metrics[f"{key}_ci95"]
        assert 0 <= low <= metrics[f"{key}_mean"] <= high <= 1
    with open(out / "per_image_metrics.csv") as f:
        assert len(list(csv.DictReader(f))) == 4
    for label in ("best", "median", "worst"):
        assert (out / f"overlay_{label}.png").exists()
