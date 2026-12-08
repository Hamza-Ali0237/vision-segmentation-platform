"""
Score one checkpoint on the test part of a split file.

Usage:
    python evaluate.py --checkpoint outputs/models/best_unet.pth \
        --images-dir <images> --masks-dir <masks> \
        --splits outputs/splits.json --out-dir outputs/eval/unet

Dice and IoU are computed per image on the lung class, at the model input
size, with a 0.5 threshold. Confidence intervals are percentile bootstrap
over test images.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.augmentation import get_transforms
from src.data.dataset_class import SegmentationDataset
from src.data.splits import load_splits
from src.scripts.protocols import load_checkpoint, resolve_device
from src.scripts.visualize import overlay

THRESHOLD = 0.5


def dice_iou(pred: np.ndarray, true: np.ndarray):
    overlap = np.logical_and(pred, true).sum()
    total = pred.sum() + true.sum()
    if total == 0:   # nothing to find and nothing predicted
        return 1.0, 1.0
    return float(2 * overlap / total), float(overlap / (total - overlap))


def bootstrap_ci(values, n_resamples: int, seed: int):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    means = values[rng.integers(0, len(values), (n_resamples, len(values)))].mean(axis=1)
    return [float(q) for q in np.percentile(means, [2.5, 97.5])]


def save_overlay(images_dir, name, true, pred, path):
    """Input, ground truth (green) and prediction (red) side by side."""
    size = (true.shape[1], true.shape[0])
    image = Image.open(Path(images_dir) / name).convert("RGB").resize(size)
    panels = [image, overlay(image, true, color=(0, 255, 0)), overlay(image, pred)]
    canvas = Image.new("RGB", (size[0] * 3, size[1]))
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * size[0], 0))
    canvas.save(path)


def evaluate(checkpoint, images_dir, masks_dir, splits_file, out_dir,
             device="auto", n_resamples=10000):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, state = load_checkpoint(checkpoint, torch.device("cpu"))
    device = resolve_device(device, state["arch"])
    model.to(device)

    config = state["config"]
    seed = config["project"]["seed"]
    files = load_splits(splits_file)["test"]
    transforms, normalize = get_transforms(config, is_train=False)
    dataset = SegmentationDataset(images_dir, masks_dir, files, transforms, normalize)

    rows, masks = [], {}
    with torch.no_grad():
        for name, (image, mask) in zip(files, dataset):
            probs = torch.sigmoid(model(image.unsqueeze(0).to(device)))
            pred = (probs[0, 0] > THRESHOLD).cpu().numpy()
            true = mask[0].numpy().astype(bool)
            dice, iou = dice_iou(pred, true)
            rows.append({
                "filename": name,
                "dice": dice,
                "iou": iou,
                "pred_fraction": float(pred.mean()),
                "true_fraction": float(true.mean()),
            })
            masks[name] = (true, pred)

    dice = [r["dice"] for r in rows]
    iou = [r["iou"] for r in rows]
    metrics = {
        "arch": state["arch"],
        "checkpoint_epoch": state["epoch"],
        "seed": seed,
        "threshold": THRESHOLD,
        "image_size": config["data"]["image_size"],
        "n_test_images": len(rows),
        "dice_mean": float(np.mean(dice)),
        "dice_ci95": bootstrap_ci(dice, n_resamples, seed),
        "iou_mean": float(np.mean(iou)),
        "iou_ci95": bootstrap_ci(iou, n_resamples, seed),
        "bootstrap_resamples": n_resamples,
        "torch_version": torch.__version__,
        "per_image": rows,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    with open(out_dir / "per_image_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(rows, key=lambda r: r["dice"])
    cases = {"worst": ranked[0], "median": ranked[len(ranked) // 2], "best": ranked[-1]}
    for label, row in cases.items():
        name = row["filename"]
        save_overlay(images_dir, name, *masks[name], out_dir / f"overlay_{label}.png")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on the test split")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--splits", default="outputs/splits.json")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()

    m = evaluate(args.checkpoint, args.images_dir, args.masks_dir, args.splits,
                 args.out_dir, args.device, args.bootstrap)
    print(f"{m['arch']}: {m['n_test_images']} test images, "
          f"dice {m['dice_mean']:.4f} {m['dice_ci95']}, iou {m['iou_mean']:.4f} {m['iou_ci95']}")


if __name__ == "__main__":
    main()
