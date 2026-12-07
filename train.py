"""
Training entrypoint.

Usage:
    python train.py --arch unet \
                    --images-dir <images> --masks-dir <masks> \
                    --splits outputs/splits.json

The split file comes from `python -m src.data.splits`. The best checkpoint is
chosen by validation loss and is the one scored on the test set.
"""

import os
import sys
import argparse
import random
import shutil
import yaml
import torch
import mlflow
import numpy as np
from pathlib import Path
from contextlib import contextmanager

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent))

from src.data.loaders import get_loaders
from src.scripts.protocols import build_model, resolve_device, training_setup
from src.scripts.metrics import get_metrics
from src.scripts.train_logic import train_one_epoch
from src.scripts.validate import validate_one_epoch
from src.scripts.visualize import save_predictions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(state: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


# ---------------------------------------------------------------------------
# Core train function (also called by Optuna trials)
# ---------------------------------------------------------------------------

def run_training(
    config: dict,
    arch: str,
    images_dir: str,
    masks_dir: str,
    override: dict = None,
    mlflow_run=None,
    device: str = "auto",
    run_test: bool = True,
) -> float:
    override = override or {}
    set_seed(config["project"]["seed"])
    device = resolve_device(device, arch)

    cfg = yaml.safe_load(yaml.dump(config))
    for k, v in override.items():
        if k in cfg["training"]:
            cfg["training"][k] = v

    print(f"\n{'='*60}")
    print(f"  Architecture : {arch.upper()}")
    print(f"  Device       : {device}")
    print(f"  Batch size   : {cfg['training']['batch_size']}")
    print(f"  LR           : {cfg['training']['learning_rate']}")
    print(f"{'='*60}\n")

    train_loader, val_loader, test_loader = get_loaders(cfg, images_dir, masks_dir)

    model = build_model(arch, cfg).to(device)
    criterion, optimizer, scheduler = training_setup(model, cfg, override)
    metrics = get_metrics(cfg["model"]["num_classes"], device)

    model_dir  = cfg["paths"].get("model_dir",  "outputs/models")
    output_dir = cfg["paths"].get("output_dir", "outputs")
    ckpt_path  = os.path.join(model_dir, f"best_{arch}.pth")
    vis_dir    = os.path.join(output_dir, "visualisations", arch)

    own_run = mlflow_run is None
    if own_run:
        mlflow_cfg = config.get("mlflow", {})
        experiment_name = mlflow_cfg.get("experiment_name", "cxr-segmentation")
        mlflow.set_experiment(experiment_name)
        active_run = mlflow.start_run(run_name=f"{arch}-training")
    else:
        active_run = mlflow_run

    with active_run if own_run else _noop():
        mlflow.log_params({
            "arch":          arch,
            "epochs":        cfg["training"]["epochs"],
            "batch_size":    cfg["training"]["batch_size"],
            "lr":            cfg["training"]["learning_rate"],
            "weight_decay":  cfg["training"]["weight_decay"],
            "weight_bce":    cfg["training"].get("weight_bce", 1.0),
            "weight_dice":   cfg["training"].get("weight_dice", 1.0),
            "image_size":    cfg["data"]["image_size"],
            "augmentation":  cfg["augmentation"]["apply"],
            **override,
        })
        mlflow.log_dict(cfg, "config/config.yaml")

        best_val_loss = float("inf")
        patience_counter = 0
        early_stop_patience = cfg["training"].get("early_stopping_patience")  # None = off

        for epoch in range(1, cfg["training"]["epochs"] + 1):
            train_loss, train_metrics = train_one_epoch(
                model, train_loader, criterion, optimizer, metrics, device
            )
            val_loss, val_metrics = validate_one_epoch(
                model, val_loader, criterion, metrics, device
            )
            scheduler.step(val_loss)

            current_lr = optimizer.param_groups[0]["lr"]

            mlflow.log_metrics(
                {
                    "train_loss":    train_loss,
                    "val_loss":      val_loss,
                    "train_dice":    train_metrics.get("dice_score", 0),
                    "train_miou":    train_metrics.get("miou", 0),
                    "val_dice":      val_metrics.get("dice_score", 0),
                    "val_miou":      val_metrics.get("miou", 0),
                    "learning_rate": current_lr,
                },
                step=epoch,
            )

            print(
                f"Epoch [{epoch:3d}/{cfg['training']['epochs']}] "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"val_dice={val_metrics.get('dice_score', 0):.4f}  "
                f"val_miou={val_metrics.get('miou', 0):.4f}  "
                f"lr={current_lr:.2e}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                save_checkpoint(
                    {
                        "epoch":            epoch,
                        "arch":             arch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state":  optimizer.state_dict(),
                        "val_loss":         val_loss,
                        "val_metrics":      {k: float(v) for k, v in val_metrics.items()},
                        "config":           cfg,
                    },
                    ckpt_path,
                )
                mlflow.log_metric("best_val_loss", best_val_loss, step=epoch)
            else:
                patience_counter += 1
                if early_stop_patience and patience_counter >= early_stop_patience:
                    print(f"Early stopping triggered after {epoch} epochs.")
                    break

        if best_val_loss == float("inf"):
            raise RuntimeError("validation loss never improved, no checkpoint was saved")
        mlflow.log_artifact(ckpt_path, artifact_path="checkpoints")

        # everything below uses the best checkpoint, not the last epoch
        best = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(best["model_state_dict"])
        print(f"\nLoaded best checkpoint from epoch {best['epoch']}")

        vis_paths = save_predictions(model, val_loader, device, vis_dir, num_samples=8)
        for vp in vis_paths:
            mlflow.log_artifact(vp, artifact_path="visualisations")

        if run_test:
            test_loss, test_metrics = validate_one_epoch(
                model, test_loader, criterion, metrics, device
            )
            mlflow.log_metrics(
                {
                    "test_loss": test_loss,
                    "test_dice": test_metrics.get("dice_score", 0),
                    "test_miou": test_metrics.get("miou", 0),
                }
            )
            print(
                f"Test results: loss={test_loss:.4f}  "
                f"dice={test_metrics.get('dice_score', 0):.4f}  "
                f"miou={test_metrics.get('miou', 0):.4f}"
            )

    return best_val_loss


# ---------------------------------------------------------------------------
# Context manager shim
# ---------------------------------------------------------------------------

@contextmanager
def _noop():
    yield


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train UNet / SegNet on chest X-rays")
    parser.add_argument("--config",     default="training/configs/base.yaml")
    parser.add_argument("--arch",       default=None)   # no choices — avoids rejection of valid values
    parser.add_argument("--images-dir", default=None)
    parser.add_argument("--masks-dir",  default=None)
    parser.add_argument("--splits",     default=None, help="split file (default: paths.splits_file)")
    parser.add_argument("--device",     default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--epochs",     type=str, default=None)
    parser.add_argument("--batch-size", type=str, default=None)
    parser.add_argument("--lr",         type=str, default=None)

    # parse_known_args ignores unknown tokens like "train" and "serve"
    # that SageMaker appends when invoking the container entrypoint
    args, unknown = parser.parse_known_args()

    return args


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.epochs:
        config["training"]["epochs"] = int(args.epochs)
    if args.batch_size:
        config["training"]["batch_size"] = int(args.batch_size)
    if args.lr:
        config["training"]["learning_rate"] = float(args.lr)

    # arch resolution: CLI arg → SM_HP_ARCH env var → MODEL_ARCH env var → default "unet"
    arch = args.arch or os.environ.get("SM_HP_ARCH") or os.environ.get("MODEL_ARCH") or "unet"

    if args.splits:
        config["paths"]["splits_file"] = args.splits
    # set by SageMaker inside its training container
    config["paths"]["model_dir"] = os.environ.get("SM_MODEL_DIR", config["paths"]["model_dir"])

    data_root  = config["paths"]["data_dir"]
    images_dir = args.images_dir or os.environ.get("SM_CHANNEL_TRAINING",
                    os.path.join(data_root, "images"))
    masks_dir  = args.masks_dir  or os.path.join(
                    os.path.dirname(images_dir), "masks")

    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")

    archs = config["model"]["architectures"] if arch == "all" else [arch]

    for a in archs:
        run_training(config, a, images_dir, masks_dir, device=args.device)

    if os.path.exists("mlflow.db"):
        if os.path.exists("/opt/ml/output"):
            shutil.copy("mlflow.db", "/opt/ml/output/mlflow.db")
            print("MLflow DB copied to /opt/ml/output/mlflow.db")
        if os.path.exists("/opt/ml/model"):
            shutil.copy("mlflow.db", "/opt/ml/model/mlflow.db")
            print("MLflow DB copied to /opt/ml/model/mlflow.db")


if __name__ == "__main__":
    main()