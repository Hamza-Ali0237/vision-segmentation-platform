import torch
import torch.nn as nn
import torch.optim as optim

from src.models.UNet.unet import UNet
from src.models.SegNet.segnet import SegNet
from src.scripts.loss import DiceBCELoss


def build_model(arch: str, config: dict) -> nn.Module:
    num_classes = config["model"]["num_classes"]
    in_channels = config["data"]["in_channels"]

    arch = arch.lower()
    if arch == "unet":
        return UNet(in_channels=in_channels, out_channels=num_classes)
    elif arch == "segnet":
        return SegNet(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture: '{arch}'. Choose 'unet' or 'segnet'.")


def resolve_device(name: str = "auto", arch: str = "unet") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # SegNet needs max_unpool2d, which MPS does not implement
    if torch.backends.mps.is_available() and arch != "segnet":
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path: str, device: torch.device):
    """Return (model in eval mode, checkpoint dict) for a file written by train.py."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = build_model(state["arch"], state["config"]).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model, state


def training_setup(model: nn.Module, config: dict, override: dict = None):
    cfg = config["training"]
    override = override or {}

    lr = float(override.get("lr", cfg["learning_rate"]))
    weight_decay = float(override.get("weight_decay", cfg["weight_decay"]))
    weight_bce = float(override.get("weight_bce", cfg.get("weight_bce", 1.0)))
    weight_dice = float(override.get("weight_dice", cfg.get("weight_dice", 1.0)))
    lr_factor = float(override.get("lr_factor", cfg["lr_factor"]))
    lr_patience = int(override.get("lr_patience", cfg["lr_patience"]))
    
    criterion = DiceBCELoss(weight_bce=weight_bce, weight_dice=weight_dice)

    optimizer = optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_factor, patience=lr_patience
    )

    return criterion, optimizer, scheduler