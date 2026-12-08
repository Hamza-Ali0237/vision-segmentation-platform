import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset_class import SegmentationDataset
from src.data.augmentation import get_transforms
from src.data.splits import load_splits


def _seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def get_loaders(config: dict, images_dir: str, masks_dir: str):

    splits = load_splits(config["paths"]["splits_file"])

    train_transforms, normalize = get_transforms(config, is_train=True)
    val_test_transforms, _ = get_transforms(config, is_train=False)

    train_dataset = SegmentationDataset(images_dir, masks_dir, splits["train"], train_transforms, normalize)
    val_dataset = SegmentationDataset(images_dir, masks_dir, splits["val"], val_test_transforms, normalize)
    test_dataset = SegmentationDataset(images_dir, masks_dir, splits["test"], val_test_transforms, normalize)

    common = {
        "batch_size": config["training"]["batch_size"],
        "num_workers": config["data"]["num_workers"],
        "worker_init_fn": _seed_worker,
    }
    generator = torch.Generator().manual_seed(config["project"]["seed"])

    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    return train_loader, val_loader, test_loader
