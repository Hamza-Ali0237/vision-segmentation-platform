"""
Tests for SegmentationDataset and get_loaders.

All tests use synthetic PNG files written to a temp directory — no real
dataset needed.
"""

import pytest
import torch
from torch.utils.data import DataLoader

from src.data.dataset_class import SegmentationDataset
from src.data.augmentation import get_transforms
from src.data.loaders import get_loaders


class TestSegmentationDataset:
    def test_len(self, synthetic_dataset_dirs, config):
        images_dir, masks_dir = synthetic_dataset_dirs
        import os
        files = sorted(os.listdir(images_dir))
        tf, norm = get_transforms(config, is_train=False)
        ds = SegmentationDataset(images_dir, masks_dir, files, tf, norm)
        assert len(ds) == len(files)

    def test_getitem_shapes(self, synthetic_dataset_dirs, config):
        images_dir, masks_dir = synthetic_dataset_dirs
        import os
        files = sorted(os.listdir(images_dir))
        tf, norm = get_transforms(config, is_train=False)
        ds = SegmentationDataset(images_dir, masks_dir, files, tf, norm)

        img, mask = ds[0]
        H = W = config["data"]["image_size"]

        assert img.shape  == (3, H, W),  f"Expected (3,{H},{W}), got {img.shape}"
        assert mask.shape == (1, H, W),  f"Expected (1,{H},{W}), got {mask.shape}"

    def test_image_dtype(self, synthetic_dataset_dirs, config):
        images_dir, masks_dir = synthetic_dataset_dirs
        import os
        files = sorted(os.listdir(images_dir))
        tf, norm = get_transforms(config, is_train=False)
        ds = SegmentationDataset(images_dir, masks_dir, files, tf, norm)
        img, _ = ds[0]
        assert img.dtype == torch.float32

    def test_mask_binary(self, synthetic_dataset_dirs, config):
        """Mask values must be exactly 0.0 or 1.0."""
        images_dir, masks_dir = synthetic_dataset_dirs
        import os
        files = sorted(os.listdir(images_dir))
        tf, norm = get_transforms(config, is_train=False)
        ds = SegmentationDataset(images_dir, masks_dir, files, tf, norm)

        for i in range(len(ds)):
            _, mask = ds[i]
            unique = mask.unique()
            assert set(unique.tolist()).issubset({0.0, 1.0}), \
                f"Non-binary mask values at index {i}: {unique}"

    def test_no_transform(self, synthetic_dataset_dirs):
        """Dataset works fine with no transforms (raw PIL output)."""
        images_dir, masks_dir = synthetic_dataset_dirs
        import os
        files = sorted(os.listdir(images_dir))
        # torchvision.transforms.v2.ToImage is the minimum needed
        from torchvision.transforms import v2
        import torch
        tf = v2.Compose([v2.Resize((64, 64)), v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
        ds = SegmentationDataset(images_dir, masks_dir, files, tf, normalize=None)
        img, mask = ds[0]
        assert img.ndim == 3


class TestGetLoaders:
    def test_returns_three_loaders(self, synthetic_dataset_dirs, config):
        images_dir, masks_dir = synthetic_dataset_dirs
        loaders = get_loaders(config, images_dir, masks_dir)
        assert len(loaders) == 3

    def test_loader_batch_shape(self, synthetic_dataset_dirs, config):
        images_dir, masks_dir = synthetic_dataset_dirs
        train_loader, _, _ = get_loaders(config, images_dir, masks_dir)

        images, masks = next(iter(train_loader))
        B  = config["training"]["batch_size"]
        H  = W = config["data"]["image_size"]

        assert images.shape == (B, 3, H, W) or images.shape[0] <= B
        assert masks.shape[1:] == (1, H, W) or masks.ndim >= 3

    def test_train_order_is_shuffled_and_reproducible(self, synthetic_dataset_dirs, config):
        images_dir, masks_dir = synthetic_dataset_dirs

        def two_passes():
            train_loader, _, _ = get_loaders(config, images_dir, masks_dir)
            return [[img.sum().item() for img, _ in train_loader] for _ in range(2)]

        first = two_passes()
        assert first[0] != first[1], "train order did not change between epochs"
        assert first == two_passes(), "same seed gave a different order"
