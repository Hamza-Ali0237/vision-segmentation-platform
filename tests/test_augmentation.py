import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from src.data.augmentation import get_transforms


def make_pair(height, width):
    """Mask with one block on the left, and an image that looks the same."""
    mask = torch.zeros(1, height, width, dtype=torch.uint8)
    mask[:, height // 5 : height // 2, width // 10 : width // 3] = 255
    return tv_tensors.Image(mask.repeat(3, 1, 1)), tv_tensors.Mask(mask)


def augmented(config):
    config["augmentation"]["apply"] = True
    return get_transforms(config, is_train=True)[0]


def test_masks_stay_binary(config):
    transform = augmented(config)
    image, mask = make_pair(100, 80)   # not the training size, so the resize does real work
    for seed in range(20):
        torch.manual_seed(seed)
        out_image, out_mask = transform(image, mask)
        assert out_image.shape[1:] == out_mask.shape[1:] == (64, 64)
        assert set(out_mask.unique().tolist()) <= {0.0, 255.0, 0, 255}


def test_image_and_mask_stay_aligned(config):
    config["augmentation"]["rotate_limit"] = 0
    transform = augmented(config)
    image, mask = make_pair(100, 80)
    flipped = set()
    for seed in range(20):
        torch.manual_seed(seed)
        out_image, out_mask = transform(image, mask)
        agreement = ((out_image[0] > 0.5) == (out_mask[0] > 0)).float().mean()
        assert agreement > 0.99
        flipped.add(bool((out_mask[0, :, 32:] > 0).any()))
    assert flipped == {True, False}, "expected both flipped and unflipped samples"


def test_rotation_smooths_image_but_not_mask(config):
    config["augmentation"]["rotate_limit"] = 30
    transform = augmented(config)
    image, mask = make_pair(64, 64)   # already the training size, so only rotation can blend pixels
    torch.manual_seed(0)
    out_image, out_mask = transform(image, mask)
    assert ((out_image > 0) & (out_image < 1)).any()
    assert set(out_mask.unique().tolist()) == {0, 255}
    assert ((out_image[0] > 0.5) == (out_mask[0] > 0)).float().mean() > 0.99


def test_eval_pipeline_is_plain_resize(config):
    config["augmentation"]["apply"] = True
    reference = v2.Compose([
        v2.Resize((64, 64)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    torch.manual_seed(0)
    image = tv_tensors.Image(torch.randint(0, 256, (3, 100, 80), dtype=torch.uint8))
    mask = tv_tensors.Mask(make_pair(100, 80)[1])

    expected = reference(image, mask)
    actual = get_transforms(config, is_train=False)[0](image, mask)
    assert all(torch.equal(a, e) for a, e in zip(actual, expected))
