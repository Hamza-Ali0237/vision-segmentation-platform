"""Tiny synthetic chest X-ray stand-in: images, masks and MetaData.csv."""

from pathlib import Path

import numpy as np
from PIL import Image


def write_dataset(root, n: int = 40, size: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    images, masks = Path(root) / "image", Path(root) / "mask"
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    rows = ["id,gender,age,county,ptb,remarks"]
    for i in range(n):
        mask = np.zeros((size, size), dtype=np.uint8)
        top, left = rng.integers(4, size // 3, 2)
        mask[top:top + size // 2, left:left + size // 2] = 255
        image = rng.integers(0, 80, (size, size), dtype=np.uint8) + mask // 2
        Image.fromarray(image).save(images / f"{i}.png")
        Image.fromarray(mask).save(masks / f"{i}.png")
        rows.append(f"{i},female,30,{'A' if i % 4 else 'B'},{i % 2},normal")
    metadata = Path(root) / "MetaData.csv"
    metadata.write_text("\n".join(rows) + "\n")
    return str(images), str(masks), str(metadata)
