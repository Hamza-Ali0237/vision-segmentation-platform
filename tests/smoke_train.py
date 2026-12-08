"""
End-to-end CPU check on synthetic data: split, train both models, evaluate.

Usage: python tests/smoke_train.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.synthetic import write_dataset  # noqa: E402


def run(*args, env):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        images, masks, metadata = write_dataset(tmp / "data")

        config = yaml.safe_load((ROOT / "training/configs/base.yaml").read_text())
        config["paths"].update(model_dir=str(tmp / "models"), output_dir=str(tmp / "out"))
        config["data"].update(image_size=64, num_workers=2)
        config["training"].update(epochs=2, batch_size=4)
        config_file = tmp / "smoke.yaml"
        config_file.write_text(yaml.safe_dump(config))

        env = {**os.environ, "MLFLOW_TRACKING_URI": f"sqlite:///{tmp}/mlflow.db"}
        splits = tmp / "splits.json"
        data = ["--images-dir", images, "--masks-dir", masks]
        run("-m", "src.data.splits", *data, "--metadata", metadata, "--out", splits, env=env)

        # mlflow writes ./mlruns relative to the working directory, so train from tmp
        for arch in ("unet", "segnet"):
            subprocess.run(
                [sys.executable, str(ROOT / "train.py"), "--config", str(config_file),
                 "--arch", arch, *data, "--splits", str(splits), "--device", "cpu"],
                cwd=tmp, env=env, check=True,
            )
            run("evaluate.py", "--checkpoint", tmp / "models" / f"best_{arch}.pth", *data,
                "--splits", splits, "--out-dir", tmp / "eval" / arch, "--device", "cpu",
                env=env)
    print("smoke train passed")


if __name__ == "__main__":
    main()
