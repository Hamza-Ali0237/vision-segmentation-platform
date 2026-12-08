# Vision Segmentation Platform

Lung segmentation on chest X-rays from the Montgomery and Shenzhen tuberculosis screening sets, with UNet and SegNet in PyTorch.

> **Research demo only.** This is not a medical device or a clinical tool. Do not use it for diagnosis or any medical decision.

## What it does

Given a frontal chest X-ray, the model predicts which pixels belong to the lungs. It does **not** detect tuberculosis or locate disease: the training masks outline the lungs only.

- UNet and SegNet trained with a combined Dice and BCE loss
- A fixed train/val/test split, stratified by source hospital and TB label, stored in a JSON file
- The same epoch budget and seed for both models, with no early stopping
- The best checkpoint chosen by validation loss, then scored on the test set
- Per-image Dice and IoU with bootstrap confidence intervals
- MLflow tracking, Optuna search, ONNX export and a local Gradio demo

## Results

Test split of 71 images. Dice and IoU are means over images, with 95% bootstrap confidence intervals.

| Model | Dice [95% CI] | IoU [95% CI] | Parameters | Best epoch |
|---|---|---|---|---|
| UNet | 0.9584 [0.9494, 0.9658] | 0.9222 [0.9074, 0.9347] | 31.0 million | 29 of 30 |
| SegNet | 0.9616 [0.9542, 0.9681] | 0.9275 [0.9147, 0.9389] | 1.7 million | 22 of 30 |

Paired difference on the same images, SegNet minus UNet:

| Metric | Mean difference [95% CI] | Images where SegNet scored higher |
|---|---|---|
| Dice | +0.0032 [+0.0011, +0.0060] | 50 of 71 (70%) |
| IoU | +0.0053 [+0.0021, +0.0095] | 50 of 71 (70%) |

How to read this:

- For practical purposes the two models are about equal here. SegNet is ahead by a small margin. The paired interval does not include zero, but it only reflects which images are in the test set, not how much results change between training runs.
- Each model is a single run with one seed, so a gap this small could change or reverse with another seed.
- The SegNet used here is a reduced version, about 18 times smaller than the UNet. Epochs and seed were matched, model capacity was not.
- UNet reached its best validation loss at epoch 29 of 30, so a longer budget could change its result.
- The test set is only 71 images from two hospitals, with no external validation.
- The masks are lung masks, not tuberculosis lesion masks.

Models were trained on a single T4 GPU. Trained weights are not included in this repository for now. To reproduce them, follow the steps below: use the committed split, train with `train.py`, then score with `evaluate.py`. Expect small differences between runs and hardware.

More detail is in [MODEL_CARD.md](MODEL_CARD.md) and [DECISIONS.md](DECISIONS.md).

## Dataset

704 frontal chest X-rays with lung masks: 566 from the Shenzhen set and 138 from the Montgomery set. The data is not included in this repository.

1. **Original sources**, published by the U.S. National Library of Medicine (National Institutes of Health, Bethesda, MD, USA):
   - Montgomery County set, from the tuberculosis screening program of Montgomery County, Maryland ([NLM readme](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf))
   - Shenzhen set, from Shenzhen No. 3 People's Hospital, China ([NLM readme](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/NLM-ChinaCXRSet-ReadMe.docx))
2. **Kaggle repack** of both sets: [iamtapendu/chest-x-ray-lungs-segmentation](https://www.kaggle.com/datasets/iamtapendu/chest-x-ray-lungs-segmentation)

**The experiments here used the Kaggle repack**, not a download from the original sources.

NLM released lung masks for the Montgomery set only. [Stirenko et al.](https://arxiv.org/abs/1803.01199) describe Shenzhen lung masks made at Igor Sikorsky Kyiv Polytechnic Institute and released under CC BY-NC-SA 4.0. The repack has the same number of Shenzhen images (566), but its mask files have not been compared with that release.

Licence labels on Kaggle copies of this data do not agree with each other. Check the terms of the original sources before using or redistributing the images, or anything that contains them. The NLM readme files ask that the data is not shared outside your research group or organisation and that the source is credited.

Please cite:

- Jaeger S, Candemir S, Antani S, Wang YXJ, Lu PX, Thoma G. Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. *Quant Imaging Med Surg*. 2014;4(6):475-477. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC4256233/)
- Jaeger S, Karargyris A, Candemir S, et al. Automatic tuberculosis screening using chest radiographs. *IEEE Trans Med Imaging*. 2014;33:233-245.
- Candemir S, Jaeger S, Palaniappan K, et al. Lung segmentation in chest radiographs using anatomical atlases with nonrigid registration. *IEEE Trans Med Imaging*. 2014;33:577-590.

## Setup

Python 3.10 or 3.11.

```bash
git clone https://github.com/Hamza-Ali0237/vision-segmentation-platform
cd vision-segmentation-platform

conda create -n vsp python=3.10 -y
conda activate vsp

pip install -e .
pip install -r requirements.txt
```

## Prepare the data

Download the Kaggle dataset and unzip it into `data/`:

```bash
pip install kaggle   # needs your own API token in ~/.kaggle/kaggle.json
kaggle datasets download -d iamtapendu/chest-x-ray-lungs-segmentation -p data --unzip
```

The archive unpacks to this layout, which the commands below use as it is:

```
data/
├── MetaData.csv                 # id, gender, age, county (source), ptb (TB label), remarks
└── Chest-X-Ray/Chest-X-Ray/
    ├── image/                   # 1000.png ...
    └── mask/                    # same file names as image/
```

An image is used only if a mask with the same file name exists.

[`splits.json`](splits.json) is the split used for the results above: 563 training, 70 validation and 71 test images, listed by the repack's file names. Copy it to where the commands expect it:

```bash
IMAGES=data/Chest-X-Ray/Chest-X-Ray/image
MASKS=data/Chest-X-Ray/Chest-X-Ray/mask

mkdir -p outputs
cp splits.json outputs/splits.json
```

The same file can be rebuilt from the data with seed 42:

```bash
python -m src.data.splits --images-dir $IMAGES --masks-dir $MASKS \
  --metadata data/MetaData.csv --out outputs/splits.json
```

An existing split file is never overwritten. The dataset has one image per id and no other patient identifier.

## Train

```bash
python train.py --arch unet   --images-dir $IMAGES --masks-dir $MASKS
python train.py --arch segnet --images-dir $IMAGES --masks-dir $MASKS
```

Settings are in `training/configs/base.yaml` (30 epochs, seed 42). Checkpoints go to `outputs/models/best_<arch>.pth`. Use `--device cpu|cuda|mps|auto` to pick a device. SegNet does not run on Apple MPS.

View the runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Evaluate

```bash
python evaluate.py --checkpoint outputs/models/best_unet.pth \
  --images-dir $IMAGES --masks-dir $MASKS \
  --splits outputs/splits.json --out-dir outputs/eval/unet
```

Writes `metrics.json` (mean Dice and IoU, 95% bootstrap confidence intervals, per-image values, number of test images), `per_image_metrics.csv`, and overlays for the best, median and worst test images. Metrics are computed per image at the 256x256 model input size with a 0.5 threshold.

To compare two models on the same test images:

```bash
python compare_models.py --a outputs/eval/unet/per_image_metrics.csv \
  --b outputs/eval/segnet/per_image_metrics.csv --out outputs/comparison.json
```

It writes the paired mean difference (b minus a) with a 95% bootstrap interval.

## Demo

```bash
pip install -r requirements-demo.txt
python demo/app.py --checkpoint outputs/models/best_unet.pth
```

Opens a local Gradio page that shows the input, the predicted lung mask and an overlay.

## Optional tools

```bash
# Optuna search (scores trials on validation loss only)
python hpo.py --arch unet --images-dir $IMAGES --masks-dir $MASKS --n-trials 20

# ONNX export
python pytorch_to_onnx.py --checkpoint outputs/models/best_unet.pth --arch unet --output outputs/unet.onnx
```

The search saves its trial checkpoints to the same `outputs/models` folder, so run it before the final training, or copy your checkpoints elsewhere first.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest                  # unit tests
python tests/smoke_train.py       # split, train and evaluate on synthetic data
ruff check .
```

Everything runs on CPU with synthetic data.

## Limitations

- The test set is small (71 images), and each model was trained once.
- The data comes from two hospitals only. Performance on other scanners, sites or populations is unknown.
- The masks cover lungs only. The model says nothing about tuberculosis or other findings.
- Masks for the two sources were made by different people, so annotation style differs between them.
- Not validated for clinical use of any kind.

## AWS reference code (not currently deployed)

`aws/`, `docker/`, `api/` and `inference/serving.py` show how training and inference were wired to AWS SageMaker, with a FastAPI app in front of the endpoint. No endpoint is running, and these scripts have not been run since the data split and config changes. They would need updating before use: for example, `train.py` now needs a split file.

The FastAPI app starts locally (`uvicorn api.main:app`), but its prediction routes need a SageMaker endpoint. Use the Gradio demo for local predictions.

## Project layout

```
splits.json     train, validation and test file names
src/            data loading and splitting, models, loss, metrics, training loops
training/       base.yaml
train.py        training entrypoint
evaluate.py     test set evaluation
compare_models.py   paired comparison
hpo.py          Optuna search
demo/           Gradio demo
inference/      preprocessing and SageMaker handlers
api/  aws/  docker/    AWS reference code
tests/          unit tests and smoke train
```
