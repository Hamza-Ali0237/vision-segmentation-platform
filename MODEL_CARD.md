# Model card: lung segmentation on chest X-rays

> **Research demo only.** Not a medical device or a clinical tool.

## Models

| | UNet | SegNet (reduced) |
|---|---|---|
| Parameters | 31,031,745 | 1,703,041 |
| Input | 256x256, 3 channels, ImageNet normalisation | same |
| Output | one lung mask, threshold 0.5 | same |

Both are written in PyTorch and trained from random initialisation. Weights are not published for now.

## Intended use

- Studying and demonstrating lung field segmentation on frontal chest X-rays.
- Comparing two architectures on one fixed split.

## Out of scope

- Any clinical use: diagnosis, triage, screening or treatment decisions.
- Detecting tuberculosis or any other disease, or locating lesions. The training masks outline the lungs only.
- Images unlike the training data: other views, other modalities, or sites and populations that have not been tested.

## Data

704 frontal chest X-rays with lung masks, from the Kaggle repack of the Montgomery County and Shenzhen tuberculosis screening sets. The split is about 80/10/10, stratified by source hospital and TB label, with seed 42. The data has one image per id and no other patient identifier.

| Split | Images | Shenzhen | Montgomery | TB label positive | TB label negative |
|---|---|---|---|---|---|
| Train | 563 | 453 (80%) | 110 (20%) | 276 (49%) | 287 (51%) |
| Validation | 70 | 56 (80%) | 14 (20%) | 34 (49%) | 36 (51%) |
| Test | 71 | 57 (80%) | 14 (20%) | 35 (49%) | 36 (51%) |
| All | 704 | 566 (80%) | 138 (20%) | 345 (49%) | 359 (51%) |

The TB label is used only to balance the split. The models never see it.

## Training

| Setting | Value |
|---|---|
| Loss | binary cross-entropy plus Dice, equal weights |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Schedule | learning rate times 0.1 when validation loss stalls (patience 10) |
| Epochs | 30 for both, no early stopping |
| Batch size | 8 |
| Seed | 42 |
| Augmentation | horizontal flip (p = 0.5), rotation up to 10 degrees |
| Checkpoint | lowest validation loss |
| Hardware | single T4 GPU |

## Evaluation

- Dice and IoU on the lung class, per image, at 256x256 with a 0.5 threshold, then averaged over the 71 test images.
- 95% intervals are percentile bootstrap over test images, 10,000 resamples, seed 42.
- The model comparison resamples the per-image differences in the same way.

## Results

| Model | Dice [95% CI] | IoU [95% CI] | Test images | Best epoch |
|---|---|---|---|---|
| UNet | 0.9584 [0.9494, 0.9658] | 0.9222 [0.9074, 0.9347] | 71 | 29 of 30 |
| SegNet | 0.9616 [0.9542, 0.9681] | 0.9275 [0.9147, 0.9389] | 71 | 22 of 30 |

Paired difference, SegNet minus UNet: Dice +0.0032 [+0.0011, +0.0060], IoU +0.0053 [+0.0021, +0.0095]. SegNet scored higher on 50 of 71 images (70%). The difference is small.

## Limitations

- Small test set: 71 images.
- Two hospitals only, and no external validation.
- One training run per model with one seed. The intervals do not cover variation between runs.
- Capacity was not matched: the UNet has about 18 times more parameters.
- UNet's best epoch was 29 of 30, so it may not have finished improving.
- Montgomery and Shenzhen masks were made by different people, so annotation style differs.
- Metrics are measured at 256x256, not at the original resolution.
- Results are not broken down by hospital, age, sex or TB label.

## Data sources and terms

- Images: U.S. National Library of Medicine, National Institutes of Health, Bethesda, MD, USA. Montgomery with the Department of Health and Human Services of Montgomery County, Maryland. Shenzhen with Shenzhen No. 3 People's Hospital, Guangdong Medical College, China.
- The NLM readme files for [Montgomery](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf) and [Shenzhen](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/NLM-ChinaCXRSet-ReadMe.docx) ask that the data is not shared outside your research group or organisation.
- Shenzhen masks: [Stirenko et al.](https://arxiv.org/abs/1803.01199) release masks made at Igor Sikorsky Kyiv Polytechnic Institute under CC BY-NC-SA 4.0. The repack has not been compared with that release file by file.
- Repack used: [iamtapendu/chest-x-ray-lungs-segmentation](https://www.kaggle.com/datasets/iamtapendu/chest-x-ray-lungs-segmentation).

## Citations

- Jaeger S, Candemir S, Antani S, Wang YXJ, Lu PX, Thoma G. Two public chest X-ray datasets for computer-aided screening of pulmonary diseases. *Quant Imaging Med Surg*. 2014;4(6):475-477.
- Jaeger S, Karargyris A, Candemir S, et al. Automatic tuberculosis screening using chest radiographs. *IEEE Trans Med Imaging*. 2014;33:233-245.
- Candemir S, Jaeger S, Palaniappan K, et al. Lung segmentation in chest radiographs using anatomical atlases with nonrigid registration. *IEEE Trans Med Imaging*. 2014;33:577-590.
- Stirenko S, Kochura Y, Alienin O, et al. Chest X-ray analysis of tuberculosis by deep learning with segmentation and augmentation. arXiv:1803.01199, 2018.
