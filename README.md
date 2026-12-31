# 3D Brain Tumour Segmentation on MRI

I built a 3D U-Net that finds brain tumours on MRI scans, and then I compared its result with the expert's outline in 3D. I wanted to understand what a model actually does with a whole brain volume, not only a single slice, and to look honestly at where it makes mistakes. This is a learning project from a radiography student, and it is not a medical device.

> **Short version.** On 24 test patients the model never saw, the mean Dice overlap with the expert outline was **0.875** for the whole tumour, **0.822** for the tumour core and **0.785** for the enhancing tumour. The whole-tumour boundary distance (HD95) looked bad at a median of 31.0 mm because of small false blobs far from the tumour. Removing small separate blobs raised Dice to **0.886** and cut the median HD95 to **4.3 mm**, but I thought of that fix after seeing the test results, so the gain may be optimistic.

---

## Contents

1. [What I did and why](#what-i-did-and-why)
2. [Repository layout](#repository-layout)
3. [Data and licences](#data-and-licences)
4. [Method, step by step](#method-step-by-step)
5. [How to run it](#how-to-run-it)
6. [Results](#results)
7. [What went wrong and limitations](#what-went-wrong-and-limitations)
8. [Reproducibility](#reproducibility)
9. [Citing, licence and contact](#citing-licence-and-contact)
10. [References](#references)

---

## What I did and why

A brain MRI is not one picture but a 3D block made of many slices, and a tumour has several parts. My plan was three notebooks:

1. **Explore and preprocess** (`01`): look at the four MRI sequences, crop away empty space, normalise the brightness and see how rare tumour is.
2. **Train a 3D U-Net** (`02`): label every voxel (a voxel is a 3D pixel) as background, tumour core, swelling (oedema) or enhancing tumour, and score it on unseen patients.
3. **Compare expert and model in 3D** (`03`): remove small false regions, check whether that helps, and draw the expert's tumour and mine side by side.

Plain explanations of the terms I use:

- A **U-Net** has two halves. The first shrinks the volume step by step, so the network learns *what* is there. The second enlarges it again to say *where*. **Skip connections** pass fine detail across so edges stay sharp.
- **Dice** measures overlap between the model's region and the expert's (1 is perfect, 0 is none).
- **HD95** is a boundary distance in millimetres, ignoring the worst 5% of points. Lower is better. A few stray blobs far away barely change Dice but make HD95 large.
- **Cross-entropy** judges every voxel on its own; **soft Dice loss** judges the overlap of each tumour class and helps because tumour is a small part of the brain.
- The **four sequences** (FLAIR, T1, T1ce, T2) show different tissue. FLAIR makes swelling stand out, and T1ce (taken with contrast agent) shows the enhancing part of the tumour.

---

## Repository layout

```
.
├── README.md
├── requirements.txt                       packages the notebooks import (not pinned)
├── LICENSE
├── .gitignore
├── notebooks/
│   ├── 01-explore-and-preprocess.ipynb    look at the data and the preprocessing (no GPU)
│   ├── 02-train-3d-unet.ipynb             train and test the 3D U-Net (GPU)
│   └── 03-expert-vs-model-3d.ipynb        blob removal and the 3D comparison (GPU)
├── docs/
│   └── figures/                           figures used in this README
│       ├── sequences.png
│       ├── preprocessing.png
│       ├── class_balance.png
│       ├── loss.png
│       └── examples.png
└── media/
    └── README.md                          note only; the screen recording is not in this folder
```

The saved notebook outputs hold the printed results. There is no `results/` folder, and the trained weights are not included.

---

## Data and licences

**No scans or data files are included in this repository.**

- Dataset: BraTS 2020 training data, with four MRI sequences and an expert label volume per patient. Citations: Menze et al. (2015) and Bakas et al. (2017, 2018), listed below.
- I used 120 patients from it, not the whole dataset.
- Please check the dataset's current terms on its source page before you use or share it. I am not a lawyer and I have not restated any terms here.

---

## Method, step by step

| Notebook | What it does |
|---|---|
| 01: Explore and preprocess | Loads one patient (shape `(4, 240, 240, 155)`), plots the four sequences, crops to the brain, normalises, and plots the class imbalance |
| 02: Train a 3D U-Net | Loads 120 patients, splits by patient, trains, scores Dice and HD95 on the test patients |
| 03: Expert vs model in 3D | Rebuilds the same split, removes small blobs, compares before and after, and draws a 3D view |

**Preprocessing.** I crop each volume to the box around the brain (one example went from `(240, 240, 155)` to `(137, 173, 135)`). For each sequence I subtract the mean and divide by the standard deviation using brain voxels only, so the black background does not distort the numbers. The dataset marks enhancing tumour as 4, which I rename to 3.

![The four sequences and the expert labels](docs/figures/sequences.png)

![Before and after preprocessing](docs/figures/preprocessing.png)

![Class imbalance in one patient](docs/figures/class_balance.png)

**Split.** By patient, with a fixed seed: 84 training, 12 validation and 24 test patients.

**Patches.** A whole volume is too large to train on at once, so I cut cubes of 96 x 96 x 96 voxels. Two times out of three the cube is centred near tumour, otherwise the model would mostly see healthy tissue. I also flip patches and change their brightness slightly.

**Model.** A 3D U-Net with 16, 32, 64 and 128 channels at its four levels, instance normalisation and LeakyReLU.

**Loss.** Cross-entropy plus soft Dice over the three tumour classes.

**Training.** 60 epochs, 2 patches per batch, AdamW (learning rate 1e-3, weight decay 1e-5) with a cosine learning-rate schedule. Every 5 epochs I score the validation patients and keep the best weights.

**Prediction.** A sliding window of cubes with 50% overlap, averaging the probabilities where cubes meet.

**Blob removal (notebook 03).** I delete separate blobs smaller than a minimum size. I tried sizes of 0, 100, 500, 1000 and 3000 voxels and chose on the **validation** patients only, never on the test patients.

---

## How to run it

### On Kaggle (what I used)

1. Notebook 01 (no GPU): add the BraTS 2020 dataset as an input and run all cells. [check: the exact Kaggle dataset name I used is not recorded in the notebooks]
2. Notebook 02 (GPU): add the same dataset and run all cells. It saves `brats_unet3d.pt`.
3. Notebook 03 (GPU): add the dataset and the output of notebook 02 (`brats_unet3d.pt`) as inputs. Keep only one model file attached, or it stops with an error.

### Locally

```bash
pip install -r requirements.txt
```

Download BraTS 2020 yourself and change `DATA_ROOT` from `/kaggle/input` to the folder that holds it. A GPU is needed for notebooks 02 and 03. I have not run them locally.

---

## Results

On the 24 test patients (notebook 02):

| Region | Mean Dice | Median Dice | Median HD95 |
|---|---|---|---|
| Whole tumour | 0.875 | 0.895 | 31.0 mm |
| Tumour core | 0.822 | 0.867 | 8.7 mm |
| Enhancing tumour | 0.785 | 0.865 | 2.4 mm |

The enhancing tumour HD95 is undefined in 1 of the 24 cases, so it is the median of the other 23. The whole tumour has the highest overlap but the largest boundary distance. I think this comes from small false regions far from the tumour, which barely change Dice but add a lot of distance.

### Training loss

The training loss fell from 0.735 at epoch 5 to 0.234 at epoch 60. Validation Dice rose from 0.573 to a best of 0.732 at epoch 35, then stayed around 0.70 to 0.72, so longer training was not clearly helping.

![Training loss](docs/figures/loss.png)

### Removing small blobs (notebook 03)

| Whole tumour | Mean Dice | Median HD95 |
|---|---|---|
| Before | 0.875 | 31.0 mm |
| After | 0.886 | 4.3 mm |

Dice barely moved, but the boundary distance dropped a lot. This supports my explanation that stray blobs caused the large HD95.

### Best and worst cases

Ranked by whole-tumour Dice. In the best case the prediction is very close to the expert's label. In the worst case the model finds the main tumour but also marks false regions far away.

![Best and worst test cases](docs/figures/examples.png)

Notebook 03 also builds an interactive 3D view (Expert on the left, my model on the right) for the patient in the middle of the ranking, not the best one. The saved HTML file is not in this repository.

---

## What went wrong and limitations

- I added blob removal after seeing the test results, so its improvement may be optimistic. I chose the size on validation patients, but the idea itself came after.
- 3000 voxels was the largest size I tried, and removing blobs could delete a real, separate small tumour.
- I used 120 patients (part of the dataset) and a single split. A different split could move the numbers.
- The validation set is only 12 patients, so the validation Dice is noisy.
- The enhancing tumour score is undefined in one test case.
- This is a learning project, **not a medical device**. Do not use it for clinical decisions.

---

## Reproducibility

- Seed 0 for `random`, `numpy` and `torch`. Notebook 03 rebuilds the same split by shuffling with seed 0: the first 24 patients are test and the next 12 are validation.
- Settings in notebook 02: 120 patients, patches of 96 voxels, batch size 2, 60 epochs, 16 channels in the first layer.
- Package versions and the GPU type are not recorded in the notebooks, so I have not listed them.

---

## Citing, licence and contact

If you use this work, please cite it as:

> [IBEH PAULINE CHIOMA]. (2026). *3D Brain Tumour Segmentation on MRI*. [[GITHUB REPOSITORY URL](https://github.com/paulineibehchioma-boop/BRAIN-TUMOUR-3D-SEGMENTATION)].

The code is released under the MIT licence (see `LICENSE`). That licence covers my code only. The dataset keeps its own terms.

**Contact:** [IBEH PAULINE CHIOMA], [paulineibehchioma@gmail.com]

---

## References

- Menze, B. H. et al. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). *IEEE Transactions on Medical Imaging*.
- Bakas, S. et al. (2017). Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features. *Scientific Data*.
- Bakas, S. et al. (2018). Identifying the best machine learning algorithms for brain tumor segmentation, progression assessment, and overall survival prediction in the BRATS challenge. arXiv.
- [add the dataset link and the full citations from the dataset page]
