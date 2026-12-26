# 3D Brain Tumour Segmentation

I built a 3D U-Net that finds brain tumours on MRI, and I compare its result with the expert's outline in 3D.

## The data

BraTS 2020, with four MRI sequences per patient. I used 120 patients: 84 for training, 12 for validation and 24 for testing.

![The four sequences and expert labels](images/sequences.png)

## Preprocessing

I crop each volume to the brain and normalise each sequence over brain voxels.

![Before and after preprocessing](images/preprocessing.png)

Tumour is a small part of the brain, so I centre many training patches on it and use Dice loss.

![Class imbalance](images/class_balance.png)

## Training

60 epochs, with cross-entropy plus Dice loss.

![Training loss](images/loss.png)

## Results on 24 test patients

| Region | Mean Dice | Median HD95 |
|---|---|---|
| Whole tumour | 0.875 | 31.0 mm |
| Tumour core | 0.822 | 8.7 mm |
| Enhancing tumour (1 case undefined) | 0.785 | 2.4 mm |

Removing small separate blobs (size chosen on validation patients):

| Whole tumour | Mean Dice | Median HD95 |
|---|---|---|
| Before | 0.875 | 31.0 mm |
| After | 0.886 | 4.3 mm |

![Best and worst test cases](images/examples.png)

## Notebooks

1. `01-explore-and-preprocess.ipynb`
2. `02-train-3d-unet.ipynb`
3. `03-expert-vs-model-3d.ipynb`

## Limits

- I added blob removal after seeing the test results, so its improvement may be optimistic.
- 3000 voxels was the largest size I tried, and it could delete a real small tumour.
- I used part of the dataset and a single split.
- This is not a medical device.

## Data citation

Menze et al. (2015) and Bakas et al. (2017, 2018). The scans are not included.
