# 3D Brain Tumour Segmentation

I built a 3D U-Net that finds brain tumours on MRI, and I compare its result with the expert's outline in 3D.

## Why I did this

Outlining a tumour slice by slice takes time, and flat slices make its shape hard to picture. I wanted to learn how a model can do the outlining, how far to trust it and how to show the result in 3D.

## The data

I used 120 patients from BraTS 2020. Each has four MRI sequences (FLAIR, T1, T1ce and T2) and an expert's labels. I give the model all four because each shows different tissue.

![The four sequences and expert labels](images/sequences.png)

I split **by patient**: 84 for training, 12 for validation and 24 for testing, so the test brains were never seen before.

## Preprocessing

- **Cropping:** I remove empty space around the brain to save memory.
- **Normalising:** MRI brightness has no fixed unit, so I scale each sequence using brain voxels only.

![Before and after preprocessing](images/preprocessing.png)

## Handling small tumours

Tumour is a small part of the brain, so a model could miss it and still be right about most voxels. I centre many training patches near tumour and use Dice loss.

![Class imbalance](images/class_balance.png)

## The model

A U-Net first shrinks the image to understand *what* is there, then enlarges it to say *where*. I use 3D convolutions because a tumour continues across slices. I trained on small cubes for 60 epochs, as a whole volume was too large to train on at once.

![Training loss](images/loss.png)

## How I measured it

- **Dice:** how much my region overlaps the expert's (1 is perfect).
- **HD95:** how far apart the boundaries are in millimetres, ignoring the worst 5% of points (lower is better).

## Results on 24 test patients

| Region | Mean Dice | Median HD95 |
|---|---|---|
| Whole tumour | 0.875 | 31.0 mm |
| Tumour core | 0.822 | 8.7 mm |
| Enhancing tumour (HD95 undefined in 1 case) | 0.785 | 2.4 mm |

![Best and worst test cases](images/examples.png)

## Improving the boundary error

The whole tumour overlapped well but had a large HD95. I suspected small false regions far from the tumour, so I removed small separate blobs. I chose the size (3000 voxels) on the validation patients.

| Whole tumour | Mean Dice | Median HD95 |
|---|---|---|
| Before | 0.875 | 31.0 mm |
| After | 0.886 | 4.3 mm |

## Notebooks

1. `01-explore-and-preprocess.ipynb`: looking at the data
2. `02-train-3d-unet.ipynb`: training and testing
3. `03-expert-vs-model-3d.ipynb`: blob removal and 3D comparison

To run them, use Kaggle with the dataset `awsaf49/brats20-dataset-training-validation`. Notebooks 2 and 3 need a GPU.

## Limits and next steps

- I added blob removal after seeing the test results, so its improvement may be optimistic.
- It could delete a real, separate small tumour.
- I used part of the dataset and one split. Cross-validation would be a better test.
- This is a learning project, not a medical device.

## Data citation

Menze et al. (2015) and Bakas et al. (2017, 2018). The scans are not included.
