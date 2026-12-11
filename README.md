# Localization and classification of an animal dataset

## Problem
For each image we have to both **classify** the animal (5 classes) and **localize** it with one bounding box of 4 coordinates.

Given a test image as input, the model outputs a class and 4 coordinates specifying the bounding box.

## Dataset
The dataset consists of 3179 JPEG images of 5 different animals, together with a JSON file holding the metadata:
- Classes: bird, cat, cow, dog, horse
- Bounding box: (x_min, y_min, x_max, y_max), in pixels

The JSON file is a dictionary whose keys are the JPEG file names and whose values are dictionaries with the class and the bounding box of that image:

```python
{'2007_000063.jpg': {'class': 'dog', 'bbox': [55, 69, 170, 164]}, ...}
```

The data was provided already cleaned: every image is RGB with shape (3, 224, 224) (channels, height, width). The classes are imbalanced (dog 34.5%, cat 30.4%, bird 19.3%, horse 10.9%, cow 4.8%).

The dataset is not included in this repository.

## Approach
- **Split:** stratified 70/15/15 (2225 / 477 / 477 images); the test set is held out first and used once, at the end.
- **Model:** a frozen ImageNet ResNet-18 backbone with two small trainable heads.
  - The class head reads the average-pooled features (512 → 256 → 5).
  - The box head reads the spatial feature map (1×1 conv 512 → 64, flattened to 3136 → 256 → 4), outputs (cx, cy, w, h) through a sigmoid, and converts them to corners.
- **Loss:** cross-entropy + 5 × L1 on box coordinates normalized to [0, 1]. Optimizer: Adam, lr 1e-4, batch 32, 30 epochs, dropout 0.5.
- **Model selection:** the best epoch and all settings (learning rate, head type, regularization) are chosen on the validation set by validation IoU + validation macro-F1.
- **Final evaluation:** 5 runs with different train/validation splits, same test set; mean ± standard error.

## Results (test set, mean ± SE over 5 runs)

| Metric | Final model | Baseline |
|---|---|---|
| Mean IoU | 0.655 ± 0.002 | 0.468 (median training box) |
| Share of boxes with IoU > 0.5 | 0.801 ± 0.004 | 0.541 (median training box) |
| Accuracy | 0.893 ± 0.003 | 0.346 (always "dog") |
| Macro-F1 | 0.856 ± 0.005 | 0.103 (always "dog", validation set) |

## Repository layout
```
README.md
requirements.txt
src/            notebook (code)
```

## How to run
1. Upload the dataset to Kaggle as a private dataset and update `METADATA_PATH` and `IMAGE_DIR` in the first cell.
2. Turn on a GPU accelerator.
3. Run all cells from top to bottom. Seeds are fixed (42, and 42–46 for the final runs).

Requirements: see `requirements.txt`.
