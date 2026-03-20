# Post-Disaster Building Damage Assessment

Automatic building damage assessment from satellite imagery using a Siamese UNet with Swin Transformer encoder, trained and evaluated on the [xBD dataset](https://xview2.org/).

![Damage Assessment Map](assets/slide6_damage_map.png)

## Overview

After a natural disaster, relief teams need to know which buildings are destroyed, which are partially damaged, and which are intact — across tens of square kilometers. This process currently takes days when done manually on satellite images. This project automates it using deep learning.

The model takes a pair of satellite images (pre-disaster and post-disaster) and produces a pixel-wise damage assessment map with four levels: **no damage**, **minor damage**, **major damage**, and **destroyed**.

| Pre-disaster | Post-disaster |
|:---:|:---:|
| ![Pre](assets/slide2_pre.png) | ![Post](assets/slide2_post.png) |
| *Santa Rosa, California — before wildfire* | *Same area — after wildfire* |

## Results

Evaluated on the xBD hold set using the [official xView2 scoring metric](https://github.com/DIUx-xView/xView2_scoring):

| Metric | Score |
|--------|-------|
| **xView2 Score** | **0.73** |
| Localization F1 | 0.85 |
| No damage F1 | 0.87 |
| Minor damage F1 | 0.50 |
| Major damage F1 | 0.67 |
| Destroyed F1 | 0.82 |
| Official baseline | 0.27 |

![F1 Scores](assets/slide7_f1_scores.png)

### Visual Results

| Before | After | Model Assessment |
|:---:|:---:|:---:|
| ![Pre](assets/slide6_zoom_pre.png) | ![Post](assets/slide6_zoom_post.png) | ![Assessment](assets/slide6_zoom_assessment.png) |
| *Palu, Indonesia — before tsunami* | *After tsunami* | *Predicted damage levels* |

> Green = no damage · Yellow = minor damage · Orange = major damage · Red = destroyed

## Architecture

**Siamese UNet with Swin Transformer S encoder.**

- Two branches sharing the same Swin-S encoder (pretrained on ImageNet) process the pre and post-disaster images
- Multi-scale features from both branches are concatenated at each stage
- A UNet decoder reconstructs the segmentation mask from the fused features
- Two output heads: binary localization (building / no building) and 4-class damage classification

### Training

![Training Curves](assets/image.png)

- Trained on Google Colab Pro (A100 GPU)
- ~20 epochs, batch size 16, ~3 hours total
- Optimizer: AdamW with cosine annealing
- Checkpoints saved to Google Drive

## Key Technical Challenges

**Class imbalance.** 75% of annotated buildings in xBD are undamaged. Without careful handling, the model learns to predict everything as "no damage."

![Class Distribution](assets/image2.png)

This was addressed with:
- Focal Loss with class-specific weights inversely proportional to frequency
- Smart cropping: training crops are resampled to ensure they contain buildings
- Data augmentation (flips, rotations) to increase diversity on rare classes

**Minor vs major damage.** These two classes are visually very similar from satellite altitude and represent ~8-9% of the data each. This is where most classification errors occur.

## Dataset

[xBD](https://xview2.org/) — the reference benchmark for building damage assessment from satellite imagery.

- 22,000+ satellite image pairs (1024×1024 RGB)
- 850,000+ annotated buildings across 19 disaster events
- 4 damage classes: no damage, minor damage, major damage, destroyed
- Disasters include: hurricanes, tsunamis, wildfires, earthquakes, tornadoes, volcanic eruptions, flooding

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_dataset_exploration.ipynb` | Dataset statistics, class distribution, sample visualizations |
| `02_training.ipynb` | Model definition, training loop, loss functions, checkpointing |
| `03_evaluation.ipynb` | Hold set evaluation with official xView2 metric, confusion matrix, visualizations |

## Setup

**Requirements:**
- Python 3.10+
- PyTorch 2.0+
- [timm](https://github.com/huggingface/pytorch-image-models)
- albumentations, shapely, scikit-image, scikit-learn, matplotlib

**Data:**
1. Register on [xView2](https://xview2.org/) and download the challenge datasets (train, tier3, test, hold)
2. Structure as described in `01_dataset_exploration.ipynb`
3. Generate localization and damage masks from JSON annotations

## References

- [xBD: A Dataset for Assessing Building Damage from Satellite Imagery](https://arxiv.org/abs/1911.09296)
- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)
- [xView2 Challenge](https://xview2.org/) and [official scoring code](https://github.com/DIUx-xView/xView2_scoring)

## License

This project is for educational purposes. The xBD dataset is subject to its own [license terms](https://xview2.org/).