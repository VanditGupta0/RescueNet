# RescueNet: Post-Disaster Damage Segmentation from UAV Imagery

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-AMP-EE4C2C?logo=pytorch&logoColor=white)
![Best model](https://img.shields.io/badge/Best%20model-SegFormer--B2-blueviolet)
![Test mIoU](https://img.shields.io/badge/Test%20mIoU-0.655-success)
![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle%20T4-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

We label every pixel of drone images taken after **Hurricane Michael** with one of 12 classes, including **four building-damage levels** (none, minor, major, total destruction), debris, water, roads and vehicles. Maps like these can help responders decide where to send help first.

We trained five models on the same data, from a CNN built from scratch to a pretrained transformer, and compared them on the same 450 held-out test images. The best, an improved **SegFormer-B2**, reaches **0.655 test mIoU**.

<p align="center">
  <img src="assets/samples.jpg" width="90%" alt="RescueNet samples: UAV image, ground-truth mask and overlay">
</p>

## Results

Test split, 450 images at 1024×768, with flip test-time augmentation (TTA):

| Model | Pretrained | Params | Test mIoU | 95% CI | Mean F1 | Pixel acc. | ms / image |
|-------|:----------:|-------:|----------:|:------:|--------:|-----------:|-----------:|
| **SegFormer-B2, improved** | ImageNet | 24.7 M | **0.655** | 0.634–0.676 | **0.786** | **0.826** | 200 |
| SegFormer-B2 | ImageNet | 24.7 M | 0.642 | 0.622–0.661 | 0.777 | 0.815 | 200 |
| Ensemble of the other four models | – | 92.6 M | 0.627 | 0.607–0.645 | 0.765 | 0.806 | 471 |
| DeepLabV3+ / ResNeXt-50 | ImageNet | 26.2 M | 0.613 | 0.593–0.630 | 0.754 | 0.792 | 107 |
| DeepLabV3+ / ResNet-50 (baseline) | ImageNet | 26.7 M | 0.598 | 0.579–0.615 | 0.741 | 0.787 | 91 |
| RescueUNet (our custom CNN) | None | 15.0 M | 0.572 | 0.552–0.589 | 0.719 | 0.774 | **73** |

Confidence intervals come from 1,000 bootstrap resamples of the test images. Speed was measured on a Kaggle GPU and includes TTA. In the figures, "SegFormer-B2 (02e-a)" is the improved SegFormer.

<p align="center">
  <img src="assets/test_miou_ci.png" width="70%" alt="Test mIoU of each model with 95% bootstrap confidence intervals">
</p>

### Key findings

- **The transformer wins.** The original SegFormer-B2 beats the ResNet-50 baseline by 0.044 mIoU (paired 95% CI 0.033 to 0.055) at a similar parameter count, but takes about twice as long per image.
- **Gentler class weights and weight averaging helped.** The improved SegFormer gains another 0.013 mIoU (paired 95% CI 0.004 to 0.022). The gain is not uniform: Total Destruction (+0.043), Vehicle (+0.039) and Debris (+0.033) improve most, while Major Damage drops by 0.017.
- **Swapping only the encoder helped a little.** ResNeXt-50 instead of ResNet-50, with everything else fixed, adds 0.015 mIoU.
- **Training from scratch is competitive but behind.** RescueUNet lands 0.027 mIoU below the baseline with 44% fewer parameters and no pretraining.
- **Ensembling did not pay off.** Averaging the four original models scores below SegFormer-B2 alone and is more than twice as slow.
- **Damage severity is the hard part.** Models find 92–96% of building pixels, but pick the exact damage level for only 78–81% of those. Over 90% of the rest are off by just one level.

<p align="center">
  <img src="assets/test_per_class_iou.png" width="95%" alt="Per-class test IoU for each model, and the change against the ResNet-50 baseline">
</p>

### Example predictions

Two random images, the image the models disagree on most, and the hardest image for the best model. In the last one, every model predicts trees where the label says debris.

<p align="center">
  <img src="assets/test_predictions.png" width="100%" alt="Side-by-side predictions of all models on four test images">
</p>

<details>
<summary><b>Confusion matrices</b></summary>
<p align="center">
  <img src="assets/test_confusion_matrices.png" width="100%" alt="Row-normalised 12-class confusion matrices for each model">
</p>
</details>

<details>
<summary><b>Training curves</b></summary>
<p align="center">
  <img src="assets/model_training_curves.png" width="95%" alt="Validation mIoU, pixel accuracy and loss curves for all five models">
</p>

RescueUNet's training loss includes an auxiliary term, so it is not directly comparable with the others. The per-epoch log of the ResNet-50 baseline is in [`results/training_history.csv`](results/training_history.csv).
</details>

## Notebooks

| # | Notebook | What it does | Best val mIoU |
|---|----------|--------------|--------------:|
| 01 | [`01_eda_and_preprocessing`](notebooks/01_eda_and_preprocessing.ipynb) | Checks and explores the data, resizes it, computes class weights | – |
| 02 | [`02_training_deeplabv3plus_resnet50`](notebooks/02_training_deeplabv3plus_resnet50.ipynb) | Baseline: DeepLabV3+ with ResNet-50 | 0.595 |
| 02b | [`rescuenet-customcnn`](notebooks/rescuenet-customcnn.ipynb) | RescueUNet, our CNN trained from scratch | 0.576 |
| 02c | [`02c-rescuenet-training-a-transformer-segformer`](notebooks/02c-rescuenet-training-a-transformer-segformer.ipynb) | SegFormer-B2 | 0.637 |
| 02d | [`rescuenet-resnext`](notebooks/rescuenet-resnext.ipynb) | DeepLabV3+ with ResNeXt-50 | 0.604 |
| 02e-a | [`segformer-improved`](notebooks/segformer-improved.ipynb) | SegFormer-B2 with gentler class weights and EMA | **0.650** |
| 03 | [`03_rescuenet-eval`](notebooks/03_rescuenet-eval.ipynb) | Compares all five models on the test split | – |

### Earlier iterations

Kept for reference; you don't need them to reproduce the results.

| Notebook | What it is |
|----------|------------|
| [`rescuenet`](notebooks/rescuenet.ipynb) | An early version of data exploration and preprocessing |
| [`02-rescuenet-training-new`](notebooks/02-rescuenet-training-new.ipynb) | Same code as notebook 02 |
| [`02-rescuenet-training-new2`](notebooks/02-rescuenet-training-new2.ipynb) | Notebook 02 plus automatic recovery from data-loader crashes (val mIoU 0.589) |
| [`03-rescuenet-evaluation`](notebooks/03-rescuenet-evaluation.ipynb) | Evaluation of the first four models, before the improved SegFormer |

## Dataset

[**RescueNet**](https://www.nature.com/articles/s41597-023-02799-4) (Rahnemoonfar et al., 2023) has 4,494 labelled UAV images, mostly 4000×3000: **3,595 train / 449 val / 450 test**.

**Classes:** Background, Debris, Water, Building (No Damage, Minor Damage, Major Damage, Total Destruction), Vehicle, Road, Tree, Pool, Sand.

The classes are very imbalanced: Debris covers about 29.7% of training pixels, roughly **523×** more than Pool (0.06%).

<p align="center">
  <img src="assets/class_distribution.png" width="85%" alt="Pixel share and image presence per class">
</p>

## Method

**Preprocessing.** Every image and mask is resized once to **1024×768**, which keeps the 4:3 shape. This removes the cost of decoding 12 MP files at every step, and lets training crops and validation images share the same scale. Class balance shifts by at most 0.03 percentage points.

**Shared training setup.** Random-resized 512×512 crops with flips, 90° rotations and colour jitter; weighted cross-entropy + Dice loss; AdamW with warm-up and cosine decay; mixed precision; batch size 6 on one T4 (8 for the smaller RescueUNet). We keep the checkpoint with the best val mIoU, measured on full 1024×768 images.

**What differs per model:**

| Model | Epochs | Learning rate | Notes |
|-------|-------:|---------------|-------|
| DeepLabV3+ (both encoders) | 30 | 3e-4 | Identical settings; only the encoder changes |
| RescueUNet | 80 | 1e-3 | Residual blocks with squeeze-and-excitation, ASPP context module, U-Net decoder, deep supervision |
| SegFormer-B2 | 40 | 6e-5 encoder, 6e-4 decoder | MiT-B2 encoder with an all-MLP decoder |
| SegFormer-B2, improved | 40 | Same as above | Inverse-square-root class weights instead of clipped median-frequency, plus an exponential moving average (EMA) of the weights |

**Lessons from running on Kaggle:**

- `nn.DataParallel` on two T4s leaked about 10 GB of RAM per epoch until the kernel was killed. Training on one GPU stays at about 3 GB.
- Sending `uint8` batches and normalising on the GPU cut the data wait to about 1 s per epoch.
- Runs save a checkpoint every epoch, resume automatically, and stop cleanly before the 12-hour session limit.

## Reproducing

The notebooks are written for **Kaggle**, using a T4 GPU with Internet on.

1. **Preprocess:** attach the [RescueNet dataset](https://www.kaggle.com/datasets/yaroslavchyrko/rescuenet) to notebook 01 and run it. It needs no GPU and takes about 13 minutes.
2. **Train:** attach notebook 01's output (*Add Input → Your Work*) to any 02 notebook and run it. The reported runs took about 1.3 to 2.8 hours each. To resume an interrupted run, attach its output and run again.
3. **Evaluate:** attach the outputs of notebook 01 and of the models you trained to notebook 03 and run it. One model is enough.

To run locally, use `pip install -r requirements.txt` and change the `/kaggle/...` paths in each notebook. Trained weights are not included in this repository.

## Limitations and next steps

- The changes in the improved SegFormer were motivated by the original model's **test** errors, so its test score may be slightly optimistic. Its val mIoU improved by the same amount (0.637 → 0.650).
- All data comes from one hurricane, so performance on other disasters is untested.
- Each model was trained with one seed; the confidence intervals cover test-image sampling, not variation between training runs.
- Next: inference at native resolution, an ensemble that includes the improved SegFormer, and a per-building damage metric.

## Authors

- **Vandit Gupta**: [GitHub](https://github.com/VanditGupta0) · [Kaggle](https://www.kaggle.com/vanditgupta06)
- **Sambhav Jain**: [GitHub](https://github.com/sambhav3009) · [Kaggle](https://www.kaggle.com/hisambhav)

## Citation

If you use the dataset, please cite the original authors:

```bibtex
@article{rahnemoonfar2023rescuenet,
  title   = {RescueNet: A High Resolution UAV Semantic Segmentation Dataset for Natural Disaster Damage Assessment},
  author  = {Rahnemoonfar, Maryam and Chowdhury, Tashnim and Murphy, Robin},
  journal = {Scientific Data},
  volume  = {10},
  pages   = {913},
  year    = {2023}
}
```

## License

Our code is released under the [MIT License](LICENSE). The RescueNet dataset is not included and has its own license and terms of use.
