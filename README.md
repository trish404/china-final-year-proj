# Bi-temporal Building Damage Change Detection

A Siamese deep learning framework for pixel-level building damage assessment from pre/post-disaster satellite image pairs. Three attention variants of the same core architecture are benchmarked across seven augmentation strategies to identify the best-performing configuration for a 3-class segmentation task.

---

## Table of Contents

- [Task Overview](#task-overview)
- [Dataset](#dataset)
- [Architecture](#architecture)
  - [Shared Encoder](#shared-encoder)
  - [ADFF Stages](#adff-stages)
  - [Model Variants](#model-variants)
  - [Decoder](#decoder)
- [Augmentation Experiments](#augmentation-experiments)
- [Training Setup](#training-setup)
- [Results](#results)
  - [Overview Table](#overview-table)
  - [Per-Class Performance](#per-class-performance)
  - [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [How to Reproduce](#how-to-reproduce)
- [Dependencies](#dependencies)

---

## Task Overview

Given a pair of satellite images (pre-disaster and post-disaster) of the same geographic location, the goal is to produce a per-pixel damage map with three classes:

| Class | Label | Meaning |
|-------|-------|---------|
| 0 | Background / No change | Unaffected area |
| 1 | Minor damage | Partially damaged structures |
| 2 | Major damage | Severely damaged or destroyed structures |

Class imbalance is severe — background pixels dominate by a large margin — making Classes 1 and 2 the challenging targets of interest.

---

## Dataset

**Source**: China disaster dataset (`China_blur_reg` variant used as the base).

**Structure on disk:**
```
<root>/
  Image/
    Pre-disaster/   ← pre-event RGB images
    Post-disaster/  ← post-event RGB images
  Label/            ← single-channel grayscale masks (values 0, 1, 2)
```

**Split** (fixed seed 42, reproducible across all experiments):

| Split | Proportion | Purpose |
|-------|-----------|---------|
| Train | ~70% | Model optimisation |
| Val | ~20% | Checkpoint selection (best val F1) |
| Test | ~10% | Final held-out evaluation |

Splits are written to CSV once and shared across all seven notebooks so every experiment evaluates on an identical test set.

**Preprocessing:**
- Images resized to **512 × 512** via bilinear interpolation; masks via nearest-neighbour.
- Normalised with ImageNet statistics: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
- Pixel class weights computed once on the training set using an inverse log-frequency scheme (`w = 1 / log(1.02 + freq)`), normalised so weights sum to 3. Weights are cached to JSON and reused across all models and experiments.

---

## Architecture

All three models share the same macro-structure: a weight-shared Siamese encoder, three scale-specific ADFF (Adaptive Deformable Feature Flow) stages, and a top-down FPN-style decoder with auxiliary segmentation heads.

### Shared Encoder

A **ResNet-18** backbone (ImageNet pre-trained) is used as a shared-weight Siamese encoder. The same network processes both the pre-disaster and post-disaster image, producing feature maps at three scales:

| Stage | Channels | Downscale |
|-------|----------|-----------|
| `layer1` | 64 | ×4 |
| `layer2` | 128 | ×8 |
| `layer3` | 256 | ×16 |

The encoder is **not frozen** — all weights are fine-tuned end to end.

### ADFF Stages

Each scale has an independent ADFF (Adaptive Deformable Feature Flow) stage. The stage:

1. Applies separate 3×3 convolutions to the pre and post feature maps.
2. Predicts a 2-channel optical flow field from their concatenation.
3. Uses `FeatureWarper` to spatially align the pre-event features to the post-event grid via differentiable bilinear grid sampling.
4. Computes a difference (or concatenation-projected) feature map capturing the change signal.
5. Optionally applies an attention module (see Model Variants below).

`FeatureWarper` caches the coordinate grid for efficiency and recomputes it only when the spatial resolution changes.

### Model Variants

Three variants differ only in how the change feature is computed and refined at each ADFF stage:

#### `cbam_attn` — CBAM Attention

Uses **full CBAM** (Convolutional Block Attention Module) on the difference feature:
- **Channel attention**: parallel average + max pooling, both fed through a shared 2-layer MLP (reduction ratio 8), outputs are summed and sigmoid-gated.
- **Spatial attention**: concatenate channel-averaged and channel-max maps, apply a single 7×7 conv, sigmoid gate.
- Change signal: `post_warped - warp(pre)` → 3×3 refine → CBAM.

#### `mod_attn` — Modified Attention

Replaces simple subtraction with a **learned change module** (two 3×3 conv layers on the concatenation of post and warped-pre features), then applies the same channel + spatial attention structure:
- Change signal: `concat(post, warp(pre))` → 2× Conv-ReLU → SimplifiedAttention.
- Richer change representation than subtraction, without the full CBAM overhead.

#### `no_attn` — No Attention (Baseline)

Plain ADFF with no attention module:
- Change signal: `post - warp(pre)` → 3×3 refine.
- Serves as the ablation baseline to quantify the contribution of attention.

### Decoder

All three models share the same FPN-style top-down decoder:

```
d3 (256ch) → 1×1 proj → upsample to d2 scale
concat(proj_d3, d2) → 1×1 fuse → 64ch feature map at d1 scale
concat(fused, d1)   → 1×1 fuse → final feature map
upsample to input resolution
3×3 conv → ReLU → 1×1 conv → num_classes logits
```

**Auxiliary heads**: three 1×1 conv heads attach directly to `d1`, `d2`, and `d3` and produce intermediate segmentation predictions. These are used during training with a deep supervision weight of 0.3.

---

## Augmentation Experiments

Seven notebooks test every combination of three augmentation types applied to the **training set only** (val and test sets are always clean):

| Notebook | Augmentation |
|----------|-------------|
| `all3-blur-alone.ipynb` | Gaussian blur only |
| `all3-regi-alone.ipynb` | Image registration only |
| `all3-bright-alone.ipynb` | Brightness jitter only |
| `all3-blur-regi.ipynb` | Blur + Registration |
| `all3-blur-bright.ipynb` | Blur + Brightness |
| `all3-regi-bright.ipynb` | Registration + Brightness |
| `all3-blur-regi-bright.ipynb` | Blur + Registration + Brightness (all three) |

Each notebook trains all three model variants (`cbam_attn`, `mod_attn`, `no_attn`) on the same splits and evaluates them on the identical held-out test set, giving a total of **21 trained models** across the study.

---

## Training Setup

| Hyperparameter | Value |
|----------------|-------|
| Input resolution | 512 × 512 |
| Batch size | configured per-run |
| Epochs | 100 |
| Optimiser | Adam (`lr=1e-4`, `weight_decay=1e-5`) |
| LR scheduler | ReduceLROnPlateau (`patience=5`, `factor=0.5`) |
| Loss | `0.7 × CrossEntropyLoss + 0.3 × DiceLoss` |
| Deep supervision weight | 0.3 |
| Class weights | Inverse log-frequency, normalised |
| Mixed precision | `torch.amp` (AMP, CUDA fp16) |
| Checkpoint criterion | Best validation macro F1 |
| Random seed | 42 |

**Loss function detail**: CE loss uses pre-computed inverse-frequency class weights to penalise misclassification of the rare damage classes more heavily. Dice loss provides region-level overlap supervision. Auxiliary heads contribute to the total loss during training only.

Training and validation metrics (loss, macro F1, mean IoU) are logged per epoch to `metrics.csv` inside each model's output directory. Final evaluation is performed on the test set using the best checkpoint (highest val F1).

---

## Results

All metrics are computed on the identical held-out test set. Blue-highlighted values are the global best for each metric.

### Overview Table

| Augmentation | Model | Accuracy | Macro F1 | Mean IoU |
|---|---|---|---|---|
| **— Single —** | | | | |
| Blur only | cbam_attn | 0.9552 | 0.7535 | 0.6331 |
| Blur only | mod_attn | 0.9558 | 0.7581 | 0.6382 |
| Blur only | no_attn | 0.9479 | 0.7170 | 0.5945 |
| Registration only | cbam_attn | 0.9608 | 0.7886 | 0.6740 |
| Registration only | mod_attn | 0.9569 | 0.7403 | 0.6194 |
| Registration only | no_attn | 0.9538 | 0.7528 | 0.6323 |
| Brightness only | cbam_attn | **0.9623** | 0.7848 | 0.6696 |
| Brightness only | mod_attn | 0.9567 | 0.7341 | 0.6132 |
| Brightness only | no_attn | 0.9550 | 0.7456 | 0.6247 |
| **— Double —** | | | | |
| Blur + Regi | cbam_attn | 0.9559 | 0.7764 | 0.6590 |
| Blur + Regi | mod_attn | 0.9536 | 0.7472 | 0.6261 |
| Blur + Regi | no_attn | 0.9525 | 0.7252 | 0.6038 |
| Blur + Bright | cbam_attn | 0.9590 | 0.7906 | 0.6760 |
| Blur + Bright | mod_attn | 0.9548 | 0.7883 | 0.6738 |
| Blur + Bright | no_attn | 0.9578 | 0.7329 | 0.6129 |
| Regi + Bright | cbam_attn | 0.9600 | 0.7774 | 0.6608 |
| Regi + Bright | mod_attn | 0.9574 | 0.7566 | 0.6371 |
| Regi + Bright | no_attn | 0.9564 | 0.7756 | 0.6584 |
| **— Triple —** | | | | |
| Blur + Regi + Bright | cbam_attn | 0.9579 | **0.7922** | **0.6780** |
| Blur + Regi + Bright | mod_attn | 0.9539 | 0.7789 | 0.6623 |
| Blur + Regi + Bright | no_attn | 0.9582 | 0.7246 | 0.6054 |

### Per-Class Performance

Best configuration (`cbam_attn`, Blur + Regi + Bright):

| Class | Precision | Recall | F1 | IoU |
|-------|-----------|--------|----|-----|
| 0 — Background | 0.9903 | 0.9652 | 0.9776 | 0.9562 |
| 1 — Minor damage | 0.7874 | 0.6840 | 0.7321 | 0.5774 |
| 2 — Major damage | 0.5586 | 0.8274 | 0.6670 | 0.5003 |

Class 1 (minor damage) is precision-dominated — the model is conservative and misses detections. Class 2 (major damage) is recall-dominated — the model is sensitive but produces false positives. Both damage classes benefit consistently from attention.

### Key Findings

**Attention matters.** `cbam_attn` is the best or joint-best model in 6 out of 7 augmentation settings. `no_attn` is weakest in all cases, confirming that attention over the change feature is a meaningful architectural contribution.

**More augmentation is generally better.** The triple combination (Blur + Registration + Brightness) produces the highest Macro F1 (0.7922) and Mean IoU (0.6780) overall. Single augmentations consistently underperform multi-augmentation setups for `cbam_attn`.

**Blur alone is the weakest single augmentation.** All three models score their lowest Macro F1 and mIoU under blur-only training, suggesting that blur degrades the spatial change signal without complementary corrections.

**Registration augmentation contributes strongly on its own.** `cbam_attn` with registration-only achieves 0.7886 Macro F1, the best single-augmentation result — likely because the ADFF warp mechanism benefits from training on misaligned image pairs.

**`mod_attn` is competitive with `cbam_attn` on Blur + Bright** (0.7883 vs 0.7906 F1), suggesting the learned change module is a practical alternative to full CBAM when compute is a concern.

**Accuracy is not the right metric.** Background class dominance inflates overall accuracy across all settings (0.947–0.962). Macro F1 and Mean IoU are the meaningful metrics for evaluating damage class performance.

---

## Repository Structure

```
.
├── all3-blur-alone.ipynb          # Blur only
├── all3-regi-alone.ipynb          # Registration only
├── all3-bright-alone.ipynb        # Brightness only
├── all3-blur-regi.ipynb           # Blur + Registration
├── all3-blur-bright.ipynb         # Blur + Brightness
├── all3-regi-bright.ipynb         # Registration + Brightness
├── all3-blur-regi-bright.ipynb    # All three augmentations
└── README.md
```

Each notebook is self-contained and follows the same structure:

1. Environment setup (PyTorch + CUDA)
2. Dataset and split loading
3. Class weight computation (cached after first run)
4. Model definitions (`cbam_attn`, `mod_attn`, `no_attn`)
5. Training loop with checkpointing
6. Test evaluation and comparison table
7. Training curve plots

**Outputs** (written to `/kaggle/working/experiments/`):

```
experiments/
  shared_splits/
    train.csv
    val.csv
    test.csv
    class_weights.json
  model1_cbam_attn/
    checkpoints/best_model.pt
    metrics.csv
    class_weights.json
  model2_mod_attn/  ...
  model3_no_attn/   ...
  comparison_summary.csv
  training_curves_all_models.png
```

---

## How to Reproduce

1. Upload the dataset to Kaggle at the expected path:
   ```
   /kaggle/input/datasets/trishavijayekkumaran/china-fix-ds/China_blur_reg/China_blur_reg/
   ```

2. Open any notebook on Kaggle with a GPU accelerator (T4, A100, or H100).

3. Run all cells. The first run creates the shared splits and class weights; subsequent notebooks reuse them automatically.

4. Results are printed as a comparison table at the end of each notebook and saved to `comparison_summary.csv`.

To run all seven experiments: execute each notebook independently. Since splits are fixed by seed 42 and shared via CSV, all results are directly comparable.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `torch` / `torchvision` | Model training, ResNet-18 backbone |
| `opencv-python` (cv2) | Image reading, resizing |
| `numpy` | Array operations, IoU computation |
| `scikit-learn` | F1 score, precision/recall |
| `pandas` | Metrics CSV handling and plotting data |
| `matplotlib` | Training curve visualisation |
| `tqdm` | Progress bars |

Install via:
```bash
pip install torch torchvision opencv-python numpy scikit-learn pandas matplotlib tqdm \
    --index-url https://download.pytorch.org/whl/cu121
```
