# FLAME-TS: UAV Wildfire Segmentation

## 1. Project Overview

FLAME-TS is a UAV wildfire segmentation project that adapts a
teacher--student learning methodology to the **FLAME 3 Computer Vision
Subset (Sycan Marsh)**.

The project is based on the WACV 2025 research paper:

**Detecting Wildfires on UAVs with Real-time Segmentation Trained by
Larger Teacher Models**

The primary objective is to generate segmentation pseudo-labels using
thermal-derived bounding boxes and the Segment Anything Model (SAM), and
subsequently train a lightweight PIDNet-S student model for RGB-based
wildfire segmentation.

### Proposed Pipeline

``` text
FLAME 3 RGB + Radiometric Thermal Images
                  |
                  v
       Thermal Temperature Thresholding
                  |
                  v
       Connected Component Analysis
                  |
                  v
       Weak Bounding Box Generation
                  |
                  v
          SAM ViT-B Teacher
                  |
                  v
        Pseudo Segmentation Masks
                  |
                  v
           PIDNet-S Student
                  |
                  v
          Fire Segmentation
```

**Important:** Thermal-derived regions are weak spatial prompts, not
ground-truth segmentation annotations. SAM-generated masks are
pseudo-labels and should not be treated as manually verified
segmentation ground truth.

------------------------------------------------------------------------

## 2. Research References

### Primary Research Paper

Pesonen et al., WACV 2025.

*Detecting Wildfires on UAVs with Real-time Segmentation Trained by
Larger Teacher Models.*

### Reference Implementation

[Official WACV
Implementation](https://gitlab.com/fgi_nls/public/wildfire-real-time-segmentation)

### Dataset

[FLAME 3 Computer Vision Subset -- Sycan
Marsh](https://www.kaggle.com/datasets/brycehopkins/flame-3-computer-vision-subset-sycan-marsh)

### Official FLAME 3 Processing Repository

[Flame-Data-Pipeline](https://github.com/BryceHopkins14/Flame-Data-Pipeline)

------------------------------------------------------------------------

## 3. Dataset Description

The project uses the FLAME 3 Computer Vision Subset collected at Sycan
Marsh, Oregon.

The dataset contains 738 image quartets.

  Category      Number of Samples
  ----------- -------------------
  Fire                        622
  No Fire                     116
  **Total**               **738**

Each sample consists of four corresponding files:

1.  Raw RGB image
2.  Corrected-FOV RGB image
3.  Thermal JPG image
4.  Radiometric Celsius TIFF image

### Image Properties

  Modality              Resolution    Format
  --------------------- ------------- --------
  Raw RGB               4000 × 3000   JPG
  Corrected-FOV RGB     640 × 512     JPG
  Thermal JPG           640 × 512     JPG
  Radiometric Thermal   640 × 512     TIFF

The corrected-FOV RGB images are used as the input to the PIDNet-S
student model.

Radiometric TIFF images contain per-pixel temperature values in Celsius
and are used to derive weak spatial supervision.

### Dataset Directory Structure

``` text
data/raw/FLAME 3 CV Dataset (Sycan Marsh)/
│
├── Fire/
│   ├── RGB/
│   │   ├── Raw/
│   │   └── Corrected FOV/
│   │
│   └── Thermal/
│       ├── Raw JPG/
│       └── Celsius TIFF/
│
└── No Fire/
    ├── RGB/
    │   ├── Raw/
    │   └── Corrected FOV/
    │
    └── Thermal/
        ├── Raw JPG/
        └── Celsius TIFF/
```

The original dataset is not included in this GitHub repository because
of its size. Download it separately and place it under `data/raw/`.

------------------------------------------------------------------------

## 4. Hardware and Development Environment

The project was developed and tested on the following hardware:

  Component            Specification
  -------------------- ------------------------------------
  Laptop               ASUS VivoBook 15 Pro OLED
  Processor            AMD Ryzen 7 5800HS
  CPU Cores            8 cores / 16 threads
  GPU                  NVIDIA GeForce RTX 3050 Laptop GPU
  GPU VRAM             4 GB
  RAM                  16 GB DDR4
  Operating System     Windows
  Python               3.11
  PyTorch              2.6.0+cu124
  Torchvision          0.21.0+cu124
  CUDA compatibility   12.7
  SciPy                1.17.1

### Environment Setup

Create a virtual environment:

``` powershell
python -m venv .venv
```

Activate it:

``` powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

``` powershell
python -m pip install -r requirements.txt
```

The current PyTorch dependency is specific to Windows, Python 3.11 and
CUDA 12.4. Other hardware configurations may require a different PyTorch
installation.

### Segment Anything Installation

The project uses Meta's Segment Anything implementation.

Install it using:

``` powershell
pip install git+https://github.com/facebookresearch/segment-anything.git
```

------------------------------------------------------------------------

## 5. Repository Structure

``` text
FLAME-TS/
│
├── configs/
│   ├── phase2_5_component_analysis.json
│   ├── phase2_75_box_design.json
│   └── thermal_analysis.json
│
├── models/
│   ├── model_utils.py
│   ├── pidnet.py
│   └── __init__.py
│
├── scripts/
│   ├── inspect_dataset.py
│   ├── analyze_thermal.py
│   ├── analyze_components.py
│   ├── analyze_box_design.py
│   ├── find_temporal_split.py
│   ├── create_split_manifest.py
│   ├── create_dev_split.py
│   ├── export_grouped_box_coordinates.py
│   ├── run_sam_pilot.py
│   ├── run_grouped_sam_pilot.py
│   ├── generate_sam_pseudolabels.py
│   ├── flame3_pidnet_dataset.py
│   ├── pidnet_loss.py
│   ├── train_pidnet.py
│   ├── evaluate_thresholds.py
│   ├── diagnose_pidnet.py
│   ├── visualize_test_predictions.py
│   ├── diagnose_pseudolabel_area.py
│   ├── create_pseudolabel_review_sheet.py
│   ├── create_flagged_pseudolabel_review.py
│   └── initialize_pseudolabel_manual_review.py
│
├── reports/
│   ├── phase1/
│   ├── phase2/
│   ├── phase2_5/
│   ├── phase2_75/
│   ├── phase3_sam_pilot/
│   ├── phase3_grouped_sam_pilot/
│   ├── phase3_split/
│   ├── phase3_pseudolabels/
│   ├── pseudolabel_quality_review/
│   └── pidnet_test_diagnostic/
│
├── data/
│   └── raw/                  # Download separately
│
├── checkpoints/              # Download separately
│
├── pretrained_models/        # Download separately
│
├── requirements.txt
├── .gitignore
└── README.md
```

------------------------------------------------------------------------

## 6. Experimental Phases

### Phase 1: Dataset Inspection

**Objective:** Understand the dataset structure, verify modality pairing
and inspect image properties.

Implemented:

-   Dataset directory inspection.
-   Image metadata extraction.
-   Quartet pairing validation.
-   RGB and thermal image dimension verification.
-   Radiometric TIFF temperature analysis.
-   Timestamp extraction and analysis.

Generated artifacts:

``` text
scripts/inspect_dataset.py

reports/phase1/
├── dataset_tree.txt
├── image_metadata.csv
├── quartet_manifest.csv
└── group_identifier_report.json
```

Key findings:

-   738 complete image quartets.
-   2,952 total files.
-   No missing modalities.
-   No invalid quartets.
-   No duplicate content hashes.
-   Corrected RGB images have a resolution of 640 × 512.
-   Radiometric TIFF images contain float32 temperature values.

### Phase 2: Thermal Analysis

**Objective:** Identify suitable thermal thresholds for distinguishing
fire-related regions from background.

Tested thresholds:

-   40°C
-   60°C
-   80°C
-   100°C
-   150°C
-   200°C

Eight-connected component analysis was used to investigate the spatial
distribution of threshold-exceeding pixels.

Key findings:

  Threshold     Fire Samples Detected   No Fire Samples Detected
  ----------- ----------------------- --------------------------
  40°C                        622/622                      7/116
  60°C                        622/622                      0/116
  80°C                        622/622                      0/116
  100°C                       622/622                      0/116
  150°C                       621/622                      0/116
  200°C                       538/622                      0/116

The candidate threshold range was narrowed to 60--100°C.

Generated artifacts:

``` text
scripts/analyze_thermal.py

reports/phase2/
```

### Phase 2.5: Connected Component Filtering

**Objective:** Remove small thermal regions and identify suitable
component-filtering configurations.

Experiment configurations:

  Parameter                Values
  ------------------------ -------------------------------
  Thermal thresholds       60°C, 80°C, 100°C
  Minimum component area   10, 50, 100, 500, 1000 pixels
  Connectivity             8-connected

Three configurations were selected for further comparison:

  -----------------------------------------------------------------------
  Configuration     Fire Samples with Valid Regions No Fire Valid Regions
  ----------------- ------------------------------- ---------------------
  60°C + 100 pixels                         610/622                     0

  80°C + 50 pixels                          612/622                     0

  100°C + 10 pixels                         620/622                     0
  -----------------------------------------------------------------------

Generated artifacts:

``` text
scripts/analyze_components.py

reports/phase2_5/
```

### Phase 2.75: Bounding Box Design

**Objective:** Compare different methods of converting thermal connected
components into SAM bounding box prompts.

Three strategies were investigated:

1.  Largest-component bounding box
2.  Union bounding box
3.  Spatially grouped bounding boxes

Spatial grouping was tested with distances of 10, 25 and 50 pixels.

#### Final Strategy Selection

**Primary strategy: Largest-component bounding box**

**Secondary strategy: Grouped bounding boxes with 25-pixel grouping
distance**

Reasoning:

-   Largest-component boxes produced cleaner and more conservative
    prompts.
-   Grouped boxes could capture multiple spatially separated fire
    regions.
-   Grouped boxes also introduced additional background leakage.
-   Union boxes frequently enclosed excessive background areas.

Generated artifacts:

``` text
scripts/analyze_box_design.py
scripts/export_grouped_box_coordinates.py

reports/phase2_75/
├── box_strategy_metrics.csv
├── box_strategy_summary.csv
├── box_design_report.json
└── grouped_box_coordinates.csv
```

### Phase 3: SAM Teacher and Pseudo-Label Generation

**Objective:** Use thermal-derived bounding boxes to prompt SAM and
generate RGB segmentation pseudo-labels.

#### SAM Model Selection

The original WACV paper used SAM ViT-H.

However, the available GPU has only 4 GB VRAM.

Measured peak GPU memory requirements:

  SAM Model     Peak VRAM Feasibility
  ----------- ----------- --------------
  ViT-H         5.604 GiB Not feasible
  ViT-L         4.298 GiB Not feasible
  ViT-B         2.705 GiB Feasible

Therefore, SAM ViT-B was selected.

This is a hardware-driven adaptation of the original paper, not an exact
reproduction.

#### Pilot Experiments

A 24-sample pilot was conducted to examine SAM output quality across
different fire conditions.

The pilot included:

-   Easy fire regions
-   Weak fire regions
-   Fragmented fire regions
-   Multiple fire regions
-   Border-touching fire regions
-   No Fire control samples

A grouped-box pilot was also conducted using five representative
samples.

The final prompt-strategy decision was:

-   Primary: Largest-component box.
-   Secondary ablation: Grouped-25-pixel boxes.

#### Final Pseudo-Label Configuration

  Parameter                Value
  ------------------------ --------------------------
  RGB input                Corrected-FOV RGB
  Thermal input            Radiometric Celsius TIFF
  Thermal threshold        80°C
  Minimum component area   50 pixels
  Connectivity             8-connected
  Bounding box strategy    Largest component
  Teacher model            SAM ViT-B
  Device                   CUDA

#### Pseudo-Label Generation Results

  Category                                     Count
  ------------------------------------------ -------
  Successful Fire SAM masks                      612
  Fire samples without valid thermal boxes        10
  No Fire explicit background masks              116
  Total usable pseudo-labels                     728
  Processing failures                              0

No Fire samples without valid thermal boxes were assigned explicit
all-zero background masks.

Fire samples without valid thermal boxes were excluded from pseudo-label
training.

Generated artifacts:

``` text
scripts/generate_sam_pseudolabels.py

reports/phase3_pseudolabels/full/
├── metadata.csv
├── summary.json
├── summary_by_split.json
├── train/
├── validation/
└── test/
```

The generated masks are excluded from Git because of their size. They
must be transferred separately if another developer needs to continue
training without regenerating them.

**Scope note:** The full pseudo-label generation summary above describes
the original dataset-wide generation run. The later quality-diagnostic
run examined 521 successful Fire pseudo-labels in the
train/development-validation partitions (427 train and 94 validation).
These counts refer to different stages/scopes and should not be added
together or interpreted as a replacement for the original generation
totals.

### Phase 3.5: Pseudo-Label Quality Diagnostics and Manual Review

**Objective:** Examine whether SAM masks retain plausible portions of
the thermal candidate regions and identify samples that may need manual
inspection. This phase is diagnostic only; it does not automatically
modify pseudo-labels.

The diagnostic script compares the saved thermal candidate masks with
the corresponding SAM-generated masks. It calculates mask areas and the
fraction of the thermal candidate area retained by SAM.

Diagnostic population:

  Partition      Successful Fire samples
  ------------ -------------------------
  Train                              427
  Validation                          94
  **Total**                      **521**

Observed aggregate statistics:

  Measure                                        Train   Validation
  ------------------------------------------ --------- ------------
  Mean thermal candidate area (% of image)     2.5863%      1.1737%
  Mean SAM mask area (% of image)              0.8366%      0.3525%
  Pooled SAM-to-thermal area ratio              32.35%       30.03%

The diagnostic flagged samples using two criteria: low SAM retention
relative to the thermal candidate region and very small SAM mask area.
The flags are review indicators, not proof that a mask is incorrect.

  Diagnostic finding                                            Count
  ----------------------------------------------------------- -------
  Samples retaining less than 10% of thermal candidate area        36
  Samples with SAM area below 0.1% of the image                    92
  Unique samples flagged across both criteria                     113
  Samples flagged by both criteria                                 15

No empty SAM masks were found among the examined successful Fire
samples, and no candidate-nonempty/SAM-empty cases were observed.

#### Targeted visual review

A review-sheet workflow was created to inspect flagged samples in
focused groups. The 113 unique flagged samples were organized as
follows:

  Review group                  Samples
  --------------------------- ---------
  Both flags                         15
  Retention-ratio flag only          21
  Small-area flag only               77
  **Total unique samples**      **113**

The 15 samples in the overlap group received a preliminary visual
inspection. The observations include possible under-segmentation,
smoke-obscured flame boundaries, uncertain visible-flame extent, and
possible thermal false positives. These are subjective preliminary
observations, not verified ground-truth labels.

A manual-review annotation file was initialized for these 15 samples. At
the time of this README update, all 15 entries remain **UNREVIEWED**; no
correction decisions have been finalized and no pseudo-label masks have
been changed.

Generated artifacts:

``` text
scripts/diagnose_pseudolabel_area.py
scripts/create_pseudolabel_review_sheet.py
scripts/create_flagged_pseudolabel_review.py
scripts/initialize_pseudolabel_manual_review.py

reports/pseudolabel_quality_review/
├── area_statistics.csv
├── area_summary.json
├── area_histogram.png
├── flagged_samples/
│   ├── reviewed_samples.csv
│   ├── overlap_both_flags/
│   ├── ratio_only/
│   └── area_only/
└── manual_review/
    ├── review_annotations.csv
    └── review_summary.json
```

The diagnostic and review artifacts are not equivalent to corrected
annotations. Any future manual correction must be recorded separately
and followed by a controlled retraining experiment.

------------------------------------------------------------------------

## 7. Dataset Splitting

The original split was designed to preserve temporal structure while
ensuring both classes were represented.

### Original Frozen Split

  Split            Total      Fire   No Fire
  ------------ --------- --------- ---------
  Train              517       435        82
  Validation         111        95        16
  Test               110        92        18
  **Total**      **738**   **622**   **116**

The split manifest is:

``` text
reports/phase3_split/split_manifest.csv
```

### Representative Development Split

During training analysis, the original validation set was found to
contain substantially smaller fire regions than the training set.

To investigate this distribution mismatch, a representative development
split was created from the original training data.

The original validation and test sets were left untouched.

  Split                      Total Manifest Samples   Fire   No Fire
  ------------------------ ------------------------ ------ ---------
  Train development                             440    370        70
  Development validation                         77     65        12

After excluding Fire samples without valid SAM masks:

-   Effective training samples: 433.
-   Effective development samples: 76.

Generated artifacts:

``` text
scripts/create_split_manifest.py
scripts/create_dev_split.py

reports/phase3_split/
├── split_manifest.csv
├── split_summary.json
├── dev_manifest.csv
└── train_dev_manifest.csv
```

**Important:** The original test set is frozen. Do not modify it or use
it for model selection or threshold tuning.

------------------------------------------------------------------------

## 8. PIDNet-S Student Model

**Objective:** Train a lightweight RGB segmentation model using
SAM-generated pseudo-labels.

The student architecture is PIDNet-S, adapted from the official WACV
reference implementation.

### Model Configuration

  Parameter                    Value
  ---------------------------- ---------------------------
  Architecture                 PIDNet-S
  Parameters                   7,623,393
  Input channels               3
  Output classes               1
  Input resolution             640 × 512
  Training output resolution   80 × 64 before upsampling
  Training initialization      ImageNet pretrained

The model uses three training outputs:

-   Auxiliary semantic output.
-   Main semantic output.
-   Boundary output.

### Dataset Loader

Implemented in:

``` text
scripts/flame3_pidnet_dataset.py
```

The loader:

-   Reads corrected-FOV RGB images.
-   Reads SAM-generated pseudo-label masks.
-   Normalizes RGB images using ImageNet mean and standard deviation.
-   Generates boundary targets using the WACV reference methodology.
-   Excludes Fire samples without valid pseudo-labels.
-   Retains explicit all-zero No Fire masks.

### Loss Function

Implemented in:

``` text
scripts/pidnet_loss.py
```

The loss follows the released WACV implementation:

-   Auxiliary semantic loss.
-   Main semantic loss.
-   Boundary loss.
-   Boundary-aware semantic loss.

The combined loss is:

``` text
Total Loss =
    0.4 × Auxiliary Semantic Loss
  + 20  × Main Semantic Loss
  + 1   × Boundary Loss
  + 1   × Boundary-aware Semantic Loss
```

Semantic loss uses binary cross-entropy with positive class weight 2.5.

Boundary loss uses class-balanced weighted binary cross-entropy with
coefficient 20.

The boundary-aware semantic loss uses a predicted boundary threshold of
0.8.

### Training Configuration

  Parameter              Value
  ---------------------- ------------------------------
  Optimizer              AdamW
  Learning rate          0.0001
  Weight decay           0.01
  Batch size             2
  Epochs                 40
  Random seed            42
  Initialization         ImageNet pretrained PIDNet-S
  Checkpoint selection   Development IoU

Training script:

``` text
scripts/train_pidnet.py
```

------------------------------------------------------------------------

## 9. Training and Evaluation Results

### Development Results

The best development checkpoint was obtained at epoch 39.

  Metric                         Result
  --------------------------- ---------
  Best epoch                         39
  Development IoU               0.33844
  Development Dice              0.40009
  Training IoU at epoch 39      0.72575
  Training Dice at epoch 39     0.81753

The gap between training and development performance indicates
overfitting.

These development IoU/Dice values are historical training logs from the
previous all-sample per-image metric, where both-empty images received a
score of 1. They are not directly comparable with the validation-only
report below and should not be read as Fire-only performance.

### Frozen Test Results

The epoch-39 checkpoint was evaluated on the original frozen test set at
the predetermined 0.5 threshold. These historical test results are
retained as a frozen baseline and must not be used to select a threshold
or checkpoint.

  Metric                                      Result
  ---------------------------------------- ---------
  Test samples                                   109
  Overall IoU                                0.17045
  Overall Dice                               0.17409
  Fire-only IoU                              0.00637
  Fire-only Dice                             0.01072
  Fire samples with empty predictions          48/91
  No Fire samples with empty predictions       18/18

### Interpretation

The overall test metrics are misleading because empty predictions on No
Fire samples receive perfect IoU and Dice when both prediction and
target are empty.

The Fire-only IoU of approximately 0.0064 indicates a severe
generalization failure.

The model performs substantially worse on the frozen test set than on
the development split.

Therefore, the current PIDNet-S checkpoint should be considered an
unsuccessful generalization baseline, not a completed wildfire
segmentation solution.

### Validation-Only Threshold Selection

Use the development manifest created from the original training
partition:

``` text
reports/phase3_split/dev_manifest.csv
```

`scripts/evaluate_thresholds.py` only accepts the `dev` or `validation`
split tags; `test` is not an allowed selection split. The default
command below reads `dev_manifest.csv` with the `dev` tag, uses the
existing `best.pt` checkpoint without changing it, selects the threshold
with the highest Fire-only Dice, and writes all candidate metrics to
`reports/pidnet_dev_evaluation.json`. Ties prefer a threshold closest to
0.5, then the higher threshold.

The report keeps metrics separate:

-   Fire-only per-image IoU and Dice.
-   No Fire image-level false-positive rate (any predicted foreground)
    and pixel-level false-positive rate.
-   Global pixel precision, recall, IoU, and Dice from aggregate
    TP/FP/FN/TN counts.
-   Per-image macro IoU and Dice, excluding only both-empty image pairs.
-   Empty ground-truth, empty-prediction, and both-empty counts, overall
    and by label.

Global pixel IoU/Dice do not count true negatives, so correct empty No
Fire pixels cannot increase Fire segmentation scores. Both-empty images
are excluded from per-image means and reported separately. An empty
target with a non-empty prediction remains a zero-scoring per-image
false positive.

For the current epoch-39 checkpoint, the dev-only run selected threshold
0.2 by Fire-only Dice (0.29278). At that threshold, Fire-only IoU was
0.21368 and the No Fire image-level false-positive rate was 0/12. The
complete metrics are in `reports/pidnet_dev_evaluation.json`.

#### Development-set evaluation summary

  Metric                                                   Result
  ---------------------------------------------- ----------------
  Development samples evaluated                                76
  Fire / No Fire samples                                  64 / 12
  Selected threshold                                          0.2
  Threshold selection criterion                    Fire-only Dice
  Fire-only IoU at selected threshold                     0.21368
  Fire-only Dice at selected threshold                    0.29278
  No Fire images with any predicted foreground               0/12
  Global pixel IoU                                        0.28213
  Global pixel Dice                                       0.44009
  Global pixel precision                                  0.48527
  Global pixel recall                                     0.40261

These values use the newer evaluation protocol and are not directly
interchangeable with the historical development IoU/Dice values reported
earlier in this README. The historical values were retained for
traceability.

Run from the repository root in PowerShell:

``` powershell
.\.venv\Scripts\python.exe scripts\evaluate_thresholds.py --manifest reports\phase3_split\dev_manifest.csv --split dev --checkpoint checkpoints\pidnet_flame3\best.pt --selection-metric fire_dice --output reports\pidnet_dev_evaluation.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

To select using Fire-only IoU instead, set
`--selection-metric fire_iou`. The script records the resolved manifest
and checkpoint paths, checkpoint epoch, candidate thresholds, selection
metric, device, and results in its JSON output. It does not evaluate the
frozen test manifest.

### Latest frozen-test diagnostic

After development-only threshold selection, the epoch-39 checkpoint was
also evaluated on the frozen test manifest for reporting/diagnostic
purposes. The test manifest contains 110 entries (92 Fire and 18 No
Fire), while the evaluation run processed 109 samples (91 Fire and 18 No
Fire). This one-sample discrepancy remains unresolved and must be
checked before treating the evaluation as a complete representation of
the manifest.

The test threshold sweep reported the following best values:

  Metric                 Best reported value   Threshold
  -------------------- --------------------- -----------
  Overall pixel IoU                 0.177616         0.2
  Overall pixel Dice                0.185782         0.2
  Fire-only IoU                     0.020092         0.1
  Fire-only Dice                    0.032704         0.1

**Important interpretation:** The overall best metrics and Fire-only
best metrics occur at different thresholds. They must not be combined
into one single-threshold result. The test sweep is a diagnostic report
only; it must not be used to choose the operating threshold, select a
checkpoint, or guide further model tuning. The operating threshold
remains the one selected using development data (0.2 by Fire-only Dice)
unless a new development-only experiment changes it.

The very low Fire-only test scores continue to indicate poor
generalization. The diagnostic work has improved the evaluation and
pseudo-label inspection process, but it has **not demonstrated an
improvement in final test-set segmentation accuracy**.

------------------------------------------------------------------------

## 10. Known Limitations

1.  The dataset contains only 738 samples from a single geographical
    region.
2.  Thermal thresholding provides weak spatial supervision rather than
    pixel-level ground truth.
3.  SAM-generated masks are not manually verified segmentation
    annotations.
4.  SAM can under-cover weak or fragmented fire regions.
5.  SAM can include background vegetation when prompted with imperfect
    thermal boxes.
6.  Fire regions occupy a small fraction of the image.
7.  Training, development and test fire-region distributions differ.
8.  The current PIDNet-S model exhibits substantial overfitting.
9.  Frozen test Fire-only segmentation performance is extremely poor.
10. Pseudo-label area diagnostics suggest SAM masks retain only about
    30--32% of the pooled thermal candidate area; this is a review
    signal and does not by itself establish under-segmentation.
11. The targeted manual-review set has preliminary observations only;
    all initialized review entries remain unreviewed and no masks have
    been corrected.
12. The frozen test manifest/evaluation count discrepancy (110 manifest
    entries versus 109 evaluated samples) remains unresolved.
13. The current model is not ready for deployment or claims of
    successful generalization.

------------------------------------------------------------------------

## 11. Next Steps

The next developer should continue from the current baseline rather than
restart the project.

### Immediate Tasks

1.  Complete and document the manual review of the 15 overlap-flagged
    pseudo-label samples; then review the remaining flagged samples as
    time permits.
2.  Resolve the 110-versus-109 frozen-test manifest/evaluation
    discrepancy.
3.  Complete qualitative inspection of representative frozen-test Fire
    predictions.
4.  Identify whether failures are associated with fire size, scene
    characteristics, or pseudo-label quality.
5.  Compare SAM pseudo-labels with PIDNet predictions and manually
    reviewed masks.
6.  Investigate training, development and test distribution differences.
7.  Examine the effect of small foreground regions and class imbalance.

### Further Experiments

1.  Complete manual review and, only where justified, create a
    separately versioned corrected pseudo-label set.
2.  Investigate pseudo-label quality filtering without silently changing
    existing masks.
3.  Investigate training augmentation and sampling strategies.
4.  Investigate loss weighting and foreground learning.
5.  Evaluate alternative training configurations using development data.
6.  Compare each experiment against the epoch-39 baseline using the same
    evaluation protocol.
7.  Retrain only after documenting any annotation/configuration changes.
8.  Evaluate the final selected model on the frozen test set only after
    development decisions are complete.

Do not tune thresholds or select checkpoints based on frozen test
performance.

------------------------------------------------------------------------

## 12. Important Files for Continuation

  -----------------------------------------------------------------------------------------------------
  Purpose                   File
  ------------------------- ---------------------------------------------------------------------------
  Dataset inspection        `scripts/inspect_dataset.py`

  Thermal analysis          `scripts/analyze_thermal.py`

  Component analysis        `scripts/analyze_components.py`

  Box strategy analysis     `scripts/analyze_box_design.py`

  Split creation            `scripts/create_split_manifest.py`

  Development split         `scripts/create_dev_split.py`

  SAM pseudo-label          `scripts/generate_sam_pseudolabels.py`
  generation                

  PIDNet dataset loader     `scripts/flame3_pidnet_dataset.py`

  PIDNet loss               `scripts/pidnet_loss.py`

  PIDNet training           `scripts/train_pidnet.py`

  Threshold evaluation      `scripts/evaluate_thresholds.py`

  Test visualization        `scripts/visualize_test_predictions.py`

  Pseudo-label area         `scripts/diagnose_pseudolabel_area.py`
  diagnostics               

  Pseudo-label review       `scripts/create_pseudolabel_review_sheet.py`
  sheets                    

  Flagged-sample review     `scripts/create_flagged_pseudolabel_review.py`
  sheets                    

  Manual-review             `scripts/initialize_pseudolabel_manual_review.py`
  initialization            

  PIDNet architecture       `models/pidnet.py`

  Dataset manifest          `reports/phase1/quartet_manifest.csv`

  Box strategy metrics      `reports/phase2_75/box_strategy_metrics.csv`

  Frozen split manifest     `reports/phase3_split/split_manifest.csv`

  Development manifest      `reports/phase3_split/dev_manifest.csv`

  SAM metadata              `reports/phase3_pseudolabels/full/metadata.csv`

  Pseudo-label area         `reports/pseudolabel_quality_review/area_statistics.csv`
  statistics                

  Flagged sample index      `reports/pseudolabel_quality_review/flagged_samples/reviewed_samples.csv`

  Manual-review annotations `reports/pseudolabel_quality_review/manual_review/review_annotations.csv`

  Dev evaluation            `reports/pidnet_dev_evaluation.json`
  -----------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 13. Reproducibility and Handoff Notes

Before continuing:

-   Download the FLAME 3 dataset separately.
-   Install dependencies using `requirements.txt`.
-   Download the SAM ViT-B checkpoint.
-   Download the PIDNet-S ImageNet pretrained checkpoint.
-   Transfer the generated SAM pseudo-label masks separately if they are
    to be reused.
-   Transfer the epoch-39 PIDNet checkpoint separately if it is to be
    used as the baseline.
-   Preserve the original frozen split manifest.
-   Keep all new experiments separate from previous reports.
-   Record the configuration and metrics for every experiment.
-   Do not report development metrics as test metrics.
-   Do not treat SAM pseudo-labels as ground truth.

**Current project status:** Thermal analysis, weak bounding-box design,
SAM pseudo-label generation, dataset preparation, initial PIDNet-S
training, development-only threshold selection, and pseudo-label quality
diagnostics have been completed. A targeted review workflow has been
initialized, but the review is not complete and no pseudo-label
corrections or retraining have been performed. The current model still
has a serious test-set generalization problem. The diagnostic
improvements strengthen the project's analysis and reproducibility; they
do not yet demonstrate improved segmentation accuracy.

------------------------------------------------------------------------

## 14. Acknowledgements

This project builds upon the FLAME 3 dataset and adapts the
teacher--student wildfire segmentation methodology presented in the WACV
2025 research paper.

-   FLAME 3 dataset and official processing pipeline.
-   Meta Segment Anything Model.
-   PIDNet architecture and WACV reference implementation.
