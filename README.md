# Osteoporosis Prediction System: knee X-ray pilot

**Exploratory classification of dataset-labelled Normal and Osteoporosis knee radiographs.**

> This repository is an **exploratory research pilot, not a clinically validated diagnostic system**. The model reproduces the dataset's folder labels. Those labels are not confirmed by DXA. Do not use it for diagnosis, screening or any clinical decision.

## Research objective

The project asks two questions:
- Can a convolutional neural network separate Normal from Osteoporosis knee radiographs in a public dataset?
- How much of that apparent performance comes from dataset shortcuts, such as image resolution, acquisition format and burned-in markers, rather than from bone?

The longer-term aim is robust, uncertainty-aware osteoporosis risk classification. The later stages, listed under [Project status](#project-status-and-future-stages), have not started.

## Dataset

- **Source:** the [Multi-Class Knee Osteoporosis X-Ray Dataset](https://www.kaggle.com/datasets/mohamedgobara/multi-class-knee-osteoporosis-x-ray-dataset) on Kaggle.
- **Original classes:** Normal (780 files), Osteopenia (374) and Osteoporosis (793), 1,947 files in total.
- **Not included here:** the images themselves, and every processed or derived image. Download the dataset from Kaggle and check its licence terms. Place it at `archive (4)/OS Collected Data/<class>/` to rerun the pipeline.
- **Labels:** labels come from the dataset's class folders. No DXA T-scores, patient identifiers, site information or scanner metadata are available.

### Why the current experiments use Normal versus Osteoporosis only

The bias analysis in [Dataset_Bias_Analysis/dataset_training_recommendations.txt](Dataset_Bias_Analysis/dataset_training_recommendations.txt) found two problems with the full three-class data:
- **Class can be predicted from presentation alone.** A probe that sees only presentation features, and no bone, reached a balanced accuracy of 0.76 against 0.31 when the labels were permuted.
- **Osteopenia is confounded with acquisition.** Almost all Osteopenia images come in pixel formats that no other class uses, and 96 of them carry a 2× upsampling fingerprint. Every single-knee Osteopenia image comes from these Osteopenia-only formats.

Because of the second problem, a model could not tell Osteopenia from its acquisition pipeline. The pilot is therefore restricted to **single-knee Normal versus Osteoporosis** images:
- 155 Normal and 121 Osteoporosis images.
- 276 distinct radiographs, one representative per duplicate group.

## Workflow

| Stage | Code | What it does |
|---|---|---|
| 1. Dataset analysis | `dataset_analysis.py` | File inventory, formats, image dimensions, quality checks, and exact and perceptual duplicate detection |
| 2. Cleaning | `cleaning/` | Removes same-class exact duplicates (734 files) and label-conflicting exact duplicates (274) and perceptual duplicates (140). Groups near-duplicates into `split_group_id` clusters. Result: 799 files from 505 distinct radiographs. The original images are never modified. |
| 3. Bias analysis | `bias_analysis/` | Classifies the view (single knee or bilateral), measures presentation features and the upsampling fingerprint, runs shortcut probes, and checks how feasible each subset is |
| 4. Preprocessing | `Preprocessing_Pipeline/` | Builds the pilot manifest, runs quality control, preprocesses images, makes the splits and validates them (27 checks, 0 failures) |
| 5. ResNet-50 baseline | `ResNet50_Pipeline/` | Experiments E1–E4, 5-fold cross-validation, resolution and marker analyses, audit, model selection, a single test evaluation and the report |

### Preprocessing

The steps are applied to derived copies only:
1. Trim uniform borders.
2. Crop automatically to the knee joint, with a margin.
3. Robustly normalise intensity: clip to the 1st–99th percentile, then scale.
4. Letterbox-pad to a square, keeping the aspect ratio and never stretching.
5. Downsample to 224×224 with area interpolation. No image is ever enlarged.
6. Save as lossless grayscale PNG. The grayscale channel is replicated to three channels for the ImageNet weights.

[Preprocessing_Results/preprocessing.py](Preprocessing_Results/preprocessing.py) is the same transform as a standalone file, for use at inference. All parameters are in [Preprocessing_Pipeline/config.py](Preprocessing_Pipeline/config.py), and the random seed is 42.

### Group-aware splitting and cross-validation

- **Splitting:** the data are split 70/15/15, stratified by class, on `split_group_id`. Near-duplicates therefore always fall in the same partition. The result is 192 training, 42 validation and 42 test images, and no group crosses partitions.
- **Locked test set:** the 42 test images were locked with SHA-256 hashes. They were opened once, after the model had been selected.
- **Cross-validation:** model comparison used 5-fold group cross-validation on the 234 development images (training plus validation), with repeat 0. Each fold trains for the best epoch found on the fixed split.
- **No patient-level independence:** the dataset has no patient identifiers, so independence between patients cannot be confirmed. Grouping removes exact and near-duplicate images, but it cannot guarantee that two different images never come from the same patient.

## ResNet-50 experiments

**Settings shared by all experiments:**
- **Model:** ResNet-50 pretrained on ImageNet (`IMAGENET1K_V2`), with a dropout and linear head.
- **Training in two stages:** stage 1 trains the head only; stage 2 trains `layer4` and the head.
- **Optimiser and loss:** AdamW with cosine learning-rate decay, and class-weighted cross-entropy.
- **Fixed settings:** BatchNorm statistics frozen; checkpoint at the epoch with the lowest validation loss; threshold 0.5, never tuned; CPU only; seed 42.

The full configuration is in [ResNet50_Results/model_configurations.json](ResNet50_Results/model_configurations.json).

| Experiment | Resolution augmentation | Marker masking |
|---|---|---|
| E1 Standard | – | – |
| E2 Resolution-aware | ✓ | – |
| E3 Marker-controlled | – | ✓ |
| E4 Combined | ✓ | ✓ |

### Cross-validation results

Values are the mean ± SD over 5 folds on 234 development images. RSI@40% is the mean change in P(Osteoporosis) when images are reduced to 40% resolution; lower means less sensitive to resolution.

| | ROC-AUC | Balanced accuracy | Sensitivity | Specificity | RSI@40% |
|---|---|---|---|---|---|
| E1 | 0.865 ± 0.070 | 0.722 ± 0.090 | 0.712 | 0.732 | 0.290 |
| E2 | 0.877 ± 0.067 | 0.784 ± 0.078 | 0.798 | 0.771 | 0.203 |
| E3 | 0.875 ± 0.067 | 0.784 ± 0.106 | 0.750 | 0.817 | 0.283 |
| E4 | 0.867 ± 0.059 | 0.738 ± 0.109 | 0.683 | 0.794 | 0.182 |

None of the paired comparisons can be told apart statistically. Every Holm-adjusted p-value from the Nadeau–Bengio corrected t-test is 1.0, and every bootstrap CI for the AUC difference includes 0.

Fold-to-fold variation is large: fold AUC ranges from about 0.77 to 0.97, several times the differences between configurations.

## Why E2 was selected

The model was chosen with a multi-criteria rule, using development cross-validation data only. The rule is in [selection_rule_amended.json](ResNet50_Results/selection_rule_amended.json) and the outcome in [final_model_selection_record.json](ResNet50_Results/final_model_selection_record.json). The steps were:

1. **C1, performance equivalence** (AUC within 0.02 of the best and balanced accuracy within 0.03): E2 and E3 qualify.
2. **C5, balance** (sensitivity and specificity both at least 0.60): E2 and E3 still qualify.
3. **C3, marker masking:** masking is preferred only if it shows a benefit. E3 showed none over E1, so both E2 and E3 remain.
4. **C2, resolution sensitivity:** E2 is the least sensitive to resolution, so **E2** is selected.

**Disclosure:** the selection rule was amended after the first-pass fold results of E1 and the fixed-split validation results had been seen. It was amended before any E2–E4 cross-validation result existed, and before the test set was opened. The **original pre-registered rule**, in [selection_rule_preregistration.json](ResNet50_Results/selection_rule_preregistration.json), picks the highest AUC with a tie-break that prefers the more controlled configuration. That rule **would have selected E4**.

The audit before selection ([audit_report.txt](ResNet50_Results/audit_report.txt)) ran 43 checks, and all passed.

## Final test result

The test set was evaluated once: model E2 at epoch 12, threshold 0.5, n = 42 (24 Normal, 18 Osteoporosis). The SHA-256 lock was verified first.

| Metric | Value | 95% bootstrap CI |
|---|---|---|
| ROC-AUC | 0.838 | 0.701–0.947 |
| PR-AUC (Osteoporosis) | 0.791 | 0.645–0.935 |
| Balanced accuracy | 0.736 | 0.597–0.861 |
| Sensitivity | 0.722 (13/18) | 0.500–0.944 |
| Specificity | 0.750 (18/24) | 0.583–0.917 |

Confusion matrix: TN 18, FP 6, FN 5, TP 13.

The confidence intervals are wide because the test set is small. Only the selected model was evaluated on the test set, and the test result was not used for any decision.

## Important limitations

- **Small sample.** 276 images, and only 42 in the test set.
- **Labels from folders, not DXA.** No T-scores and no information on who assigned the labels.
- **No confirmed patient-level independence**, no external validation and no site or scanner metadata.
- **Resolution shortcut remains.** Lower resolution pushes predictions towards Normal. At 40% resolution, E2's sensitivity falls from 0.80 to 0.50 in cross-validation and from 0.72 to 0.44 on the test set, while AUC holds. Being robust to resolution does not show that clinically meaningful information is preserved.
- **Marker shortcut remains.** Burned-in markers are much more common on Normal images (37% against 9%). Masking them raises P(Osteoporosis): E2's mean change was 0.059, and 2 of 10 test images with markers changed class. The automatic marker detector missed most markers on Osteoporosis images (it found 4 of 11), and some masks overlap bone.
- **Run-to-run non-determinism.** Rerunning the same configuration changed per-image probabilities by up to 0.13 and changed 3 of 234 classifications. That is comparable to the gaps between configurations. Variation between random seeds was not measured.
- **Rule amendment.** The selection rule was amended after partial results had been seen; see the disclosure above.
- **Not three-class.** Osteopenia is excluded, so the model is not a three-class osteoporosis staging system.

## Project status and future stages

| Stage | Status |
|---|---|
| Dataset analysis, cleaning, bias analysis | Complete |
| Preprocessing and leakage-safe splits | Complete |
| ResNet-50 baseline (E1–E4), selection, single test evaluation | Complete |
| Uncertainty estimation (MC Dropout, Deep Ensembles) | Not started; awaiting researcher approval |
| Calibration (development data only) | Not started |
| Grad-CAM attention analysis | Not started |
| Seed-to-seed variability, additional CV repeats | Recommended |
| External validation on DXA-labelled data with patient IDs | Needed for any clinical claim |

## Repository layout

```
dataset_analysis.py           Stage 1: dataset inventory and analysis
cleaning/                     Stage 2: duplicate and label-conflict cleaning
bias_analysis/                Stage 3: view, presentation and shortcut analysis
Preprocessing_Pipeline/       Stage 4: preprocessing, splits, validation
ResNet50_Pipeline/            Stage 5: training, CV, analysis, audit, report
Dataset_Analysis_Results/     Dataset analysis summaries and figures
Dataset_Bias_Analysis/        Bias-analysis report and recommendations
Cleaned_Dataset/              Cleaning report and figures (images not included)
Preprocessing_Results/        Preprocessing report, standalone transform, validation
ResNet50_Results/             Baseline report, selection records, audit, summary results
requirements.txt              Python dependencies (Python 3.11)
```

The following are **not published**: images, per-image manifests and split lists, per-image predictions (including those for the locked test set), and model checkpoints.

## Reproducing

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate elsewhere
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Place the Kaggle dataset as described under [Dataset](#dataset), then run the stages in the order shown in the workflow table. The pipeline is CPU-only and uses seed 42.

The cleaning and split manifests are not published, so a fresh run rebuilds them from the dataset. Exact reproduction of the published split cannot be guaranteed. Results can also differ slightly between runs and machines; see the limitations above.
