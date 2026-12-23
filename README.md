# 3-Stage Paddy Growth Stage Classifier

Classification and cross-field benchmarking of paddy crop growth stages (**Vegetative**, **Booting**, and **Flowering**) using deep learning (**YOLO26n-cls**, **ResNet-18**) and classical machine learning (**Random Forest**, **XGBoost**) with ONNX export support.

---

## Overview

This repository contains the end-to-end Google Colab workflow ([`3_stage_paddy_classifier.ipynb`](3_stage_paddy_classifier.ipynb)) for:

1. **Dataset Preparation** — Downloading the labeled paddy dataset from Roboflow and building a leak-free **70 / 15 / 15** (`train / val / test`) split (keeping `aug_*` augmented images strictly inside `train/`).
2. **Model Training & ONNX Export** — Training four classifiers and exporting all models to deployment-ready formats (`.pt` / `.joblib` and `.onnx`):
   - **YOLO26n-cls** (`ultralytics`)
   - **ResNet-18** (`timm`, ImageNet-pretrained with color/geometric augmentations and label smoothing)
   - **Random Forest** (`scikit-learn`) on 43 handcrafted color, vegetation-index, and texture features
   - **XGBoost** (`xgboost`) on the same 43 handcrafted features
3. **In-Domain & Cross-Field Evaluation** — Benchmarking all four models on both the held-out in-domain test split (114 images) and an unseen cross-field 3-acre test dataset (150 images).
4. **Inference & Visual Comparison** — Generating Ultralytics-style annotated prediction images and master CSV reports (`predictions_summary.csv`, `cross_field_3acre_results.csv`, `all_4_models_predictions.csv`).

---

## Classes & Dataset

### Growth Stages
- `paddy_vegetative`
- `paddy_booting`
- `paddy_flowering`

### Splits
- **Source Dataset:** Roboflow (`crop-segmentation-5r8hc`, v2 — 750 images total, 250 per class)
  - **Train (~70%):** 522 images (174 per class, including `aug_*` variants)
  - **Validation (15%):** 114 images (38 per class, real images only)
  - **In-Domain Test (15%):** 114 images (38 per class, real images only)
- **Cross-Field Evaluation Set (`3_acre_test`):** 150 unseen images from a separate 3-acre field (50 per class)

---

## Benchmark Results

### Model Comparison

| Model | Input / Features | Val Acc | In-Domain Test Acc (114 imgs) | Cross-Field Acc (150 imgs) | Exported Formats |
|---|---|---:|---:|---:|---|
| **ResNet-18** (`timm`) | `224×224` RGB + ColorJitter & flips/rotation | **100.00%** | **100.00%** | **98.00%** | `.pt`, `.onnx` |
| **YOLO26n-cls** (`ultralytics`) | `224×224` RGB (47 layers, 1.53M params, 3.2 GFLOPs) | 99.10% | **100.00%** | **95.33%** | `.pt`, `.onnx` |
| **Random Forest** (`sklearn`) | 43 handcrafted features | 98.25% | 99.12% | 86.67% | `.joblib`, `.onnx` |
| **XGBoost** (`xgboost`) | 43 handcrafted features | 99.12% | **100.00%** | 72.67% | `.joblib`, `.onnx` |

### Key Takeaways
- **Strong cross-field generalization with deep learning:** **ResNet-18 (98.00%)** and **YOLO26n-cls (95.33%)** transfer reliably to the unseen 3-acre field, with `paddy_vegetative` and `paddy_flowering` achieving 100% recall across all models.
- **Domain shift in classical ML:** While XGBoost (100.00%) and Random Forest (99.12%) perform near-perfectly on the in-domain split, their cross-field accuracy drops to 72.67% and 86.67% (primarily confusing `paddy_booting` with `paddy_flowering`) due to sensitivity to field-to-field illumination and color distribution shifts.

---

## Feature Engineering (Classical ML)

Random Forest and XGBoost use a **43-dimensional feature vector** extracted from `224×224` resized images:

| Group | Count | Details |
|---|---:|---|
| **Color & Excess Green (ExG)** | 21 | `mean`, `std`, and `p90` across `R`, `G`, `B`, `H`, `S`, `V`, and `ExG = 2G - R - B` |
| **GLCM Texture** | 12 | `mean` and `std` of `contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`, `ASM` (32 gray levels, distances `[1, 3]`, 4 angles) |
| **Local Binary Pattern (LBP)** | 10 | Normalized histogram of uniform LBP (`P=8`, `R=1`) |

Top Random Forest features by importance: `S_p90` (0.1098), `ExG_p90` (0.0993), `S_mean` (0.0904), `B_mean` (0.0900), `G_p90` (0.0655).

---

## Training Configuration

| Model | Key Hyperparameters |
|---|---|
| **YOLO26n-cls** | `imgsz=224`, `batch=32`, `epochs=100`, `patience=15`, `lr0=0.001` (early-stopped at epoch 40; best at epoch 25) |
| **ResNet-18** | `imgsz=224`, `batch=32`, `epochs=100`, `patience=15`, `lr=3e-4`, `AdamW` (`weight_decay=1e-2`), `CosineAnnealingLR`, `drop_rate=0.2`, `label_smoothing=0.1` |
| **Random Forest** | `n_estimators=300`, `max_depth=12`, `min_samples_leaf=2`, `random_state=42` |
| **XGBoost** | `n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `early_stopping_rounds=20`, `mlogloss` |

---

## Repository Structure

```text
3_stage_paddy_classifier/
├── 3_stage_paddy_classifier.ipynb   # Full Colab training, ONNX export, and cross-field benchmark notebook
└── README.md
```

### Expected Google Drive Outputs (when run in Colab)
```text
/content/drive/MyDrive/IEEE_Paddy_Dataset/
├── yolo26n_cls_paddy_weights/
│   ├── yolo26n_cls_paddy_best.pt
│   └── yolo26n_cls_paddy_best.onnx
├── resnet18_paddy_weights/
│   ├── resnet18_paddy_best.pt
│   └── resnet18_paddy_best.onnx
├── classical_ml_paddy_weights/
│   ├── rf_paddy_best.joblib
│   ├── rf_paddy_best.onnx
│   ├── xgb_paddy_best.joblib
│   └── xgb_paddy_best.onnx
├── predicted_paddy_images/
│   └── predictions_summary.csv
├── cross_field_3acre_results.csv
└── 4 model/
    ├── 1_YOLO26n_cls/
    ├── 2_ResNet18/
    ├── 3_Random_Forest/
    ├── 4_XGBoost/
    └── all_4_models_predictions.csv
```

---

## Usage (Google Colab)

1. Open [`3_stage_paddy_classifier.ipynb`](3_stage_paddy_classifier.ipynb) in Google Colab (GPU runtime recommended for ResNet-18/YOLO26n-cls).
2. Add your Roboflow API key where `Roboflow(api_key="...")` is initialized (Cells 1, 6, 8, and 10).
3. Run the cells sequentially to:
   - Mount Google Drive and build the `70/15/15` split in `/content/paddy_3class_cls`.
   - Train and export **YOLO26n-cls**, **ResNet-18**, **Random Forest**, and **XGBoost** weights to Google Drive.
   - Run cross-field evaluation and generate side-by-side annotated predictions on `3_acre_test`.

### Dependencies
- Python 3.10+ (tested on Python 3.13 / PyTorch 2.6.0+cu124 in Colab; note `sympy==1.13.1` is pinned in Cell 2 for PyTorch compatibility on Python 3.13)
- `ultralytics`, `torch`, `torchvision`, `timm`
- `scikit-image`, `scikit-learn`, `xgboost`, `joblib`
- `onnx`, `onnxslim`, `onnxscript`, `onnxruntime`, `skl2onnx`, `onnxmltools`
- `roboflow`, `pyyaml`, `pillow`, `numpy`
