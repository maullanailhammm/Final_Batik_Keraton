# VALIDATION REPORT — Phase 10: Code Ocean Reproducible Evaluation

**Project:** Batik Keraton Motif Classification Using Convolutional Neural Networks and Transfer Learning with Data Augmentation  
**Date (UTC):** 2026-12-20 (Local: 2026-12-21, UTC+7)  
**Authors:** Agus Eko Minarno (`aguseko@umm.ac.id`), Maullana Ilham Ar Rosyiid Mariandi, Muhammad Dai Takdir, Muhammad Saleh Arief Wibowo

---

## 1. Executive Summary

The Code Ocean reproducible evaluation package (`codeocean_capsule/`) has been built and locally validated on Windows using `.venv-deploy/Scripts/python.exe` against the original **MobileNetV2 Scenario 1** artifacts.

- **Exact dataset integrity:** 187 / 187 testing images verified (0 missing, 0 extra, 0 label mismatches, 0 MD5 mismatches, 0 pixel SHA-256 mismatches).
- **Actual batch inference:** Completed in **3.82 s** on CPU (`batch_size=32`), probability row-sum max error `2.384e-07`.
- **Reproducibility vs original experiment:** **Strict pass (`True`)** — **187 / 187** exact label matches (100.00%), **exact** confusion matrix match, **0.0** absolute difference across all 11 overall metrics, and max per-class probability difference **`2.979e-08`**.
- **Original file preservation:** SHA-256 hashes of `klasifikasi_batik_keraton_final.ipynb`, `proposed_model.keras`, and `s1_mobilenetv2.keras` are identical before and after implementation.
- **Not yet verified:** Execution on **Linux Ubuntu 22.04 / Python 3.10.12 inside Code Ocean** has **not** been tested yet (local validation was performed on Windows 10/11 Python 3.10.4 only). Dataset redistribution license remains **unverified**.

---

## 2. Research Artifact Audit

Actual locations verified under `batik_keraton_results/`:

| Artifact | Actual Path | Size (bytes) | Notes |
| --- | --- | ---: | --- |
| Original notebook | `klasifikasi_batik_keraton_final.ipynb` | 7,971,665 | 55 cells; preserved untouched |
| Proposed model | `batik_keraton_results/models/proposed_model.keras` | 10,274,313 | Re-saved inference-only graph (`keras.Model(inputs[0], outputs[0])`) |
| Checkpoint (ref) | `batik_keraton_results/models/checkpoints/s1_mobilenetv2.keras` | 10,279,808 | Slightly larger due to training metadata/optimizer; NOT bundled in capsule |
| Model config | `batik_keraton_results/models/proposed_model_config.json` | 1,054 | `experiment_id: s1_mobilenetv2`, `clahe_enabled: false`, `resize: OpenCV INTER_AREA` |
| Serialization check | `batik_keraton_results/models/serialization_check.json` | 149 | `verified: true`, `sample_count: 4`, `maximum_absolute_difference: 0.0` |
| Class mapping | `batik_keraton_results/metadata/class_mapping.json` | 74 | `Kawung: 0`, `Mega Mendung: 1`, `Parang: 2`, `Truntum: 3` |
| Dataset split | `batik_keraton_results/dataset/dataset_split.csv` | 335,875 | 1,799 rows (`training: 1441`, `validation: 171`, `testing: 187`) |
| Environment (orig) | `batik_keraton_results/metadata/environment.json` | 894 | Python 3.10.11, TF 2.21.0, Keras 3.12.4, OpenCV 5.0.0, Windows |
| Experiment summary | `batik_keraton_results/experiments/experiment_summary.csv` | 3,479 | All 9 experiments (3 models × 3 scenarios) |
| Ref test metrics | `batik_keraton_results/experiments/testing/s1_mobilenetv2.json` | 893 | Full-precision metrics (`runtime_session: 20261124T171128163228Z`) |
| Ref predictions | `batik_keraton_results/experiments/predictions/s1_mobilenetv2.csv` | 28,602 | 187 rows; per-image labels & probabilities |
| Ref confusion matrix | `batik_keraton_results/experiments/confusion_matrices/s1_mobilenetv2.csv` | 124 | Rows=ground truth, cols=predicted, trailing `ground_truth` column |
| Ref per-class metrics | `batik_keraton_results/experiments/per_class/s1_mobilenetv2.csv` | 794 | TP/TN/FP/FN, precision, recall, F1, specificity, OVR accuracy & AUC |
| Ref class report | `batik_keraton_results/experiments/classification_reports/s1_mobilenetv2.json` | 968 | JSON (not CSV) in original experiment output |

### Model Architecture Verification (`proposed_model.keras`)

Verified via `keras.models.load_model(..., compile=False)`:

- **Model name:** `mobilenetv2`
- **Input:** `(None, 224, 224, 3)`, `float32`
- **Output:** `(None, 4)`, `float32`
- **Total parameters:** `2,422,468` (trainable: `164,484`, non-trainable: `2,257,984`)
- **Layers:**
  1. `rgb_0_255` (`InputLayer`) → `(None, 224, 224, 3)`
  2. `rescale_minus1_1` (`Rescaling`, `scale=0.00784313725490196` = `1/127.5`, `offset=-1`) → `(None, 224, 224, 3)`
  3. `mobilenetv2_1.00_224` (`Functional`) → `(None, 7, 7, 1280)`
  4. `global_avg_pool` (`GlobalAveragePooling2D`) → `(None, 1280)`
  5. `dense_128` (`Dense`) → `(None, 128)`
  6. `dropout` (`Dropout`) → `(None, 128)`
  7. `motif_probabilities` (`Dense`) → `(None, 4)`

**Preprocessing verification against notebook cells 10, 12, 16, 18:**
- Decode using `cv2.imdecode(np.frombuffer(bytes, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)` and convert BGR → RGB.
- Resize to `(224, 224)` with `cv2.INTER_AREA`.
- Cast to `float32` in `[0, 255]`.
- No CLAHE, no augmentation, no external `/ 255` or `preprocess_input`.
- Internal `rescale_minus1_1` layer validated programmatically in `preprocessing.py:validate_model_normalization()`.

---

## 3. Original File Preservation (SHA-256)

| File | SHA-256 Before | SHA-256 After | Status |
| --- | --- | --- | --- |
| `klasifikasi_batik_keraton_final.ipynb` | `A9F69531F9A60FCF107343F362AA909892C6B3B3FBA3B7FA7592B8A0EE9D00FE` | `A9F69531F9A60FCF107343F362AA909892C6B3B3FBA3B7FA7592B8A0EE9D00FE` | UNCHANGED |
| `batik_keraton_results/models/proposed_model.keras` | `5DA8C0498A7258D618F61EFB4611B90FD5E7028431C828ADDF42F9CCA89DA7C5` | `5DA8C0498A7258D618F61EFB4611B90FD5E7028431C828ADDF42F9CCA89DA7C5` | UNCHANGED |
| `batik_keraton_results/models/checkpoints/s1_mobilenetv2.keras` | `FDBABC70B48C21BA9614D35025F1C4C6BC041F5D43F6E1D4727839AEACDC0A3C` | `FDBABC70B48C21BA9614D35025F1C4C6BC041F5D43F6E1D4727839AEACDC0A3C` | UNCHANGED |

All non-image files copied into `codeocean_capsule/` were also verified byte-for-byte via SHA-256 on copy.

---

## 4. Dataset Integrity Validation

- **Source directory:** `Dataset Batik Keraton/` (total image files found: **1,799**)
- **Manifest:** `batik_keraton_results/dataset/dataset_split.csv` (1,799 rows total: 1,441 training, 171 validation, **187 testing**)
- **Folder → Label → Class ID mapping verified:**
  - `Kawung/` → `Kawung` (0): **54** images
  - `Mega_Mendung/` → `Mega Mendung` (1): **49** images
  - `Parang/` → `Parang` (2): **42** images
  - `Truntum/` → `Truntum` (3): **42** images
- **Hash validation (exact notebook algorithms):**
  - MD5 mismatch count: **0**
  - Pixel SHA-256 mismatch count (`int64<` shape header + RGB bytes): **0**
  - Missing files: **0**
  - Extra unexpected files in `codeocean_capsule/data/testing_dataset/`: **0**
  - Label/class ID mismatches: **0**
  - Decode errors: **0**

---

## 5. Actual Local Evaluation Results vs Original Reference

**Environment (generated run):** Windows-10-10.0.26300-SP0, Python `3.10.4` (`.venv-deploy/Scripts/python.exe`), TensorFlow `2.21.0` (CPU), Keras `3.12.4`, NumPy `2.2.6`, Pandas `2.3.0`, scikit-learn `1.7.0`, OpenCV `4.12.0` (`opencv-python-headless==4.12.0.88`), Pillow `12.2.0`, Matplotlib `3.10.3` (`Agg` backend), 20 logical CPUs, no TF GPUs.

### Overall Metrics Comparison

| Metric | Reference (`s1_mobilenetv2.json`) | Generated (`evaluation_metrics.json`) | Abs Diff | Status |
| --- | ---: | ---: | ---: | --- |
| Total samples | 187 | 187 | 0 | EXACT |
| Correct / Incorrect | 170 / 17 | 170 / 17 | 0 | EXACT |
| Accuracy | `0.9090909090909091` (90.91%) | `0.9090909090909091` (90.91%) | `0.0` | PASS |
| Macro Precision | `0.9089014361386075` (90.89%) | `0.9089014361386075` (90.89%) | `0.0` | PASS |
| Macro Recall | `0.9136432350718064` (91.36%) | `0.9136432350718064` (91.36%) | `0.0` | PASS |
| Macro F1-score | `0.9105906556688432` (91.06%) | `0.9105906556688432` (91.06%) | `0.0` | PASS |
| Macro Specificity | `0.9696494797713925` (96.96%) | `0.9696494797713925` (96.96%) | `0.0` | PASS |
| Macro AUC | `0.9813395143340132` | `0.9813395143340132` | `0.0` | PASS |
| Weighted Precision | `0.9094768030610294` | `0.9094768030610294` | `0.0` | PASS |
| Weighted Recall | `0.9090909090909091` | `0.9090909090909091` | `0.0` | PASS |
| Weighted F1-score | `0.9086106017824495` | `0.9086106017824495` | `0.0` | PASS |
| Weighted AUC | `0.9806427974947429` | `0.9806427974947429` | `0.0` | PASS |
| Test Loss (SCCE) | `0.3206513524055481` | `0.3206513524055481` | `0.0` | PASS |

### Per-Class Metrics (Generated)

| Class | Support | TP | TN | FP | FN | Precision | Recall | F1 | Specificity | OVR Acc | OVR AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kawung | 54 | 46 | 128 | 5 | 8 | 0.9020 | 0.8519 | 0.8762 | 0.9624 | 0.9305 | 0.9648 |
| Mega Mendung | 49 | 44 | 135 | 3 | 5 | 0.9362 | 0.8980 | 0.9167 | 0.9783 | 0.9572 | 0.9911 |
| Parang | 42 | 39 | 140 | 5 | 3 | 0.8864 | 0.9286 | 0.9070 | 0.9655 | 0.9572 | 0.9762 |
| Truntum | 42 | 41 | 141 | 4 | 1 | 0.9111 | 0.9762 | 0.9425 | 0.9724 | 0.9733 | 0.9933 |

### Confusion Matrix (Exact Match = `True`)

| Ground Truth \ Pred | Kawung | Mega Mendung | Parang | Truntum |
| --- | ---: | ---: | ---: | ---: |
| Kawung | 46 | 2 | 3 | 3 |
| Mega Mendung | 3 | 44 | 1 | 1 |
| Parang | 2 | 1 | 39 | 0 |
| Truntum | 0 | 0 | 1 | 41 |

### Per-Image Prediction Comparison

- **Exact ground-truth alignment:** 187 / 187
- **Exact predicted label match:** 187 / 187 (`100.00%`, 0 flipped predictions)
- **Max confidence abs diff:** `2.9786682120835906e-08`
- **Mean confidence abs diff:** `1.0433587466960825e-08`
- **Max probability abs diff (all 4 classes):** `2.9786682120835906e-08` (`prob_parang`)
- **Mean probability abs diff (all 4 classes):** `2.9919278096924654e-09`
- **Predictions CSV size:** 28,602 bytes (matches `reference_predictions.csv` 28,602 bytes)

*(Note: `~3e-8` is ordinary float32 round-trip precision from CSV serialization / oneDNN CPU execution order.)*

---

## 6. Generated Evaluation Outputs (`codeocean_capsule/results/`)

| File | Size (bytes) | Type |
| --- | ---: | --- |
| `evaluation_metrics.json` | 5,844 | Generated evaluation metrics, architecture & dataset summary |
| `classification_report.csv` | 552 | Generated sklearn classification report |
| `per_class_metrics.csv` | 794 | Generated per-class metrics + specificity + OVR acc & AUC |
| `confusion_matrix.csv` | 124 | Generated confusion matrix matching reference format |
| `confusion_matrix.png` | 128,448 | Raw count heatmap (300 DPI, Agg) |
| `confusion_matrix_normalized.png` | 182,987 | Row-normalized heatmap (300 DPI, Agg) |
| `predictions.csv` | 28,602 | Generated per-image predictions & probabilities |
| `roc_curve.png` | 188,395 | One-vs-Rest ROC curves + Macro AUC (300 DPI, Agg) |
| `reproducibility_report.json` | 4,462 | Automated comparison vs reference artifacts |
| `environment_info.json` | 802 | Runtime environment metadata |

Visual inspection confirmed all three PNG charts render cleanly with no clipped labels or missing text.

---

## 7. Shell Script & Packaging Checks

- `codeocean_capsule/code/run`: `BOM=False`, `CR=False`, `ends_LF=True`, `shebang='#!/usr/bin/env bash'`, uses `set -euo pipefail`, calls `test.py` only.
- `codeocean_capsule/environment/postInstall`: `BOM=False`, `CR=False`, `ends_LF=True`, `shebang='#!/usr/bin/env bash'`, installs the 8 direct pinned dependencies (`pip install --no-cache-dir`).
- `codeocean_capsule/code/requirements.txt`: Identical 8 direct dependencies; does not copy Windows `requirements-deploy-lock.txt`.
- `.gitignore`: Already excludes `.venv-deploy/`, `/Dataset Batik Keraton/`, `/batik_keraton_results/`, `/batik_keraton_results.zip`, `/codeocean_capsule/data/`, `/codeocean_capsule/results/`, and `WhatsApp Image*`.

---

## 8. Commands Executed

```powershell
# 1. Inspect notebook algorithms (read-only)
.venv-deploy/Scripts/python.exe <scratch>/audit_nb.py

# 2. Inspect proposed_model.keras layers & parameters (KERAS_HOME set to scratch for sandbox)
.venv-deploy/Scripts/python.exe -c "import keras..."

# 3. Validate 187 testing images against dataset_split.csv (MD5 + pixel SHA-256)
.venv-deploy/Scripts/python.exe -c "import hashlib, json, pandas as pd, numpy as np, cv2..."

# 4. Copy required artifacts and 187 testing images to codeocean_capsule/ (verified SHA-256 / MD5)
.venv-deploy/Scripts/python.exe -c "import shutil, hashlib, pandas as pd..."

# 5. Verify LF-only, no BOM, shebang on code/run and environment/postInstall
.venv-deploy/Scripts/python.exe -c "from pathlib import Path..."

# 6. Execute reproducible evaluation
$env:KERAS_HOME='<scratch>/keras_home'
$env:TF_CPP_MIN_LOG_LEVEL='2'
.venv-deploy/Scripts/python.exe codeocean_capsule/code/test.py `
  --data-dir codeocean_capsule/data `
  --results-dir codeocean_capsule/results

# 7. Verify post-run SHA-256 hashes and git status
Get-FileHash -Algorithm SHA256 'klasifikasi_batik_keraton_final.ipynb','batik_keraton_results\models\proposed_model.keras','batik_keraton_results\models\checkpoints\s1_mobilenetv2.keras'
git status -s
```

---

## 9. Known Limitations & Blockers

1. **Linux / Code Ocean execution not yet performed:** Local validation ran on Windows 10/11 Python `3.10.4`. Exact behavior on Ubuntu 22.04 / Python `3.10.12` (including `chmod +x /code/run` and small CPU floating-point differences) must be verified inside Code Ocean via **Reproducible Run**.
2. **Version differences vs original training session:** Original `environment.json` used Python `3.10.11` and OpenCV `5.0.0`, while the deploy environment uses Python `3.10.4` (local) / `3.10.12` (Code Ocean) and `opencv-python-headless==4.12.0.88`. Despite this, all 187 pixel SHA-256 hashes and all evaluation metrics matched identically on Windows.
3. **Dataset redistribution license unverified:** Automated verification of the Kaggle license for `https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton` was inconclusive. Do **not** publish the capsule or redistribute `testing_dataset/` publicly until the license is verified manually.
4. **Windows sandbox `KERAS_HOME`:** Inside this agent's sandbox, `~/.keras/keras.json` was unreadable, so `KERAS_HOME` was pointed to a writable scratch path during local runs. Normal user terminals and Code Ocean Linux are unaffected.
