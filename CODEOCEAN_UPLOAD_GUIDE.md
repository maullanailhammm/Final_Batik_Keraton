# CODE OCEAN UPLOAD GUIDE

Step-by-step instructions to upload `codeocean_capsule/` to your existing Code Ocean capsule (**Python Julia R**, Python `3.10.12`, Ubuntu `22.04`).

> **Important License Warning:** Do **not** publish the capsule publicly until you manually verify the redistribution license on <https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton> (and any upstream source datasets). Keep the capsule **private** while testing.

---

## 1. Files to Upload

Upload the contents of `codeocean_capsule/` into the matching Code Ocean capsule panes:

### A. `/code` pane (from `codeocean_capsule/code/`)

- `run` *(entry point — Bash, LF line endings, no BOM)*
- `test.py`
- `preprocessing.py`
- `requirements.txt`
- `README.md`
- `klasifikasi_batik_keraton_final.ipynb` *(supporting reference only; never launched by `run`)*

### B. `/data` pane (from `codeocean_capsule/data/`)

- `proposed_model.keras` *(10.27 MB — only this model, NOT all 9 checkpoints)*
- `proposed_model_config.json`
- `class_mapping.json`
- `dataset_split.csv`
- `reference_metrics.json`
- `reference_predictions.csv`
- `testing_dataset/` *(upload the full folder with its 4 subfolders: `Kawung/` (54), `Mega_Mendung/` (49), `Parang/` (42), `Truntum/` (42) — total 187 images)*

> **Do NOT upload** `Dataset Batik Keraton/` (1,799 images), `batik_keraton_results/`, `batik_keraton_results.zip`, `.venv-deploy/`, or `requirements-deploy-lock.txt`.

### C. `/environment` pane (`postInstall`)

Verify your Code Ocean `postInstall` script matches `codeocean_capsule/environment/postInstall`:

```bash
#!/usr/bin/env bash
set -euo pipefail

pip install --no-cache-dir \
  tensorflow-cpu==2.21.0 \
  keras==3.12.4 \
  numpy==2.2.6 \
  pandas==2.3.0 \
  scikit-learn==1.7.0 \
  opencv-python-headless==4.12.0.88 \
  pillow==12.2.0 \
  matplotlib==3.10.3
```

---

## 2. Verify Permissions & Entry Point

After uploading files to `/code`:

1. Confirm `run` has **LF** line endings and no BOM (already verified locally).
2. Confirm `/code/run` is executable. In Code Ocean, click the `...` menu on `run` (or open a Cloud Workstation terminal) and run:
   ```bash
   chmod +x /code/run
   ls -la /code/run
   ```
3. Confirm `run` is set as the **file to run** (default entry point). It executes `python3 -u "${SCRIPT_DIR}/test.py" --data-dir "/data" --results-dir "/results"` and does **not** run the notebook.

---

## 3. Environment Build & Reproducible Run

1. Save changes to `environment/postInstall` and verify the environment builds cleanly on Ubuntu 22.04 / Python 3.10.12.
2. Click **Reproducible Run**.
3. Wait for completion (CPU inference on 187 images takes only a few seconds after TensorFlow loads).

---

## 4. Expected Outputs in `/results`

Check that all 10 files appear in `/results`:

- `evaluation_metrics.json`
- `classification_report.csv`
- `per_class_metrics.csv`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`
- `predictions.csv`
- `roc_curve.png`
- `reproducibility_report.json`
- `environment_info.json`

### Expected Checks in Console & `reproducibility_report.json`

- Validated testing dataset: `187` images (`Kawung: 54`, `Mega Mendung: 49`, `Parang: 42`, `Truntum: 42`), 0 hash mismatches.
- Accuracy: `90.91%` (`170 / 187`).
- Macro Precision: `90.89%`, Macro Recall: `91.36%`, Macro F1: `91.06%`, Macro AUC: `0.9813`.
- Check `per_image_comparison.predicted_label_exact_matches` (expected `187 / 187`) and `max_probability_abs_diff` (tiny Linux CPU/oneDNN differences around `1e-7` to `1e-6` are normal and within `probability_abs_tol = 1e-5`).
- Check `environment_info.json` confirms `os` is Linux Ubuntu 22.04 and `python` is `3.10.12`.

---

## 5. Troubleshooting

- **`Permission denied` on `/code/run`:** Run `chmod +x /code/run` via Cloud Workstation or set executable bit before Reproducible Run.
- **`/data` not found:** Verify the uploaded files sit directly under `/data/` (e.g. `/data/proposed_model.keras` and `/data/testing_dataset/Kawung/...`). If placed in a subfolder, set `BATIK_DATA_DIR` accordingly.
- **OpenCV shared library error (`libGL.so.1`):** Confirm `opencv-python-headless==4.12.0.88` is installed (not `opencv-python`).
- **Tiny numerical drift on Linux vs Windows:** Expected due to CPU/oneDNN/glibc differences; inspect `reproducibility_report.json` (`mismatched_images`, `max_probability_abs_diff`) and document actual Linux results.
