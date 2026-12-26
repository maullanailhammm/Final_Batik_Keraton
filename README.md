# Batik Keraton Motif Classification — Reproducible Evaluation (Phase 10)

**Research Title:** *Batik Keraton Motif Classification Using Convolutional Neural Networks and Transfer Learning with Data Augmentation*

## Authors

- **Agus Eko Minarno** (`aguseko@umm.ac.id`)
- **Maullana Ilham Ar Rosyiid Mariandi**
- **Muhammad Dai Takdir**
- **Muhammad Saleh Arief Wibowo**

## Overview

This workspace prepares a self-contained **Code Ocean reproducible evaluation capsule** (`codeocean_capsule/`) for the selected model (**MobileNetV2 Scenario 1**, `proposed_model.keras`) evaluated on the exact 187-image holdout testing split from the Batik Keraton dataset (1,799 total images).

- No retraining is performed.
- The original notebook (`klasifikasi_batik_keraton_final.ipynb`), trained weights, and experiment outputs remain unmodified (verified via SHA-256).
- Local Windows validation uses `.venv-deploy/Scripts/python.exe` and reproduces **187/187** predictions, the exact confusion matrix, and all 11 overall metrics (`max |diff| = 0.0`, max probability diff `2.979e-08`).

## Workspace Structure

```text
Final Project/
├── .venv-deploy/                         # Local deployment venv (gitignored)
├── Dataset Batik Keraton/                # Original 1,799-image dataset (gitignored)
├── batik_keraton_results/                # Original experiment outputs (gitignored)
├── batik_keraton_results.zip             # Original archive (gitignored)
├── klasifikasi_batik_keraton_final.ipynb # Original notebook (preserved)
├── requirements-deploy-lock.txt          # Windows pip lockfile (do not use blindly on Linux)
├── codeocean_capsule/                    # Code Ocean evaluation package
│   ├── code/                             # Entry point, evaluation, preprocessing, requirements, notebook
│   ├── data/                             # Model, config, manifest, reference files, 187 test images (gitignored)
│   ├── environment/postInstall           # Linux dependency install script (8 direct deps)
│   └── results/                          # Generated local evaluation outputs (gitignored)
├── README.md                             # This file
├── VALIDATION_REPORT.md                  # Full audit & validation report
├── CODEOCEAN_UPLOAD_GUIDE.md             # Step-by-step Code Ocean upload & run guide
└── diskusi.md                            # Technical notes, findings, license check & open tasks
```

## Quick Local Verification

```powershell
.venv-deploy/Scripts/python.exe codeocean_capsule/code/test.py `
  --data-dir codeocean_capsule/data `
  --results-dir codeocean_capsule/results
```

*(In sandboxed environments where `~/.keras/keras.json` is not readable, set `$env:KERAS_HOME` to a writable directory first.)*

## Key Documentation

- [VALIDATION_REPORT.md](VALIDATION_REPORT.md) — Artifact audit, SHA-256 preservation, dataset integrity, full metrics comparison, and known limitations.
- [CODEOCEAN_UPLOAD_GUIDE.md](CODEOCEAN_UPLOAD_GUIDE.md) — How to upload `codeocean_capsule/` to Code Ocean, set `chmod +x /code/run`, and execute a Reproducible Run.
- [diskusi.md](diskusi.md) — Technical decisions, discrepancies, dataset license status, and remaining tasks/blockers.
- [codeocean_capsule/code/README.md](codeocean_capsule/code/README.md) — Capsule-facing documentation for Code Ocean reviewers.

## Dataset Source & License Notice

Original dataset source: <https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton> (Version 1, 1,799 images). Redistribution permissions could **not** be automatically verified. Do **not** publish the capsule or redistribute `codeocean_capsule/data/testing_dataset/` publicly until the Kaggle license badge and upstream source licenses are manually checked.
