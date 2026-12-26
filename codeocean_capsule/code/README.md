# Batik Keraton Motif Classification — Code Ocean Reproducible Evaluation

Reproducible holdout testing capsule for **MobileNetV2 Scenario 1** (`proposed_model.keras`), evaluating the exact 187-image testing split of the Batik Keraton dataset without retraining.

## Authors

- Agus Eko Minarno (`aguseko@umm.ac.id`)
- Maullana Ilham Ar Rosyiid Mariandi
- Muhammad Dai Takdir
- Muhammad Saleh Arief Wibowo

## Research Title

*Batik Keraton Motif Classification Using Convolutional Neural Networks and Transfer Learning with Data Augmentation*

## Capsule Contents

- `code/run`: Default Code Ocean entry point (Bash, LF endings). Executes `test.py` only — never launches training.
- `code/test.py`: Integrity verification, batch inference, evaluation metrics, plots, and comparison against original reference artifacts.
- `code/preprocessing.py`: Exact RGB decoding (`cv2.imdecode` with `IMREAD_IGNORE_ORIENTATION`), `224 × 224` `cv2.INTER_AREA` resize, `float32` `[0, 255]` output, and internal `Rescaling` verification.
- `code/requirements.txt`: Eight direct Python dependencies (matching `environment/postInstall`).
- `code/klasifikasi_batik_keraton_final.ipynb`: Preserved original research notebook (supporting reference only; not executed by `run`).
- `data/proposed_model.keras`: Trained MobileNetV2 Scenario 1 model (`2,422,468` parameters; internal `Rescaling(1/127.5, offset=-1)`).
- `data/proposed_model_config.json`: Model and preprocessing configuration metadata.
- `data/class_mapping.json`: Class index mapping (`Kawung=0`, `Mega Mendung=1`, `Parang=2`, `Truntum=3`).
- `data/dataset_split.csv`: Original split manifest (1,799 total; 187 testing).
- `data/reference_metrics.json`: Original holdout metrics from `s1_mobilenetv2.json` (reference only).
- `data/reference_predictions.csv`: Original per-image predictions from `s1_mobilenetv2.csv` (reference only).
- `data/testing_dataset/`: Exact 187 testing images preserving original filenames and bytes.
- `environment/postInstall`: Linux dependency installation script for Ubuntu 22.04 / Python 3.10.

## Preprocessing Guarantee

- Input: RGB `224 × 224 × 3`, `float32`, range `[0, 255]`.
- Resize: OpenCV `cv2.INTER_AREA`.
- No CLAHE, no augmentation, no external `/ 255` or `preprocess_input`.
- Normalization is performed internally by the `rescale_minus1_1` layer inside `proposed_model.keras`.

## Running

### Code Ocean

Ensure `code/run` is executable (`chmod +x /code/run`) and click **Reproducible Run**. Outputs are written to `/results/`.

### Local Execution

```bash
python codeocean_capsule/code/test.py \
  --data-dir codeocean_capsule/data \
  --results-dir codeocean_capsule/results
```

## Generated Outputs (`/results`)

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

## Dataset Source & License Notice

Original dataset source: <https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton> (Version 1, 1,799 images). Redistribution license could **not** be automatically verified; verify the dataset license on Kaggle before making this capsule or `data/testing_dataset/` publicly accessible.
