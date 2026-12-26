# BatikLens — Intelligent Batik Motif Classification

Streamlit web application for the research project **Batik Keraton Motif Classification Using Convolutional Neural Networks and Transfer Learning with Data Augmentation**.

## Authors & Affiliation

- **Agus Eko Minarno** (Supervisor — `aguseko@umm.ac.id`)
- **Maullana Ilham Ar Rosyiid Mariandi**
- **Muhammad Dai Takdir**
- **Muhammad Saleh Arief Wibowo**

Department of Informatics, **Universitas Muhammadiyah Malang**, Indonesia.

## Features

- **Home:** Research introduction, holdout evaluation summary (`90.91%` accuracy, `0.9106` macro F1), supported motif overview, and navigation actions.
- **Classifier:** In-memory JPG/JPEG/PNG upload (max 10 MB), strict validation, exact OpenCV preprocessing (`224 × 224`, `INTER_AREA`, `float32 [0, 255]`, no double normalization), live MobileNetV2 CPU inference, interactive Plotly probability chart, cultural context, reset button, and JSON/CSV download.
- **Batik Explorer:** Educational descriptions of *Kawung*, *Mega Mendung*, *Parang*, and *Truntum* with verified cultural citations and original minimalist SVG schematic illustrations (no third-party dataset photos).
- **Model Performance:** Actual evaluation metrics, confusion matrices, one-vs-rest ROC curve, per-class breakdown, interactive 9-experiment comparison (CNN, MobileNetV2, VGG16 across Scenarios 1–3), and reproducibility summary.
- **Research Methodology:** Dataset audit, pHash similarity-grouped splitting, preprocessing pipeline, architectures, scenarios, and model selection protocol.
- **About:** Team attribution, Kaggle dataset link, Code Ocean capsule link, SHA-256 model integrity check, limitations, and pending publication/DOI status.

## Structure

```text
streamlit_app/
├── app.py                        # Entry point & navigation
├── requirements.txt              # Minimal Linux-compatible dependencies
├── .gitignore
├── .streamlit/config.toml        # Heritage theme & server limits (10 MB upload)
├── assets/styles.css             # Warm ivory, sogan brown & muted gold CSS
├── models/proposed_model.keras   # MobileNetV2 Scenario 1 (SHA-256 verified)
├── metadata/                     # Read-only metrics, config, manifest summaries
├── research_assets/              # Verified confusion matrices & ROC curve PNGs
├── utils/
│   ├── preprocessing.py          # Upload validation & OpenCV preprocessing
│   ├── inference.py              # Cached model loader & PredictionResult
│   ├── motif_info.py             # Verified cultural context & schematic SVGs
│   └── visualization.py          # Editorial Plotly chart builders
├── views/                        # Six application pages
└── tests/
    ├── test_preprocessing.py     # Unit tests (upload checks & exact parity)
    └── test_inference.py         # Integration tests (hash & 4-class parity)
```

## Installation (Fresh Environment)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r streamlit_app/requirements.txt
```

## Local Execution

From the project root using the existing validated environment:

```powershell
.venv-deploy/Scripts/python.exe -m streamlit run streamlit_app/app.py
```

Default local URL: `http://localhost:8501`

## Running Tests

```powershell
.venv-deploy/Scripts/python.exe -m unittest streamlit_app/tests/test_preprocessing.py streamlit_app/tests/test_inference.py -v
```

## Dependencies

- `tensorflow-cpu==2.21.0`
- `keras==3.12.4`
- `numpy==2.2.6`
- `pandas==2.3.0`
- `scikit-learn==1.7.0`
- `opencv-python-headless==4.12.0.88`
- `pillow==12.2.0`
- `matplotlib==3.10.3`
- `streamlit==1.65.0`
- `plotly==7.2.0`

## Scope & Licensing Notes

- Recognizes **four classes only** (*Kawung*, *Mega Mendung*, *Parang*, *Truntum*). Out-of-distribution inputs still receive one of these four labels; softmax confidence is not a guarantee of correctness.
- Uploaded images are processed in memory and are **not** stored permanently.
- Does **not** bundle the full Kaggle dataset or third-party photographs; verify redistribution licensing on <https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton> before public redistribution of dataset imagery.
- Code Ocean capsule: <https://codeocean.com/capsule/1551991/tree> (publication and DOI status pending official verification).
