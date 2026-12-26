# STREAMLIT VALIDATION REPORT — Phase 13: BatikLens Application

**Application:** BatikLens — Intelligent Batik Motif Classification  
**Research Title:** *Batik Keraton Motif Classification Using Convolutional Neural Networks and Transfer Learning with Data Augmentation*  
**Date (WIB):** 2026-12-21  
**Authors:** Agus Eko Minarno (`aguseko@umm.ac.id`), Maullana Ilham Ar Rosyiid Mariandi, Muhammad Dai Takdir, Muhammad Saleh Arief Wibowo (Universitas Muhammadiyah Malang)

---

## 1. Executive Summary

The **BatikLens** Streamlit application has been implemented under `streamlit_app/` with six pages, an editorial Indonesian cultural heritage UI theme (warm ivory, deep charcoal, *sogan* brown, muted antique gold), cached CPU inference using the exact validated `MobileNetV2 Scenario 1` model, strict upload validation, and zero hardcoded absolute local paths.

- **Dependencies:** Installed `streamlit==1.65.0` and `plotly==7.2.0` constrained against `requirements-deploy-lock.txt` — **0** existing ML packages upgraded or downgraded, `pip check`: **`No broken requirements found.`**
- **Unit & integration tests:** **15 / 15 passed** (`2.242s`) covering preprocessing parity with Code Ocean, invalid/corrupted/oversized uploads, model SHA-256 hash, architecture invariants, metadata integrity, and 4-class prediction parity against `reference_predictions.csv`.
- **Streamlit `AppTest` smoke test:** All 6 pages and both Home CTA buttons passed with **0** exceptions and **0** Streamlit deprecation warnings (after migrating `use_container_width=True` → `width="stretch"` and fixing keyed sidebar radio sync via `pending_nav_page`).
- **Live HTTP startup probe:** `HEALTH=ok | STATUS=200 | HTML_BYTES=6463` on `127.0.0.1:8505`.
- **Not yet performed:** Interactive browser visual inspection (desktop/mobile viewport screenshots) and Linux / Streamlit Cloud deployment testing.

---

## 2. Files Created (`streamlit_app/`)

| Path | Purpose |
| --- | --- |
| `app.py` | Main entry point, caching (`st.cache_resource`, `st.cache_data`), sidebar navigation, safe page routing |
| `.streamlit/config.toml` | Native heritage color theme, `maxUploadSize = 10` MB, `gatherUsageStats = false`, `showErrorDetails = false` |
| `assets/styles.css` | Editorial museum-inspired CSS (ivory `#F8F4EC`, paper `#FFFDF9`, ink `#231F1A`, sogan `#6B4423`, gold `#9C7A3C`, indigo `#2B3A4A`) |
| `requirements.txt` | Minimal Linux-compatible pins (8 ML deps + `streamlit==1.65.0` + `plotly==7.2.0`) |
| `.gitignore` | Ignores cache, env, OS artifacts |
| `models/proposed_model.keras` | Copied trained MobileNetV2 Scenario 1 model (10,274,313 bytes) |
| `metadata/*` | Read-only copies: `class_mapping.json`, `proposed_model_config.json`, `evaluation_metrics.json`, `experiment_summary.csv`, `reproducibility_report.json`, `split_distribution.csv`, `split_summary.csv`, `dataset_audit_summary.json` |
| `research_assets/*` | Read-only copies: `confusion_matrix.png`, `confusion_matrix_normalized.png`, `roc_curve.png` |
| `utils/preprocessing.py` | Upload validation (format, size, min dim, pixel limit, PIL `verify`), OpenCV `IMREAD_COLOR \| IMREAD_IGNORE_ORIENTATION` decode, `cv2.INTER_AREA` 224×224 resize, `float32 [0, 255]`, internal `Rescaling` verification |
| `utils/inference.py` | `load_model_bundle()`, `load_research_artifacts()`, `predict_from_bytes()`, `PredictionResult` with JSON/CSV export |
| `utils/motif_info.py` | Verified cultural summaries, visual characteristics, UNESCO/Indonesia Travel/iWareBatik citations, original schematic SVG motifs |
| `utils/visualization.py` | Interactive Plotly charts styled to the heritage palette |
| `views/home.py` | Branding, research intro, actual metrics strip, supported motif cards, CTAs |
| `views/classifier.py` | Upload, validation, preview, inference spinner, prediction box, Plotly chart, table, cultural context, JSON/CSV download, reset |
| `views/batik_explorer.py` | Educational cards for all 4 motifs with schematic SVGs and references |
| `views/model_performance.py` | Actual metrics, confusion matrices, ROC curve, per-class chart & table, 9-experiment scenario comparator, reproducibility summary |
| `views/methodology.py` | Dataset audit, pHash split chart & summary, preprocessing, architectures/scenarios, model selection |
| `views/about.py` | Research title, team & UMM affiliation, Kaggle/Code Ocean links, SHA-256 verification, limitations, pending DOI status |
| `tests/test_preprocessing.py` | 10 unit tests |
| `tests/test_inference.py` | 5 integration tests |
| `README.md` | App installation, execution, test, and scope documentation |

---

## 3. Model & Original File Preservation (SHA-256)

| File | SHA-256 | Status |
| --- | --- | --- |
| `klasifikasi_batik_keraton_final.ipynb` | `A9F69531F9A60FCF107343F362AA909892C6B3B3FBA3B7FA7592B8A0EE9D00FE` | UNCHANGED |
| `batik_keraton_results/models/proposed_model.keras` | `5DA8C0498A7258D618F61EFB4611B90FD5E7028431C828ADDF42F9CCA89DA7C5` | UNCHANGED |
| `codeocean_capsule/data/proposed_model.keras` | `5DA8C0498A7258D618F61EFB4611B90FD5E7028431C828ADDF42F9CCA89DA7C5` | UNCHANGED |
| `streamlit_app/models/proposed_model.keras` | `5DA8C0498A7258D618F61EFB4611B90FD5E7028431C828ADDF42F9CCA89DA7C5` | EXACT COPY |

---

## 4. Actual Per-Class Inference Comparison vs Reference

Tested via `utils.inference.predict_from_bytes` on real holdout testing images from `codeocean_capsule/data/testing_dataset/`:

| Image | Reference Pred (Conf) | App Pred (Conf) | Prob Sum | Max Abs Diff | CPU Latency |
| --- | --- | --- | ---: | ---: | ---: |
| `Kawung/Kawung_123.jpg` | `Kawung` (`0.698453`) | `Kawung` (`0.698452`) | `1.0000000` | `9.042e-07` | `233.2 ms` |
| `Mega_Mendung/Mega_Mendung_106.jpg` | `Mega Mendung` (`0.876697`) | `Mega Mendung` (`0.876697`) | `1.0000000` | `3.019e-07` | `131.8 ms` |
| `Parang/Parang_0.jpg` | `Parang` (`0.962174`) | `Parang` (`0.962174`) | `1.0000000` | `1.228e-07` | `166.0 ms` |
| `Truntum/Truntum_117.jpg` | `Truntum` (`0.988345`) | `Truntum` (`0.988345`) | `1.0000001` | `7.907e-09` | `183.4 ms` |

All 4 probabilities are finite, sum to `1.0`, match the reference labels, and agree within `< 1e-6`.

---

## 5. Issues Caught & Fixed During Validation

1. **Streamlit 1.65 deprecation warnings:** `use_container_width=True` triggered deprecation warnings in `AppTest`. Replaced all occurrences in `views/*.py` with `width="stretch"`.
2. **Programmatic navigation bug (`nav_radio` keyed state):** Clicking the Home CTA button initially updated `nav_page` without updating keyed `nav_radio`, causing Streamlit to bounce back to `Home`. Fixed via `pending_nav_page` applied **before** `st.radio(..., key="nav_radio")` is instantiated; verified both CTAs (`Home -> Classifier`, `Home -> Model Performance`) pass cleanly.

---

## 6. Design & Licensing Decisions

- **Cultural visuals:** Used original minimalist SVG schematic motif illustrations instead of copying third-party dataset photos into the app, avoiding unverified redistribution risk.
- **Cultural citations verified:** UNESCO ICH Nomination No. `00170` (*Indonesian Batik*, inscribed 2009), UNESCO Register of Good Safeguarding Practices No. `00318` (*Batik Museum in Pekalongan*), Wonderful Indonesia, and iWareBatik.
- **No AI-slop aesthetics:** No emojis, no neon gradients, no fake testimonials/stats, no glassmorphism, disciplined typographic hierarchy (serif display + sans UI).
- **No hardcoded absolute paths:** Verified with `Select-String` across `app.py`, `utils/*.py`, and `views/*.py`.
- **DOI / Publication status:** Explicitly listed as pending official verification (no fabricated DOI or GitHub URL).

---

## 7. Known Limitations & Remaining Phase 14 Tasks

1. **Visual browser inspection not executed:** UI verification relied on `AppTest` and an HTTP `200` health probe inside the sandbox. Live desktop/mobile browser screenshot inspection has **not** been claimed or executed; run `.venv-deploy/Scripts/python.exe -m streamlit run streamlit_app/app.py` locally to inspect rendered layout before deployment.
2. **Streamlit Cloud compatibility untested:** Windows compatibility does not guarantee Linux Streamlit Cloud compatibility; verify `streamlit_app/requirements.txt` (including `tensorflow-cpu==2.21.0` & Python `3.10`/`3.11` availability) during Phase 14 deployment.
3. **Closed four-class model:** Out-of-distribution/non-batik images will still receive one of the four labels.
4. **Phase 14 checklist (pending explicit approval):**
   - [ ] Visual desktop & mobile browser review at `http://localhost:8501`
   - [ ] Review git repository contents & commit/push `streamlit_app/`
   - [ ] Verify dataset license before any public dataset imagery use
   - [ ] Configure & test Streamlit Cloud deployment (Python version, memory footprint for TF CPU + 10 MB model)
   - [ ] Verify official Code Ocean publication / DOI status before updating About page
