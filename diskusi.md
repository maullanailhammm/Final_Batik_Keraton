# diskusi.md — Phase 10 Code Ocean Reproducible Evaluation

## Konteks Penelitian

- **Judul:** *Batik Keraton Motif Classification Using Convolutional Neural Networks and Transfer Learning with Data Augmentation*
- **Penulis:** Agus Eko Minarno (`aguseko@umm.ac.id`), Maullana Ilham Ar Rosyiid Mariandi, Muhammad Dai Takdir, Muhammad Saleh Arief Wibowo
- **Tahap:** Phase 10 — Code Ocean Reproducible Evaluation (persiapan paket, validasi lokal Windows, dokumentasi; belum upload/publish Code Ocean dan belum Streamlit).

## Ringkasan Audit & Implementasi

1. **Audit artefak asli**
   - `proposed_model.keras` adalah model inferensi `mobilenetv2` (Scenario 1) yang disimpan ulang tanpa optimizer (`10,274,313` byte; `serialization_check.json`: `maximum_absolute_difference = 0.0`). Checkpoint `s1_mobilenetv2.keras` (`10,279,808` byte) memiliki SHA-256 berbeda karena metadata training dan tidak dimasukkan ke kapsul.
   - Layer normalisasi internal dikonfirmasi langsung pada model: `rescale_minus1_1` (`Rescaling`, `scale = 1/127.5`, `offset = -1`). Tidak boleh ada normalisasi eksternal (`/ 255` atau `preprocess_input`).
   - Decode gambar di notebook asli memakai `cv2.imdecode(..., cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)` → BGR ke RGB → `cv2.resize(..., (224, 224), interpolation=cv2.INTER_AREA)` → `float32` rentang `[0, 255]`, tanpa CLAHE dan tanpa augmentasi.
   - `pixel_sha256` di notebook asli menghitung SHA-256 atas header `np.asarray(rgb.shape, dtype="<i8").tobytes()` + `rgb.tobytes()`.
   - Format `classification_reports/s1_mobilenetv2.json` di artefak asli berbentuk JSON (bukan CSV); pada kapsul ini tetap diekspor sebagai `classification_report.csv` sesuai kebutuhan evaluasi.

2. **Integritas dataset testing (187 citra)**
   - Total citra di `Dataset Batik Keraton/`: **1.799** (sesuai manifest `dataset_split.csv`).
   - Distribusi testing: `Kawung` (0): 54, `Mega Mendung` (1, folder `Mega_Mendung/`): 49, `Parang` (2): 42, `Truntum` (3): 42.
   - Validasi MD5, pixel SHA-256, keberadaan file, dan pemetaan label: **0 error / 0 mismatch**.

3. **Hasil evaluasi lokal (Windows, `.venv-deploy/Scripts/python.exe`)**
   - Accuracy: **90.91%** (`170 / 187` benar, `17` salah).
   - Macro Precision: **90.89%**, Macro Recall: **91.36%**, Macro F1: **91.06%**, Macro Specificity: **96.96%**, Macro AUC: **0.9813**, Test Loss: **0.320651**.
   - Perbandingan terhadap `reference_metrics.json` dan `reference_predictions.csv`: **187/187 label match (100%)**, confusion matrix **identik**, selisih maksimum 11 metrik **`0.0`**, selisih maksimum probabilitas **`2.979e-08`** (`strict_numerical_reproduced: true`).
   - Waktu inferensi CPU: **3.82 detik** (`batch_size=32`), max `|sum(p) - 1| = 2.384e-07`.

4. **Preservasi berkas asli**
   - Hash SHA-256 `klasifikasi_batik_keraton_final.ipynb`, `proposed_model.keras`, dan `s1_mobilenetv2.keras` identik sebelum dan sesudah implementasi.
   - Tidak ada retraining, tidak ada perubahan split, tidak ada ekstraksi ZIP ulang, dan tidak ada modifikasi artefak eksperimen asli.

## Temuan Penting, Perbedaan & Blocker

1. **Lisensi dataset belum terverifikasi (BLOCKER untuk publikasi publik)**
   - Halaman Kaggle `https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton` tidak menampilkan teks lisensi secara penuh lewat pencarian otomatis. Selain itu, sumber literatur terkait mencatat dataset Batik Keraton disusun dari beberapa dataset Kaggle publik lain.
   - **Tindakan wajib:** cek badge lisensi secara manual di halaman Kaggle (dan dataset sumber asalnya) sebelum membuat kapsul Code Ocean atau `testing_dataset/` bersifat publik. Selama belum terverifikasi, simpan kapsul dalam status **private**.

2. **Perbedaan versi lingkungan**
   - Eksperimen asli: Python `3.10.11`, OpenCV `5.0.0`, Windows.
   - Validasi lokal: Python `3.10.4`, `opencv-python-headless==4.12.0.88`, Windows.
   - Target Code Ocean: Python `3.10.12`, Ubuntu `22.04`, `opencv-python-headless==4.12.0.88`.
   - Pada validasi lokal Windows, perbedaan OpenCV 4.12 vs 5.0.0 **tidak** menimbulkan mismatch pixel SHA-256 maupun perubahan metrik.

3. **Pengujian Linux / Code Ocean belum dilakukan**
   - Validasi saat ini **baru** berjalan di Windows. Performa, build `postInstall`, permission `chmod +x /code/run`, dan stabilitas numerik pada Ubuntu 22.04 / Python `3.10.12` harus diverifikasi langsung di Code Ocean via **Reproducible Run**.

4. **Catatan kecil `.gitignore` dan git status**
   - `.gitignore` sudah memblokir `.venv-deploy/`, `/Dataset Batik Keraton/`, `/batik_keraton_results/`, `/batik_keraton_results.zip`, `/codeocean_capsule/data/`, `/codeocean_capsule/results/`, dan `WhatsApp Image*`.
   - `git status` sebelum pekerjaan dimulai sudah mencatat penghapusan `klasifikasi_batik_keraton.ipynb` (tidak disentuh pada fase ini) dan perubahan `.gitignore`. Tidak ada commit/push yang dilakukan.

## Tugas Tersisa (Next Steps)

- [ ] Verifikasi manual lisensi dataset di Kaggle sebelum publikasi publik.
- [ ] Upload isi `codeocean_capsule/` ke kapsul Code Ocean sesuai [CODEOCEAN_UPLOAD_GUIDE.md](CODEOCEAN_UPLOAD_GUIDE.md).
- [ ] Pastikan `chmod +x /code/run` dan jalankan build `postInstall` serta **Reproducible Run** di Code Ocean (Ubuntu 22.04 / Python 3.10.12).
- [ ] Unduh & arsipkan hasil `reproducibility_report.json` serta `environment_info.json` dari run Linux Code Ocean untuk dibandingkan dengan hasil lokal Windows.
- [ ] Lanjutkan ke fase deployment Streamlit setelah Phase 10 Code Ocean selesai diverifikasi.

---

## Phase 13 — Streamlit Application Development (BatikLens)

- **Tanggal (WIB):** 2026-12-21
- **Aplikasi:** **BatikLens — Intelligent Batik Motif Classification** di folder `streamlit_app/`.
- **Dependensi tambahan:** `streamlit==1.65.0` dan `plotly==7.2.0` dipasang dengan constraint `requirements-deploy-lock.txt` tanpa mengubah 8 library ML sebelumnya (`pip check`: *No broken requirements found*).
- **Halaman yang diimplementasikan (6):** `Home`, `Classifier`, `Batik Explorer`, `Model Performance`, `Research Methodology`, dan `About`, dengan tema editorial warisan budaya (warm ivory `#F8F4EC`, deep charcoal `#231F1A`, sogan brown `#6B4423`, muted gold `#9C7A3C`, indigo `#2B3A4A`) dan tanpa emoji/aset dataset pihak ketiga.
- **Preservasi model & artefak asli:** SHA-256 `klasifikasi_batik_keraton_final.ipynb` (`A9F69531...`), `batik_keraton_results/models/proposed_model.keras` (`5DA8C049...`), `codeocean_capsule/data/proposed_model.keras` (`5DA8C049...`), dan `streamlit_app/models/proposed_model.keras` (`5DA8C049...`) terverifikasi **identik / tidak berubah**.
- **Hasil pengujian aktual:**
  - `unittest` (`test_preprocessing.py` + `test_inference.py`): **15 / 15 PASS** (`2.242s`).
  - Paritas inferensi 4 kelas terhadap `reference_predictions.csv`: *Kawung* (`max_diff = 9.042e-07`), *Mega Mendung* (`3.019e-07`), *Parang* (`1.228e-07`), *Truntum* (`7.907e-09`); seluruh sum probabilitas `≈ 1.0`.
  - Bug yang ditemukan & diperbaiki saat `AppTest`: (1) peringatan deprecasi `use_container_width=True` → `width="stretch"`, dan (2) sinkronisasi state tombol CTA Home terhadap `st.radio(key="nav_radio")` melalui `pending_nav_page`.
  - Probe HTTP server lokal: `HEALTH=ok | STATUS=200 | HTML_BYTES=6463`.
- **Keterbatasan jujur:**
  - Inspeksi visual desktop/mobile di browser live belum dilakukan (baru terverifikasi lewat `AppTest` & HTTP probe).
  - Kompatibilitas Streamlit Cloud (Linux) belum diuji; tidak ada commit/push/deploy yang dilakukan sebelum review pengguna.
  - Status publikasi dan DOI Code Ocean (`https://codeocean.com/capsule/1551991/tree`) tetap dicatat sebagai **pending**.
- **Laporan lengkap:** [STREAMLIT_VALIDATION_REPORT.md](STREAMLIT_VALIDATION_REPORT.md) dan [streamlit_app/README.md](streamlit_app/README.md).
