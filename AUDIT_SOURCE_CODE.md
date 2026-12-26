# AUDIT AKHIR SOURCE CODE — Phase 10: Code Ocean Reproducible Evaluation

**Proyek:** *Batik Keraton Motif Classification Using Convolutional Neural Networks and Transfer Learning with Data Augmentation*  
**Tanggal Audit (WIB):** 2026-12-21  
**Cakupan Audit:** `codeocean_capsule/code/`, `codeocean_capsule/environment/`, `.gitignore`, dan status preservasi artefak asli (`read-only audit`, tanpa memodifikasi kode sumber).

---

## 1. Verdict

**LULUS — Tidak ditemukan bug kritis atau blocker pada source code.**

Seluruh pipeline preprocessing, validasi dataset, inferensi, perhitungan metrik, serta skrip eksekusi Code Ocean sesuai dengan notebook penelitian asli ([klasifikasi_batik_keraton_final.ipynb](klasifikasi_batik_keraton_final.ipynb)) dan bebas dari:

- path absolut Windows hardcoded,
- double normalization (`/ 255` atau `preprocess_input`),
- kode pelatihan (`fit()` / `compile=True`),
- modifikasi file penelitian asli.

---

## 2. Pemeriksaan yang Lulus

| Kategori | Pemeriksaan | Hasil |
| --- | --- | --- |
| **Sintaks & kompilasi** | `py_compile` pada `codeocean_capsule/code/preprocessing.py` dan `codeocean_capsule/code/test.py` | **PASS** (exit code `0`) |
| **Pemindaian pola terlarang** | Scan `C:\`, `maull`, `Final Project`, `preprocess_input`, `createCLAHE`, `/ 255`, `fit(`, `compile=True` | **PASS** (hanya komentar docstring di `preprocessing.py:7`) |
| **Pemuatan model** | `keras.models.load_model(model_path, compile=False)` (`test.py:668`) | **PASS** |
| **Normalisasi internal** | Validasi programatis layer `rescale_minus1_1` (`scale=1/127.5`, `offset=-1`) (`preprocessing.py:95-126`) | **PASS** |
| **Mode inferensi** | `model(batch, training=False)` sehingga `Dropout` & `BatchNormalization` dalam mode evaluasi (`test.py:275`) | **PASS** |
| **Preprocessing gambar** | `cv2.imdecode(..., IMREAD_COLOR \| IMREAD_IGNORE_ORIENTATION)` → BGR→RGB → `cv2.INTER_AREA` → `float32 [0, 255]` (`preprocessing.py:32-82`) | **PASS** |
| **Integritas hash** | MD5 + `pixel_sha256` (`int64<` shape header + RGB bytes) cocok dengan notebook asli | **PASS** (`0` mismatch pada 187 citra) |
| **Skrip Bash (`run`, `postInstall`)** | Shebang `#!/usr/bin/env bash`, `set -euo pipefail`, LF-only, tanpa CRLF dan tanpa BOM | **PASS** |
| **Konsistensi dependensi** | `code/requirements.txt` dan `environment/postInstall` memuat 8 dependensi langsung terpin yang sama | **PASS** |
| **Preservasi file asli** | SHA-256 `klasifikasi_batik_keraton_final.ipynb`, `proposed_model.keras`, dan `s1_mobilenetv2.keras` identik sebelum & sesudah | **PASS** |
| **Keamanan Git (`.gitignore`)** | Mengecualikan `.venv-deploy/`, `/Dataset Batik Keraton/`, `/batik_keraton_results/`, `/batik_keraton_results.zip`, `/codeocean_capsule/data/`, `/codeocean_capsule/results/`, `__pycache__/`, `WhatsApp Image*` | **PASS** |

---

## 3. Temuan Minor (Non-Blocker)

| Tingkat | Lokasi | Temuan | Dampak | Rekomendasi |
| --- | --- | --- | --- | --- |
| **Low-Med** | `codeocean_capsule/code/test.py:181-250` | `extra_files` dihitung dan disimpan di JSON, tetapi tidak memicu error atau peringatan di console jika ada gambar ekstra di `testing_dataset/`. | Aman selama `testing_dataset/` berisi tepat 187 file (kondisi saat ini). | Tambahkan log peringatan (atau opsi `--strict-no-extra`) jika `extra_files_count > 0`. |
| **Low** | `codeocean_capsule/code/test.py:30` | `from PIL import Image` tidak terpakai (`PIL.__version__` sudah diambil lewat `import PIL`). | Kosmetik saja. | Hapus import `Image`. |
| **Low** | `codeocean_capsule/code/test.py:271-273` | Parameter `--batch-size <= 0` tidak divalidasi lebih awal sebelum masuk `range(...)`. | Error pesan Python kurang eksplisit bila input salah. | Tambahkan `if batch_size <= 0: raise ValueError(...)`. |
| **Low** | `codeocean_capsule/code/test.py:400-404, 455, 557` | Judul plot (`n=187`, `MobileNetV2 Scenario 1`) dan `labels=[0, 1, 2, 3]` di `compare_with_reference` ditulis statis. | Akurat untuk kapsul ini; kurang generik jika dipakai ulang. | Ambil dinamis dari `len(y_true)`, `model_config`, dan `list(range(len(classes)))`. |
| **Low** | `codeocean_capsule/code/test.py:152-179` | Tidak ada validasi eksplisit keunikan `relative_path`, `md5`, dan `pixel_sha256` di dalam manifest (meski `merge(..., validate="one_to_one")` tetap menangkap duplikat `relative_path`). | Risiko kecil karena manifest sudah terverifikasi. | Tambahkan pengecekan `is_unique` pada 3 kolom tersebut. |
| **Low** | `codeocean_capsule/code/test.py:376-385` | Baris `accuracy` pada `classification_report.csv` mengisi kolom `precision`, `recall`, dan `f1-score` dengan nilai akurasi yang sama. | Wajar untuk format tabel datar, hanya perlu diperhatikan saat pembacaan CSV. | Dokumentasikan atau biarkan sesuai kebutuhan tabel datar. |
| **Low** | `codeocean_capsule/environment/postInstall:4` | Menggunakan `pip install` langsung alih-alih `python3 -m pip install`. | Umumnya aman di Code Ocean Ubuntu 22.04. | Gunakan `python3 -m pip install --no-cache-dir` agar lebih tahan terhadap perbedaan `PATH`. |
| **Info** | `codeocean_capsule/code/__pycache__/` | Bytecode cache lokal terbentuk akibat kompilasi/eksekusi di Windows. | Sudah di-gitignore. | **Jangan di-upload** ke `/code` di Code Ocean. |
| **Info** | `git status` | Tercatat `D klasifikasi_batik_keraton.ipynb` (sudah ada sebelum Phase 10). | Tidak terkait implementasi Phase 10. | Biarkan atau rapikan terpisah saat manajemen repo. |

---

## 4. Blocker Eksternal (Di Luar Source Code)

1. **Lisensi dataset belum terverifikasi**
   - Izin redistribusi untuk <https://www.kaggle.com/datasets/stefaron/dataset-batik-keraton> (dan dataset sumber terkait) belum dapat diverifikasi secara otomatis.
   - **Tindakan wajib:** periksa manual badge lisensi di halaman Kaggle dan simpan kapsul Code Ocean dalam status **private** sampai izin redistribusi jelas.
2. **Eksekusi Linux / Code Ocean belum diuji**
   - Validasi lokal baru dijalankan pada Windows Python `3.10.4` (`opencv-python-headless==4.12.0.88`).
   - Build `postInstall`, permission `chmod +x /code/run`, dan **Reproducible Run** pada Ubuntu 22.04 / Python `3.10.12` masih harus dijalankan langsung di Code Ocean.

---

## 5. Ringkasan Reproducibility (Validasi Lokal Windows)

Referensi lengkap tersedia di [VALIDATION_REPORT.md](VALIDATION_REPORT.md) dan `codeocean_capsule/results/reproducibility_report.json`:

- **Dataset testing:** `187` citra (`Kawung`: 54, `Mega Mendung`: 49, `Parang`: 42, `Truntum`: 42), `0` error/mismatch.
- **Accuracy:** `90.91%` (`170 / 187`, `abs diff = 0.0`).
- **Macro Precision / Recall / F1 / Specificity / AUC:** `90.89%` / `91.36%` / `91.06%` / `96.96%` / `0.9813` (`abs diff = 0.0`).
- **Test Loss (SCCE):** `0.320651` (`abs diff = 0.0`).
- **Per-image label match:** `187 / 187` (`100.00%`), confusion matrix **identik**, `max_probability_abs_diff = 2.979e-08`.
- **Waktu inferensi CPU:** `3.82 detik` (`batch_size=32`), max `|sum(p) - 1| = 2.384e-07`.

---

## 6. Perintah Audit yang Dijalankan

```powershell
# Compile-check Python
.venv-deploy/Scripts/python.exe -m py_compile codeocean_capsule/code/preprocessing.py codeocean_capsule/code/test.py

# Cek status & diff .gitignore
git status -s
git diff .gitignore

# Scan pola terlarang / hardcoded path
Select-String -Path 'codeocean_capsule\code\*.py','codeocean_capsule\code\run','codeocean_capsule\code\requirements.txt','codeocean_capsule\environment\postInstall' `
  -Pattern 'C:\\|maull|Final Project|FInal Project|preprocess_input|createCLAHE|/ 255|/255|fit\(|compile=True' -CaseSensitive:$false
```

---

## 7. Daftar Dokumen Terkait

- [README.md](README.md)
- [VALIDATION_REPORT.md](VALIDATION_REPORT.md)
- [CODEOCEAN_UPLOAD_GUIDE.md](CODEOCEAN_UPLOAD_GUIDE.md)
- [diskusi.md](diskusi.md)
- [codeocean_capsule/code/README.md](codeocean_capsule/code/README.md)
