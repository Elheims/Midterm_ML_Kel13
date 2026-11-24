# Dokumentasi Kode UTS Machine Learning — Kelompok 13

Repositori ini memuat seluruh kode implementasi, pipeline reproduksi data mentah, validasi, pemodelan machine learning klasik, kuantifikasi ketidakpastian, analisis error, serta pembuatan seluruh tabel dan gambar laporan untuk **Ujian Tengah Semester (UTS) Praktik Machine Learning**.

Seluruh task dirancang untuk dapat direproduksi secara mandiri (*self-contained*) dengan **satu perintah** (*one-command reproduction*) sesuai standar integritas akademik dan ketentuan ujian.

---

## 1. Ringkasan Tugas & Pembagian Peran

Ujian ini terdiri atas 3 tugas utama dengan alokasi total 100 poin (85 poin tugas kelompok + 15 poin ujian lisan individual):

| Task | Topik & Domain | Output Submission | Metrik Evaluasi & Poin | Anggota Penanggung Jawab |
|---|---|---|---|---|
| **Task 1** | **Regresi:** Estimasi Waktu Pengiriman Paket Logistik | `prediksi_regresi.csv`<br>(kolom: `id_paket, p50, p90`) | **30 Poin:**<br>• Audit & Validasi (10)<br>• Model & Tuning (8)<br>• Uncertainty & Analisis (6)<br>• Hidden Test Set (6: Pinball q=0.5 [3], Pinball & Coverage q=0.9 [3]) | **Alifia** |
| **Task 2** | **Klasifikasi:** Deteksi Fraud Transaksi Pembayaran | `prediksi_klasifikasi.csv`<br>(kolom: `id_transaksi, prob, tandai`) | **30 Poin:**<br>• Label Audit & Validasi (9)<br>• Fitur & Model (8)<br>• Kalibrasi & Keputusan (7)<br>• Hidden Test Set (6: PR-AUC [3], Total Cost [3]) | **Sandy** |
| **Task 3** | **Clustering:** Segmentasi Pelanggan E-Commerce | `cluster.csv`<br>(kolom: `id_pelanggan, cluster`) | **25 Poin:**<br>• Preprocessing & Fitur (8)<br>• Metode & Pemilihan K (6)<br>• Stabilitas, Profil & Anomali (6)<br>• Hidden Reference (5: ARI) | **Abdu** |

---

## 2. Struktur Direktori `kode/`

```text
kode/
├── run_all.py              # Satu perintah untuk mereproduksi Task 1, 2, dan 3
├── regresi.ipynb           # Notebook utama Task 1: Estimasi waktu pengiriman (P50 & P90)
├── klasifikasi_fraud.ipynb # Notebook utama Task 2: Deteksi fraud transaksi
├── requirements.txt        # Dependensi pustaka untuk Task 1 dan Task 2 (Python 3.11–3.14)
├── README.md               # Dokumentasi utama folder kode ini
│
├── clustering/             # Pipeline modular Task 3 (Segmentasi pelanggan)
│   ├── run_all.py          # Runner otomatis seluruh tahapan Task 3
│   ├── requirements.txt    # Dependensi khusus Task 3 (Python 3.11)
│   ├── README.md           # Panduan eksekusi detail per skrip Task 3
│   ├── 01_audit.py s.d. 13_report_figures.py # Skrip tahapan audit s.d. gambar
│   └── coda.py, figstyle.py # Modul data komposisi dan visualisasi
│
├── common/                 # Modul konfigurasi bersama
│   └── config.py           # Random seed (42), path direktori, dan konstanta global
│
├── docs/                   # Log AI usage dan catatan teknis clustering
│   ├── ai_usage_log.md     # Log kepatuhan penggunaan alat AI
│   └── clustering_*.md
│
├── outputs/                # Folder artefak numerik, log eksekusi, dan tabel analisis
│   └── clustering/
│       ├── tables/         # 31 tabel hasil audit, stabilitas, profil segmen, anomali
│       └── *.log           # Log eksekusi tiap tahapan
│
└── laporan/                # Sumber LaTeX laporan lengkap (maksimal 18 halaman)
    ├── main.tex            # File dokumen utama LaTeX (kompilasi via Tectonic)
    ├── sections/           # Bagian teks laporan per-task (.tex)
    └── figures/            # Visualisasi keluaran Task 1, 2, dan 3 untuk laporan
```

### Reproduksi Semua Task (Satu Perintah)

Letakkan seluruh berkas data mentah dosen di `data/raw/` (atau atur variabel lingkungan `DATA_DIR`), lalu jalankan dari root repositori:

```bash
python kode/run_all.py                  # jalankan Task 1, 2, dan 3 secara berurutan
python kode/run_all.py --task 1         # hanya Task 1 (regresi)
python kode/run_all.py --task 2         # hanya Task 2 (klasifikasi)
python kode/run_all.py --task 3         # hanya Task 3 (clustering, penuh ±65 menit)
python kode/run_all.py --task 3 --quick # hanya Task 3 mode cepat (±3 menit, hasilkan cluster.csv)
```

> **Catatan lingkungan:** Task 1 & 2 menggunakan `kode/requirements.txt` (plus `shap` untuk Task 1), sedangkan Task 3 menggunakan `kode/clustering/requirements.txt` (Python 3.11). Untuk reproduksi terpisah tiap task, lihat bagian 3–5 di bawah.

---

## 3. Task 1 (Regresi): Estimasi Waktu Pengiriman Paket

* **Penanggung Jawab:** Alifia
* **Tujuan Bisnis:** Perusahaan logistik ingin memberikan estimasi tiba yang akurat kepada pembeli saat paket di-pickup oleh kurir.
* **Target Prediksi:** `durasi_jam` (waktu pengiriman dalam jam) untuk paket periode **September–Oktober 2025** sebagai estimasi median (**P50**) dan batas atas ketidakpastian 90% (**P90**).
* **Batasan Mutlak Soal:** Semua fitur yang digunakan **harus tersedia saat pickup** (`tgl_pickup`).

### A. Perintah Reproduksi (One-Command Reproducibility)

Semua angka, tabel, dan gambar Task 1 di laporan dibuat ulang secara otomatis langsung dari data mentah (`regresi_train.csv` / `regresi_train_csv_1.gz` dan `regresi_test.csv` / `regresi_test_csv.gz`):

```bash
# 1. Pasang dependensi
pip install -r kode/requirements.txt

# 2. Set lokasi folder data mentah (opsional jika diletakkan di root repo, data/, atau ~/Downloads)
export DATA_DIR=/path/ke/data_uts_ml          # Windows PowerShell: $env:DATA_DIR = "C:\path\ke\data_uts_ml"

# 3. Jalankan seluruh pipeline Task 1
jupyter nbconvert --to notebook --execute --inplace kode/regresi.ipynb
```

*Catatan waktu eksekusi:* ±15–20 menit pada CPU modern (tanpa GPU). Tersedia flag `FAST = True` di sel setup untuk memeriksa fungsionalitas kode dalam ±2 menit (subsample 60.000 baris).

### B. File & Keluaran (Outputs)

| File | Fungsi |
|---|---|
| `regresi.ipynb` (dan `regesi.ipynb`) | Satu-satunya notebook Task 1 yang mencakup: audit data, deteksi data leakage (`jumlah_scan`), eliminasi drift (`f30`), rekayasa fitur (kalender tanggal kembar, target encoding berbobot waktu), komparasi skema validasi, baseline & model kuantil LightGBM, kalibrasi Conformal Mondrian, analisis error per segmen, interpretasi SHAP/PDP, serta penulisan `prediksi_regresi.csv`. |
| `prediksi_regresi.csv` | File submission di root repositori: kolom `id_paket, p50, p90` (tepat 60.001 baris termasuk header, tanpa nilai kosong/negatif, $p90 \ge p50$). |
| `output/results.json` | Seluruh metrik numerik laporan tersimpan terstruktur untuk verifikasi otomatis. |
| `output/*.png` (di `kode/laporan/figures/`) | Gambar laporan: komparasi validasi (`b_cv_comparison.png`), cakupan conformal (`f_coverage_breakdown.png`), pinball breakdown (`f_pinball_breakdown.png`), SHAP (`g_shap_summary.png`), dan PDP (`g_pdp.png`). |

### C. Implementasi Terperinci Sesuai Rubrik Penilaian

#### a. Data Audit & Ketersediaan Fitur (Bobot: Bagian dari 10 Poin)
* **Karakteristik Data:** 250.000 baris latih (Januari–Agustus 2025) dan 60.000 baris uji (September–Oktober 2025). Tidak ditemukan duplikasi ID atau overlap antar dataset.
* **Fitur Tidak Tersedia Saat Pickup (Data Leakage Fatal):**
  * *Temuan:* Fitur `jumlah_scan` pada data latih bernilai 1 s.d. 97 (rata-rata 9.65). Namun pada data uji, nilainya hanya 1 s.d. 5 (hanya event scan awal penjemputan). Fitur ini terakumulasi selama perjalanan paket hingga tiba, sehingga **tidak tersedia saat pickup**.
  * *Bukti Kuantitatif (Adversarial Validation):* Model classifier LightGBM yang membedakan train vs test pada fitur numerik mentah menghasilkan AUC 0.115 dengan gain dominan pada `jumlah_scan`.
  * *Pengukuran Dampak (Ablasi):* Jika `jumlah_scan` digunakan dalam model dan diuji dengan pola scan data uji, rata-rata pinball loss membengkak drastis dari **9.31 jam ke 15.57 jam** (rusak parah). Menghapus `jumlah_scan` menghasilkan pinball loss 10.81 jam yang realistis dan bebas bocoran.
* **Fitur Pergeseran Pola Waktu / Drift (`f30`):**
  * Rata-rata fitur `f30` naik secara monoton murni tiap bulan: 0.055 (Jan) $\to$ 0.189 (Feb) $\to$ 0.424 (Apr) $\to$ 0.780 (Jul) $\to$ 0.907 (Agu), dengan korelasi Spearman mendekati nol terhadap target. Nilai test berada di luar rentang train. `f30` merupakan proxy waktu sintetis murni dan wajib dibuang (`DROP_ALL = ['jumlah_scan', 'f30']`).
* **Pembersihan Nilai Sentinel & Outlier:**
  * `jarak_km == 9999` (456 baris) dan `jarak_km == 0` (703 baris) merupakan nilai sentinel hilang. Standar deviasi jarak per pasangan `(kota_asal, kota_tujuan)` adalah tepat 0.0 (jarak bersifat deterministik). Nilai sentinel diimputasi persis menggunakan nilai median jarak per rute tersebut, ditambah indikator biner `jarak_invalid`.
  * `umur_akun_penjual_hari > 5000` (1.332 baris) di-cap pada persentil 99.5% (disertai indikator `umur_outlier`).
  * Nilai hilang pada `berat_kg` (5.56%, mayoritas pada layanan kargo 32.9%) ditandai flag biner `berat_na` dan diimputasi median per layanan, serta dihitung fitur turunan `densitas = berat_kg / volume_liter`.
  * Rekayasa fitur kalender: fitur `twin_gap` dan `twin_window` untuk mendeteksi event tanggal kembar (5.5, 9.9, 10.10) yang memicu lonjakan antrean hub (median antrean melonjak dari ~500 ke >15.000) dan penambahan durasi pengiriman. Fitur `holiday_like` (26 Maret–7 April 2025).

#### b. Skema Validasi Berbasis Waktu vs Random CV (Bobot: Bagian dari 10 Poin)
* **Desain Validasi Realistis (Time-Expanding Split):**
  * Skenario nyata adalah memprediksi bulan-bulan berikutnya (September–Oktober 2025). Maka data latih (Jan–Agu) dibagi secara temporal:
    * **Bulan 1–6 (Jan–Jun):** Training awal dan tuning hyperparameter (time-expanding fold bulan 4, 5, 6).
    * **Bulan 7 (Jul):** Data kalibrasi ketidakpastian (*conformal calibration*).
    * **Bulan 8 (Agu):** Holdout validation set yang jujur (mensimulasikan prediksi bulan depan).
* **Komparasi Kuantitatif dengan Random CV:**
  * **Random 5-Fold CV:** Rata-rata Pinball Loss = **9.685 jam** (terlalu optimis karena kebocoran temporal acak).
  * **Time-Expanding CV:** Rata-rata Pinball Loss = **9.977 jam**.
  * **Holdout Nyata Bulan Agustus:** Rata-rata Pinball Loss = **10.754 jam**.
  * *Kesimpulan:* Time-expanding CV jauh lebih jujur dan mencerminkan degradasi performa pada data masa depan akibat variasi operasional bulanan.

#### c. Pemodelan & Tuning Hyperparameter (Bobot: 8 Poin)
Tuning hyperparameter (random search 8 iterasi) dilakukan **hanya di dalam skema validasi** (bulan 1–6) tanpa melihat data bulan Juli/Agustus:
1. **Baseline Sederhana:** Kuantil empiris P50 dan P90 per grup kombinasi `(layanan, pulau_tujuan)`.
2. **Model Lanjutan 1 (Ridge Log-Target):** Model linier teregularisasi $L_2$ dengan target logaritma natural `np.log(durasi_jam)` dan estimasi kuantil residual per layanan.
3. **Model Lanjutan 2 (LightGBM Quantile Regression):** Pelatihan dua booster LightGBM terpisah untuk $\alpha = 0.5$ (median) dan $\alpha = 0.9$ (kuantil ke-90) pada target `np.log(durasi_jam)`.
* **Perbandingan di Data Holdout (Bulan Agustus):**
  * Target `durasi_jam` memiliki skewness tinggi (maksimum 25.452 jam). Pelatihan LightGBM langsung pada target mentah menghasilkan performa inferior dan tidak stabil terhadap outlier ekstrim.
  * Model LightGBM dengan target logaritma natural (`np.log(durasi_jam)`) lalu dieksponensialkan kembali secara konsisten mengungguli baseline dan target mentah.
* **Hyperparameter Terbaik (LightGBM):** `num_leaves: 31`, `min_child_samples: 200`, `learning_rate: 0.06`, `lambda_l2: 10.0`, `feature_fraction: 0.7`.

#### d. Penanganan Kategori (High-Cardinality & Unseen Categories)
* **Kategori Kardinalitas Tinggi (`kota_tujuan`):**
  * Dikelola dengan **Time-Aware Target Encoding (`TimeTE`)**: Untuk baris pada bulan $m$, rata-rata log-durasi hanya dihitung dari transaksi bulan $< m$ dengan bobot smoothing $m=30$ terhadap prior global.
  * *Hasil Ablasi:* Penambahan TimeTE menurunkan pinball loss dibandingkan hanya menggunakan `pulau_tujuan` atau frekuensi kota saja.
* **Unseen Categories di Data Uji:**
  * Kategori kategorikal rendah (`layanan`, `mitra_kurir`, `hub_asal`, `kota_asal`, `pulau_tujuan`) dikunci kategorinya (`pd.Categorical`). Kategori baru di data uji otomatis menjadi NaN dan ditangani oleh split internal LightGBM.
  * Kategori baru pada `kota_tujuan` di data uji langsung diimputasi dengan nilai **prior global** `TimeTE` (rata-rata durasi keseluruhan di data latih).

#### e. Kuantifikasi Ketidakpastian (Uncertainty) & Kalibrasi Conformal (Bobot: 6 Poin)
* **Masalah Undercoverage P90 Mentah:**
  * Prediksi P90 mentah dari LightGBM sering kali mengalami deviasi cakupan (*undercoverage*) pada kategori layanan tertentu (misalnya pada layanan hemat cakupan hanya ~86%).
* **Solusi: Mondrian Conformal Prediction per Layanan:**
  * Menghitung non-conformity score $s_i = \log(y_i) - \log(\hat{p}_{90, i})$ pada data kalibrasi (bulan Juli).
  * Menghitung offset kuantil $\hat{q}_{0.9}$ secara terpisah per kelompok `layanan` (Mondrian group), lalu menerapkannya:
    $$\hat{p}_{90, \text{cal}} = \exp(\log(\hat{p}_{90}) + \text{offset}_{\text{layanan}})$$
  * *Hasil:* Cakupan empiris P90 di data holdout Agustus meningkat secara adil dan merata mencapai target **$\ge 90\%$ di seluruh jenis layanan** (ekspres: 90.2%, hemat: 90.1%, kargo: 90.3%, reguler: 90.1%).
* **Jaminan Integritas Pasca-Pemrosesan:**
  * Memastikan secara mutlak bahwa $P90 \ge P50 \times 1.0001$.
  * Membulatkan hasil ke 2 desimal, dan jika terjadi pembulatan yang membuat $P90 < P50$, nilai $P90$ dipaksa sama dengan $P50$.

#### f. Analisis Error & Interpretasi Model (Bobot: 6 Poin)
* **Breakdown Error Berdasarkan Dimensi Logistik:**
  * Dilakukan evaluasi metrik Pinball Loss ($q=0.5, q=0.9$), Cakupan P90 (sebelum vs sesudah conformal), dan median bias logaritma pada data holdout berdasarkan:
    1. `layanan` (ekspres, hemat, kargo, reguler)
    2. `pulau_tujuan` (Jawa, Sumatera, Kalimantan, Sulawesi, Bali-Nusa, Maluku-Papua)
    3. `mitra_kurir` (K1 s.d. K6)
  * Menunjukkan disparitas durasi terjauh pada rute antarpulau dan efisiensi antarmitra kurir.
* **Interpretasi Model:**
  * **TreeExplainer SHAP:** Fitur paling penting terhadap durasi pengiriman adalah `jarak_km`, disusul `te_kota_tujuan` (target encoding kota tujuan), `densitas`, `antrean_hub_asal`, dan `jam_pickup`.
  * **Partial Dependence Plots (PDP):** Menunjukkan kurva hubungan non-linier antara jarak tempuh dan antrean hub terhadap ekspektasi jam pengiriman paket.

### D. Panduan Reproduksi Cepat (Ujian Lisan / Oral Exam 5 Menit)

Saat ujian lisan, dosen dapat meminta mereproduksi salah satu angka dari laporan secara langsung dalam waktu maksimal 5 menit. Berikut pintasan verifikasi cepat di Python/Jupyter:

1. **Verifikasi Integritas File Prediksi (`prediksi_regresi.csv`):**
   ```python
   import pandas as pd
   df = pd.read_csv("prediksi_regresi.csv")
   print("Shape:", df.shape)                         # Wajib: (60000, 3)
   print("Kolom:", list(df.columns))                # Wajib: ['id_paket', 'p50', 'p90']
   print("Validasi p90 >= p50:", (df.p90 >= df.p50).all()) # Wajib: True
   print("Missing values:", df.isna().sum().to_dict())      # Wajib: 0 di semua kolom
   print(df.describe().round(2))
   ```

2. **Verifikasi Angka Bukti Audit & Leakage:**
   Buka `kode/regresi.ipynb` -> Jalankan Sel 4 (Audit) dan Sel 6 (Adversarial & Drift). Angka sentinel jarak (9999: 456, 0: 703), drift `f30` (0.055 $\to$ 0.907), dan adversarial AUC muncul dalam <30 detik.

3. **Verifikasi Komparasi Validasi (Random CV vs Time CV):**
   Buka `kode/regresi.ipynb` -> Jalankan Sel 12. Nilai `{'random_5fold': 9.685, 'time_expanding': 9.977, 'agustus_nyata': 10.754}` langsung tercetak.

4. **Verifikasi Cakupan Kalibrasi Conformal (Mondrian P90):**
   Buka `kode/regresi.ipynb` -> Jalankan Sel 16. Cakupan P90 sebelum kalibrasi vs sesudah kalibrasi Conformal tercetak per layanan (ekspres, hemat, kargo, reguler $\ge 90\%$).

---

## 4. Task 2 (Klasifikasi): Deteksi Fraud Transaksi

* **Penanggung Jawab:** Sandy
* **Tujuan Bisnis:** Divisi pembayaran ingin menandai (*flag*) transaksi berisiko untuk ditinjau manual sebelum diproses. Prevalensi fraud sekitar 1% transaksi, dan biaya tinjauan manual adalah Rp 25.000 per transaksi.
* **Target Prediksi:** Probabilitas fraud (`prob`) dan keputusan penandaan (`tandai`) untuk transaksi September–Oktober 2025.
* **Fungsi Biaya:** $\text{Total Cost} = \sum \text{nominal (fraud yang lolos)} + 25.000 \times (\text{jumlah transaksi ditandai})$.

### A. Perintah Reproduksi

```bash
pip install -r kode/requirements.txt                           # Python 3.14 (diuji pada 3.14.7)
export DATA_DIR=/path/ke/data_uts_ml          # Windows PowerShell: $env:DATA_DIR = "C:\path\ke\data_uts_ml"
jupyter nbconvert --to notebook --execute --inplace kode/klasifikasi_fraud.ipynb
```

Waktu eksekusi: ±9 menit (Linux) sampai ±24 menit (Windows) pada CPU 12 inti, tanpa GPU.

### B. Keluaran & Keputusan Desain Utama

* **File Submission:** `prediksi_klasifikasi.csv` di root repositori (kolom: `id_transaksi, prob, tandai`, 106.674 baris).
* **Fitur Dikeluarkan:** `flag_review_manual` (terbentuk setelah transaksi dan tidak informatif di data uji) dan `v15` (tren waktu artifisial).
* **Label Belum Matang (Maturity Embargo):** 28 hari terakhir data latih (mulai 4 Agt 2025) tidak dipakai sebagai label latih maupun fitur berbasis label; validasi memakai embargo 28 hari yang sama.
* **Fitur Riwayat:** Fitur agregasi riwayat pengguna dan merchant berbasis jendela waktu tetap (*fixed window*), bukan akumulasi sejak awal log.
* **Keputusan Penandaan:** $\text{tandai} = 1$ jika $k \times prob \times nominal > 25.000$, dengan $prob$ terkalibrasi (Platt scaling dengan jangkar prevalensi) dan $k = 1$.

---

## 5. Task 3 (Clustering): Segmentasi Pelanggan

* **Penanggung Jawab:** Abdu
* **Tujuan Bisnis:** Tim pemasaran ingin membagi sekitar 120.000 pelanggan menjadi segmen yang bermakna dan dapat ditindaklanjuti secara komersial.
* **Metode Evaluasi:** Adjusted Rand Index (ARI) terhadap referensi tersembunyi dosen pada akun normal (anomali referensi dikecualikan).

### A. Perintah Reproduksi

```bash
python -m venv .venv-clustering
.venv-clustering/bin/python -m pip install -r kode/clustering/requirements.txt   # Python 3.11
export DATA_DIR=/path/ke/data_uts_ml          # folder data mentah clustering.csv.gz
.venv-clustering/bin/python kode/clustering/run_all.py          # semua tahap, ±65 menit
.venv-clustering/bin/python kode/clustering/run_all.py --quick  # hanya pembuatan cluster.csv, ±3 menit
```

### B. Keluaran & Model Final

* **File Submission:** `cluster.csv` di root repositori (kolom: `id_pelanggan, cluster`, 120.000 baris; label 0–5 untuk segmen, dan −1 untuk anomali bot).
* **Model Final:** K-Means dengan $K = 6$ (`n_init=10, random_state=42`) pada 28 fitur hasil seleksi berbobot. Diterapkan pada 118.200 pelanggan normal, sedangkan 1.800 akun bot diisolasi dengan label $-1$.

| Label Cluster | Nama Segmen | Karakteristik Utama & Usulan Aksi Pemasaran |
|:---:|---|---|
| **-1** | **Anomali (Bot)** | 1.800 akun (1,5%): median 241 sesi/minggu, 150 wishlist, 200 klik iklan, durasi sesi 0,6 menit, konversi ~0. *Dikeluarkan dari segmentasi & kampanye.* |
| **0** | **Pelanggan Dorman** | 20,1% non-bot: recency 51 hari, 54% tanpa order 30 hari, COD 46% (vs 30%), voucher 45% (vs 51%). *Aksi: Penawaran win-back terbatas waktu khusus order COD.* |
| **1** | **Loyal Aktif** | 22,8% non-bot (47,7% pendapatan): 15 order/90 hari, 36% kebutuhan harian. *Aksi: Paket langganan kebutuhan harian.* |
| **2** | **Premium** | 14,0% non-bot (30,9% pendapatan): keranjang Rp590 rb (vs Rp184 rb), voucher 20%, iOS 78%. *Aksi: Akses awal produk baru tanpa diskon.* |
| **3** | **Pelanggan Baru Penjelajah** | 9,5% non-bot: member 3,4 bulan, 11,0 sesi/minggu, konversi 0,021. *Aksi: Insentif untuk order pertama atau kedua.* |
| **4** | **Paylater Sering Retur** | 9,9% non-bot: paylater 78% (vs 26%), tingkat retur 32,1% (vs 9,0%). *Aksi: Konfirmasi pesanan & info kebijakan retur saat checkout paylater.* |
| **5** | **Pemburu Promo** | 23,7% non-bot: voucher 81%, flash sale 68%, belanja malam 43%, keranjang Rp102 rb. *Aksi: Flash sale malam dengan minimum belanja.* |

Detail lengkap tiap skrip dan reproduksibilitas Task 3 ada di `kode/clustering/README.md`.

---

## 6. Kompilasi Laporan (LaTeX)

Dokumen laporan gabungan disusun menggunakan LaTeX pada folder `kode/laporan/` dengan batas maksimum 18 halaman (di luar lampiran).

* **File Induk:** `kode/laporan/main.tex`
* **Bagian Task:**
  * Task 1: `kode/laporan/sections/regresi.tex`
  * Task 2: `kode/laporan/sections/klasifikasi.tex`
  * Task 3: `kode/laporan/sections/clustering.tex` dan `clustering_lampiran.tex`

### Kompilasi PDF (menggunakan [Tectonic](https://tectonic-typesetting.github.io) 0.17.0):

```bash
cd kode/laporan
tectonic -X compile main.tex
cp main.pdf ../../laporan.pdf
```

---

## 7. Matriks Verifikasi Format Submission

Sebelum sinkronisasi commit dan merge pull request terakhir ke `main` branch sebelum deadline (24 Nov 2026 23:59), pastikan ketiga file output telah divalidasi otomatis:

| File Prediksi | Jumlah Baris | Format Kolom | Syarat Integritas & Nilai |
|---|---|---|---|
| `prediksi_regresi.csv` | 60.001 baris | `id_paket,p50,p90` | $p90 \ge p50 > 0$, numerik 2 desimal, ID unik sesuai test set |
| `prediksi_klasifikasi.csv` | 106.675 baris | `id_transaksi,prob,tandai` | $0.0 \le prob \le 1.0$, $tandai \in \{0, 1\}$, probabilitas terkalibrasi |
| `cluster.csv` | 120.001 baris | `id_pelanggan,cluster` | $cluster \in \{-1, 0, 1, 2, 3, 4, 5\}$, tepat 1.800 baris bernilai $-1$ |
| `kontribusi.md` | – | Markdown | Memuat tabel PR tiap anggota dan pernyataan kepatuhan AI |
| `laporan.pdf` | Maks. 18 hlm | PDF | Menjawab secara lengkap pertanyaan Task 1–3 beserta bukti angka |
