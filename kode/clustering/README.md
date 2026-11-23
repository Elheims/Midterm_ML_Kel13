# Task 3: Segmentasi pelanggan (clustering)

Semua angka, tabel, dan gambar Task 3 di laporan dibuat oleh skrip di folder ini, mulai dari data mentah
`clustering.csv.gz`. Hasil akhirnya adalah `cluster.csv` di root repositori (kolom `id_pelanggan, cluster`;
120.000 baris; label 0 sampai 5 untuk segmen dan −1 untuk anomali).

## Menjalankan ulang (satu perintah)

Kebutuhan: Python 3.11 (diuji pada 3.11.15) dan data dosen (tidak disimpan di repositori). Task 3 memakai
lingkungan sendiri, terpisah dari Task 2 yang memakai Python 3.14.

```bash
python -m venv .venv-clustering
.venv-clustering/bin/python -m pip install -r kode/clustering/requirements.txt
# Windows: .venv-clustering\Scripts\python.exe -m pip install -r kode/clustering/requirements.txt

# lokasi data: folder berisi clustering.csv.gz (bawaan: data/raw)
export DATA_DIR=/path/ke/data_uts_ml          # Windows PowerShell: $env:DATA_DIR = "C:\path\ke\data_uts_ml"

.venv-clustering/bin/python kode/clustering/run_all.py           # semua tahap
.venv-clustering/bin/python kode/clustering/run_all.py --quick   # hanya tahap yang dibutuhkan cluster.csv
```

| Mode | Isi | Waktu (CPU 16 thread, tanpa GPU) |
|---|---|---|
| penuh | semua tahap di tabel bawah | sekitar 65 menit (06 dan 07 masing-masing 25–35 menit) |
| `--quick` | 03, 04, 05, 10, 11, 12 | sekitar 3 menit |

Kedua mode mulai dari data mentah; mode cepat tidak memakai tabel yang tersimpan. Setiap skrip dijalankan
sebagai proses terpisah dan keluarannya disimpan di `kode/outputs/clustering/<nama>.log`. Proses berhenti pada
tahap pertama yang gagal. Di akhir, `run_all.py` mencetak MD5 `cluster.csv`; hasil kami
`02dadaa8c1d141b631796d2c9148c81a`.

## Mereproduksi satu angka (misalnya saat ujian lisan)

Tidak perlu run penuh 65 menit. Setiap skrip bisa dijalankan sendiri, karena tabel dari tahap yang lama
(`fs_relevance.csv`, `fs_selection.csv`, `k_scan.csv`, `gmm_regcovar.csv`, `profile_segments.csv`) sudah ada di
repositori. Pada clone baru, jalankan dulu persiapan (sekitar 25 detik), yang membuat data olahan di
`data/processed/`:

```bash
python kode/clustering/03_preprocess.py && python kode/clustering/05_select_features.py
```

Lalu jalankan skrip untuk angka yang diminta. Hasilnya tercetak di layar dan tersimpan di
`kode/outputs/clustering/tables/`; bandingkan dengan `git diff`.

| Angka di laporan | Bagian | Skrip | Waktu | File hasil |
|---|---|---|---|---|
| Tabel 1 (masalah data), skewness | a | `03_preprocess.py` | 20 detik | `prep_rules.csv`, `prep_skew.csv` |
| AUC blok tanpa order, recency 8,5 / 25,2 / 38,5 hari | a | `02_check_zero_block.py` | 20 detik | `zero_block_auc.csv`, log |
| Tabel 2 (seleksi fitur) | b | `04_feature_tests.py`, lalu `05_select_features.py` | 2 menit | `fs_relevance.csv`, `fs_selection.csv` |
| Tabel 3, diagnostik K = 4 dan GMM | c, d | `08_compare_methods.py` | 3 menit | `methods_*.csv`, `hdbscan_grid.csv` |
| Gambar 1a, 1c (stabilitas, silhouette) | d | `06_k_scan.py` | 34 menit | `k_scan.csv` |
| Gambar 1b (BIC), `reg_covar` | c, d | `07_gmm_regcovar.py` | 25 menit | `gmm_regcovar.csv` |
| Tabel 4 (stabilitas) | e | `09_stability.py` | 2 menit | `stability_*.csv` |
| Bagian g (bot, jarak, detektor, biaya ARI) | g | `10_anomalies.py` | 10 detik | `anomaly_*.csv` |
| Gambar 2–3, Tabel 5, uji gagasan aksi | f | `10_anomalies.py`, lalu `11_profiles.py` | 20 detik | `profile_*.csv` |
| `cluster.csv` | – | `10_anomalies.py`, `11_profiles.py`, lalu `12_cluster_csv.py` | 25 detik | `cluster.csv` (MD5 di atas) |

Jalur ini sudah diuji pada clone baru: persiapan + `09_stability.py` dan persiapan + 10 → 12 menghasilkan tabel
dan `cluster.csv` yang identik dengan versi di repositori.

## Tahap

Urutan tetap, karena setiap tahap membaca file dari tahap sebelumnya. Tabel ada di `kode/outputs/clustering/tables/`.

| Skrip | Bagian soal | Isi | Keluaran utama |
|---|---|---|---|
| `01_audit.py` | a | audit data: validitas, nilai kosong, porsi, outlier, redundansi | `audit_*.csv` |
| `02_check_zero_block.py` | a | cek apakah pelanggan tanpa order berbeda dari yang lain | `zero_block_*.csv` |
| `03_preprocess.py` | a | pembersihan, transformasi, deteksi bot | `prep_*.csv`, data di `data/processed/` |
| `04_feature_tests.py` | b | uji relevansi dan redundansi fitur | `fs_relevance.csv`, `fs_redundancy.csv` |
| `05_select_features.py` | b | pilih fitur dan bobot per kelompok | `fs_selection.csv` |
| `06_k_scan.py` | c, d | silhouette, BIC, dan stabilitas untuk K = 2 sampai 15 | `k_scan.csv` |
| `07_gmm_regcovar.py` | c, d | GMM dengan batas bawah varians | `gmm_regcovar.csv` |
| `08_compare_methods.py` | c | bandingkan empat metode untuk K = 4 sampai 7 | `methods_*.csv`, `hdbscan_grid.csv` |
| `09_stability.py` | e | stabilitas model final dengan ARI (bootstrap dan subsampel) | `stability_*.csv` |
| `10_anomalies.py` | g | anomali (bot) untuk label −1 | `anomaly_*.csv` |
| `11_profiles.py` | f | nama segmen, profil, dan aksi pemasaran | `profile_*.csv` |
| `12_cluster_csv.py` | – | tulis dan cek `cluster.csv` | `cluster.csv` |
| `13_report_figures.py` | c, d, f | gambar pemilihan K, profil segmen, porsi pendapatan | `kode/laporan/figures/clustering_*.png` |
| `fig_anomaly_evidence.py` | g | gambar bukti anomali | `kode/laporan/figures/clustering_anomali_*.png` |

`coda.py` berisi fungsi bantu untuk data porsi (dipakai oleh 03 dan 05). `figstyle.py` mengatur gaya
gambar laporan (bahasa Indonesia, desimal koma, palet yang sama untuk semua gambar). `00_explore.ipynb` hanya untuk
melihat data dan tidak dijalankan oleh `run_all.py`.

## Model final

K-Means dengan K = 6 (`n_init=10`, `random_state=42`) pada 28 fitur hasil seleksi, dengan transformasi akar
untuk data porsi dan bobot per kelompok fitur. Model ini dilatih pada 118.200 pelanggan; 1.800 bot diberi
label −1.

| Label | Segmen |
|---|---|
| 0 | Pelanggan Dorman |
| 1 | Loyal Aktif |
| 2 | Premium |
| 3 | Pelanggan Baru Penjelajah |
| 4 | Paylater Sering Retur |
| 5 | Pemburu Promo |
| −1 | Anomali (bot) |

Nomor label tidak berpengaruh pada ARI. Nama segmen ditentukan dari ukuran (misalnya porsi paylater
tertinggi), bukan dari nomor label.

## Reproduksibilitas

- Seed `42` (`kode/common/config.py`) untuk semua model, pembagian data, dan sampel acak.
- Versi library ditetapkan di `requirements.txt` di folder ini.
- Dijalankan pada CPU. Beberapa tahap memakai 8 proses paralel (joblib); setiap proses punya seed sendiri,
  sehingga hasilnya tidak bergantung pada urutan selesainya proses.
