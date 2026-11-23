# Kode UTS Machine Learning, Kelompok 13

Setiap task punya bagian sendiri di bawah ini dengan perintah reproduksinya. Bagian Task 1 (regresi) ditambahkan
oleh anggota yang mengerjakannya.

## Task 2 (klasifikasi): deteksi fraud transaksi

Kode ada di `kode/` (`klasifikasi_fraud.ipynb` dan `fraud_lib.py`). Semua angka dan gambar Task 2 di laporan dicetak
dan dibuat oleh notebook itu, mulai dari data mentah, dengan satu perintah:

```bash
pip install -r kode/requirements.txt                           # Python 3.14 (diuji pada 3.14.7)
# lokasi data: folder berisi klasifikasi_train.csv.gz dan klasifikasi_test.csv.gz
export DATA_DIR=/path/ke/data_uts_ml          # Windows PowerShell: $env:DATA_DIR = "C:\path\ke\data_uts_ml"
jupyter nbconvert --to notebook --execute --inplace kode/klasifikasi_fraud.ipynb
```

Jika `DATA_DIR` tidak diset, kode mencari `data/` atau `data_uts_ml/` di root repositori, lalu
`~/Downloads/data_uts_ml`. Waktu eksekusi sekitar 9 menit (Linux) sampai 24 menit (Windows) pada CPU 12 inti, tanpa GPU.

| File | Fungsi |
| --- | --- |
| `klasifikasi_fraud.ipynb` | Notebook utama: audit data, validasi, fitur, model, imbalance, pergeseran pola, kalibrasi, keputusan, prediksi final, analisis error. |
| `fraud_lib.py` | Fungsi pendukung: pemuatan data, fitur riwayat, fitur label dengan jeda, skema validasi, model, metrik. |
| `requirements.txt` | Versi library Task 2. |

Keluaran:
* `prediksi_klasifikasi.csv` di root repositori (kolom `id_transaksi, prob, tandai`, 106.674 baris);
* gambar laporan di `kode/laporan/figures/klasifikasi_*.png`.

Variabel lingkungan opsional: `OUT_DIR` (folder keluaran CSV, bawaan `..`).

Task 2 memakai lingkungan sendiri (Python 3.14, versi library di `kode/requirements.txt`) dan seed 42; prediksi final
adalah rata-rata 3 seed (42, 43, 44). Pembagian data berbasis waktu sehingga deterministik. Versi library dicetak di
sel pertama notebook. Hasil bisa berbeda di digit terakhir bila jumlah thread LightGBM/XGBoost berbeda.

### Keputusan desain utama

* **Fitur dikeluarkan:** `flag_review_manual` (terbentuk setelah transaksi dan tidak informatif di data uji)
  dan `v15` (tren waktu). Bukti dan dampaknya ada di bagian 1 notebook.
* **Label belum matang:** 28 hari terakhir data latih (mulai 4 Agt 2025) tidak dipakai sebagai label latih
  maupun fitur berbasis label; validasi memakai embargo 28 hari yang sama.
* **Fitur riwayat berjendela tetap**, bukan akumulasi sejak awal log (akumulasi menjadi proxy waktu).
* **Keputusan:** `tandai = 1` jika `k x prob x nominal > 25.000`, dengan `prob` terkalibrasi (Platt dengan
  jangkar prevalensi) dan `k = 1` kecuali tuning pada validasi menghemat biaya paling sedikit 3%.

### Google Colab (opsional)

Notebook bisa **Run All** di runtime Colab, baik lewat browser maupun lewat ekstensi Colab di VS Code, tanpa
menyalin apa pun ke Drive. Kernel Colab berjalan di mesin Colab dan tidak melihat file lokal, jadi sel setup di bagian
atas notebook (aktif hanya di Colab) melakukan dua hal:
1. menulis `fraud_lib.py` dari salinan yang ditanam di notebook ke `/content/kode_klasifikasi/`;
2. mengunduh `klasifikasi_train.csv.gz` dan `klasifikasi_test.csv.gz` dari folder Google Drive kelompok
   (`DATA_GDRIVE_URL` di sel setup) ke `/content/data_uts_ml`, sekitar 87 MB.

Pilih kernel Colab lalu jalankan semua sel. Jangan menjalankan `pip install -r kode/requirements.txt`: Colab sudah
punya library yang dibutuhkan dengan versinya sendiri, sedangkan versi di `requirements.txt` dikunci untuk Python 3.14.
Hasil ditulis ke `/content/prediksi_klasifikasi.csv` dan `/content/kode_klasifikasi/laporan/figures/`; unduh bila perlu.
Waktu jalan sekitar 55 menit (diukur, Colab dengan Python 3.13, pandas 2.2.3, scikit-learn 1.6.1, LightGBM 4.6.0)
karena CPU Colab jauh lebih lambat. Angka utama (prob rata-rata 0,6826%, 1.431 transaksi ditandai) sama dengan run
lokal; hanya perbandingan XGBoost/blend di bagian model yang bergeser sedikit.

Salinan `fraud_lib.py` di notebook (sel tersembunyi di bagian atas) harus sama dengan `fraud_lib.py`: bila file itu
diubah, salin ulang isinya ke sel tersebut.

## Task 3 (clustering): segmentasi pelanggan

Kode ada di `kode/clustering/`, dengan penjelasan lengkap di [`kode/clustering/README.md`](clustering/README.md).
Semua angka, tabel, dan gambar Task 3 di laporan dibuat ulang dari data mentah oleh satu perintah:

```bash
python -m venv .venv-clustering
.venv-clustering/bin/python -m pip install -r kode/clustering/requirements.txt   # Python 3.11
export DATA_DIR=/path/ke/data_uts_ml          # folder berisi clustering.csv.gz (bawaan: data/raw)
.venv-clustering/bin/python kode/clustering/run_all.py          # semua tahap, sekitar 65 menit
.venv-clustering/bin/python kode/clustering/run_all.py --quick  # hanya cluster.csv, sekitar 3 menit
```

Keluaran:
* `cluster.csv` di root repositori (kolom `id_pelanggan, cluster`, 120.000 baris, −1 = anomali);
* tabel di `kode/outputs/clustering/tables/` dan gambar laporan di `kode/laporan/figures/clustering_*.png`.

Task 3 memakai lingkungan sendiri (Python 3.11.15, versi library di `kode/clustering/requirements.txt`) dan seed
42 (`kode/common/config.py`). Cara mereproduksi satu angka laporan dalam beberapa menit ada di README Task 3.

## Laporan

Sumber LaTeX ada di `kode/laporan/` (bagian Task 3: `kode/laporan/sections/clustering.tex` dan
`clustering_lampiran.tex`). Kompilasi dengan [Tectonic](https://tectonic-typesetting.github.io) 0.17.0:

```bash
cd kode/laporan && tectonic -X compile main.tex && cp main.pdf ../../laporan.pdf
```
