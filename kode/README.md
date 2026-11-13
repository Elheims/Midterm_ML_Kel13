# Kode UTS Machine Learning, Kelompok 13

README ini baru mencakup Task 2 (klasifikasi fraud). Bagian Task 1 (regresi) dan Task 3 (clustering)
perlu ditambahkan oleh anggota yang mengerjakannya, termasuk satu perintah gabungan untuk reproduksi
seluruh angka laporan.

## Isi folder (Task 2)

| File | Fungsi |
| --- | --- |
| `klasifikasi_fraud.ipynb` | Notebook utama: audit data, validasi, fitur, model, imbalance, pergeseran pola, kalibrasi, keputusan, prediksi final, analisis error. Menghasilkan `../prediksi_klasifikasi.csv` dan gambar di `figures/`. |
| `fraud_lib.py` | Fungsi pendukung: pemuatan data, fitur riwayat, fitur label dengan jeda, skema validasi, model, metrik. |
| `requirements.txt` | Versi library yang dipakai. |

## Menjalankan ulang (satu perintah)

Kebutuhan: Python 3.14 (diuji pada 3.14.7) dan data `data_uts_ml/` (tidak disimpan di repositori).

```bash
pip install -r kode/requirements.txt
# lokasi data: folder berisi klasifikasi_train.csv.gz dan klasifikasi_test.csv.gz
export DATA_DIR=/path/ke/data_uts_ml          # Windows PowerShell: $env:DATA_DIR = "C:\path\ke\data_uts_ml"
jupyter nbconvert --to notebook --execute --inplace kode/klasifikasi_fraud.ipynb
```

Jika `DATA_DIR` tidak diset, kode mencari `data/` atau `data_uts_ml/` di root repositori, lalu
`~/Downloads/data_uts_ml`. Semua angka pada bagian Task 2 di laporan dicetak oleh notebook ini.
Waktu eksekusi sekitar 20-25 menit pada CPU 12 inti, tanpa GPU.

Keluaran:
* `prediksi_klasifikasi.csv` di root repositori (kolom `id_transaksi, prob, tandai`, 106.674 baris);
* `kode/figures/*.png`, gambar yang dipakai di laporan.

Variabel lingkungan opsional: `OUT_DIR` (folder keluaran CSV, bawaan `..`).

## Reproduksibilitas

* Seed utama `42`; prediksi final dan OOF adalah rata-rata 3 seed (`42, 43, 44`).
* Versi library dicetak di sel pertama notebook dan dicatat di `requirements.txt`.
* Pembagian data bersifat deterministik (berbasis waktu); CV acak pada bagian 2 memakai `random_state=42`.
* Hasil bisa berbeda di digit terakhir bila jumlah thread LightGBM/XGBoost berbeda.

## Keputusan desain utama

* **Fitur dikeluarkan:** `flag_review_manual` (terbentuk setelah transaksi dan tidak informatif di data uji)
  dan `v15` (tren waktu). Bukti dan dampaknya ada di bagian 1 notebook.
* **Label belum matang:** 28 hari terakhir data latih (mulai 4 Agt 2025) tidak dipakai sebagai label latih
  maupun fitur berbasis label; validasi memakai embargo 28 hari yang sama.
* **Fitur riwayat berjendela tetap**, bukan akumulasi sejak awal log (akumulasi menjadi proxy waktu).
* **Keputusan:** `tandai = 1` jika `k x prob x nominal > 25.000`, dengan `prob` terkalibrasi (Platt dengan
  jangkar prevalensi) dan `k = 1` kecuali tuning pada validasi menghemat biaya paling sedikit 3%.
