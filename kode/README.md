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
Waktu eksekusi sekitar 9 menit (Linux) sampai 24 menit (Windows) pada CPU 12 inti, tanpa GPU.

Keluaran:
* `prediksi_klasifikasi.csv` di root repositori (kolom `id_transaksi, prob, tandai`, 106.674 baris);
* `kode/laporan/figures/klasifikasi_*.png`, gambar yang dipakai di laporan.

Variabel lingkungan opsional: `OUT_DIR` (folder keluaran CSV, bawaan `..`).

### Google Colab (opsional)

Notebook bisa **Run All** di runtime Colab, baik lewat browser maupun lewat ekstensi Colab di VS Code, tanpa
menyalin apa pun ke Drive. Kernel Colab berjalan di mesin Colab dan tidak melihat file lokal, jadi sel setup di bagian
atas notebook (aktif hanya di Colab) melakukan dua hal:
1. menulis `fraud_lib.py` dari salinan yang ditanam di notebook ke `/content/kode_klasifikasi/`;
2. mengunduh `klasifikasi_train.csv.gz` dan `klasifikasi_test.csv.gz` dari folder Google Drive kelompok
   (`DATA_GDRIVE_URL` di sel setup) ke `/content/data_uts_ml`, sekitar 87 MB.

Pilih kernel Colab lalu jalankan semua sel. Jangan menjalankan `pip install -r requirements.txt`: Colab sudah punya
library yang dibutuhkan dengan versinya sendiri, sedangkan versi di `requirements.txt` dikunci untuk Python 3.14.
Hasil ditulis ke `/content/prediksi_klasifikasi.csv` dan `/content/kode_klasifikasi/laporan/figures/`; unduh bila perlu.
Waktu jalan sekitar 55 menit (diukur, Colab dengan Python 3.13, pandas 2.2.3, scikit-learn 1.6.1, LightGBM 4.6.0)
karena CPU Colab jauh lebih lambat. Angka utama (prob rata-rata 0,6826%, 1.431 transaksi ditandai) sama dengan run
lokal; hanya perbandingan XGBoost/blend di bagian model yang bergeser sedikit.

Salinan `fraud_lib.py` di notebook (sel tersembunyi di bagian atas) harus sama dengan `fraud_lib.py`: bila file itu
diubah, salin ulang isinya ke sel tersebut.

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
