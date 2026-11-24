# Kontribusi Kelompok 13

Dokumen ini berisi peran tiap anggota (dengan tautan pull request) dan penggunaan alat AI oleh kelompok.
Bagian bertanda **[ISI]** harus dilengkapi anggota yang bersangkutan sebelum deadline.

## 1. Peran anggota

| Anggota | Peran / bagian yang dikerjakan | Pull request |
| --- | --- | --- |
| Sandy | Task 2 (klasifikasi fraud detection): kode, notebook, `prediksi_klasifikasi.csv`, gambar Task 2 di `kode/laporan/figures/`, bagian Task 2 di `kode/README.md` | [#1](https://github.com/sandyxd18/Midterm_ML_Kel13/pull/1) |
| Alifia | Task 1 (regresi estimasi waktu pengiriman): kode `kode/regresi/` (audit data, validasi berbasis waktu vs random CV, baseline, Ridge dan LightGBM quantile, tuning, target encoding `kota_tujuan`, kalibrasi conformal, analisis error, SHAP dan PDP), `prediksi_regresi.csv`, gambar Task 1 di `kode/laporan/figures/`, bagian Task 1 di `kode/README.md` dan di `kode/laporan/` (`sections/regresi.tex`, `sections/regresi_lampiran.tex`) | [#4]( |
| Abdu | Task 3 (clustering): kode `kode/clustering/` (audit, pra-pemrosesan, seleksi fitur, perbandingan metode dan pemilihan K, stabilitas, anomali, profil dan aksi, `run_all.py`), `cluster.csv`, tabel dan gambar Task 3, bagian Task 3 di `kode/laporan/` (`sections/clustering.tex`, `sections/clustering_lampiran.tex`) dan di `kode/README.md` | [#2](https://github.com/sandyxd18/Midterm_ML_Kel13/pull/2), [#3](https://github.com/sandyxd18/Midterm_ML_Kel13/pull/3) |

Peran Alifia baru berisi nama task dari informasi Sandy; rincian file yang dikerjakan dan pembagian penulisan
`laporan.pdf` perlu ditambahkan oleh yang bersangkutan.

## 2. Penggunaan alat AI

### Task 2 (Sandy)

#### Alat
Claude Code (CLI dari Anthropic), model Claude Sonnet 5.5, dijalankan di komputer Sandy.

#### Bagian yang dibantu
Bantuan AI untuk **Task 2 (klasifikasi fraud detection)** mencakup:

* eksplorasi dan audit data latih/uji (kebocoran label, kematangan label, pergeseran distribusi);
* penulisan kode di satu notebook, `kode/klasifikasi_fraud.ipynb` (fungsi pendukung di bagian 0; fitur riwayat, skema validasi
  berbasis waktu, model LightGBM/XGBoost/regresi logistik, penanganan imbalance, kalibrasi, keputusan berbasis
  biaya, analisis error);
* sel setup Google Colab di notebook (unduh data otomatis) agar notebook bisa Run All di Colab;
* penyusunan `kode/README.md` dan `kode/requirements.txt`;
* penulisan dokumen ini (kerangka dan bagian alat AI).

Tidak ada data eksternal yang dipakai. Model yang dipakai hanya ML klasik (LightGBM dengan seed tetap,
ensemble tiga seed), sesuai ketentuan soal.

#### Cara kelompok memverifikasi keluaran AI
Pemeriksaan yang sudah dilakukan terhadap pekerjaan Task 2:

1. **Notebook dijalankan penuh dari awal sampai akhir** tanpa error (±24 menit), dan semua angka di
   README/laporan dicetak oleh notebook tersebut, bukan diketik manual.
2. **Format `prediksi_klasifikasi.csv` dicek**: kolom `id_transaksi, prob, tandai` persis sesuai soal,
   106.674 baris, urutan ID sama dengan `klasifikasi_test.csv.gz`, `prob` di rentang 0-1, `tandai` hanya 0/1,
   tanpa nilai kosong.
3. **Fitur riwayat bawaan dihitung ulang dari log transaksi** dan cocok 100%, sehingga tidak ada kebocoran
   dari fitur tersebut.
4. **Klaim kebocoran diuji dengan eksperimen**: `flag_review_manual` diacak seperti pola di data uji
   (PR-AUC fold F2 turun dari 0,897 ke 0,669), dan `v15` dibuktikan sebagai tren waktu.
5. **Validasi berbasis waktu dengan embargo 28 hari** dibandingkan dengan CV acak; selisih optimisme
   (+0,021 PR-AUC) dilaporkan, bukan disembunyikan.
6. **Keputusan memilih parameter dibuat dengan aturan yang ditulis lebih dulu** (mis. nilai `k` hasil tuning
   dipakai hanya jika menghemat minimal 3% biaya; hasilnya 1,0%, sehingga `k = 1`).
7. **Keterbatasan dicatat apa adanya**: efek fitur label-lag kecil (+0,003 PR-AUC), selisih pemilihan
   `class_weight` berada di level noise, kalibrasi bergantung pada asumsi prevalensi stabil, dan skor hidden
   test tidak bisa dipastikan dari validasi.
8. **Notebook dijalankan ulang di lingkungan lain**: di Python 3.12 dengan library lebih lama (pandas 2.2.2,
   scikit-learn 1.6.1) `prediksi_klasifikasi.csv` identik dengan yang ada di repositori, dan di runtime Colab
   (Python 3.13, pandas 2.2.3) angka utama sama (rata-rata `prob` 0,6826%, 1.431 transaksi ditandai).

### Task 3 (Abdu)

#### Alat
Claude Code (CLI dari Anthropic), model Claude Opus 5.5, dijalankan di komputer Abdu. Catatan rinci per
langkah (tanggal, apa yang dikerjakan AI, cara verifikasi) ada di `kode/docs/ai_usage_log.md`.

#### Bagian yang dibantu
* penulisan kode Task 3 di `kode/clustering/` (audit, pra-pemrosesan, uji dan seleksi fitur, pemindaian K,
  perbandingan empat metode, uji stabilitas, deteksi anomali, profil segmen, `cluster.csv`, `run_all.py`,
  gambar laporan) beserta catatan di `kode/docs/`;
* usulan nama segmen dan aksi pemasaran;
* draf bagian Task 3 di `kode/laporan/`, yang kemudian disunting oleh Abdu.

Setiap pilihan metode diputuskan oleh Abdu setelah AI menjelaskan alasan dan alternatifnya, antara lain:
penanganan pelanggan tanpa order, fitur yang dibuang dan bobot kelompok, K-Means dengan K = 6, desain uji
stabilitas, label −1 hanya untuk bot, dan penggantian dua aksi yang gagal uji data.

#### Cara memverifikasi keluaran AI
1. **Seluruh pipeline dijalankan ulang dari data mentah** di clone bersih dengan lingkungan Python baru
   (`run_all.py`, 65 menit): 36 dari 36 file hasil (`cluster.csv`, 31 tabel, 4 gambar) identik byte demi byte
   dengan hasil yang dilaporkan.
2. **Aturan keputusan ditulis sebelum melihat hasil**, misalnya Jaccard minimal 0,75 untuk segmen yang stabil,
   dan batas 1,10 / 0,90 kali serta Spearman minimal 0,10 untuk menguji gagasan di balik aksi pemasaran.
3. **Angka penting dihitung ulang dengan skrip terpisah**: porsi pendapatan dan tingkat retur per segmen, urutan
   ID dan label bot di `cluster.csv`.
4. **Format `cluster.csv` dicek otomatis**: kolom `id_pelanggan, cluster`, 120.000 baris unik, bilangan bulat,
   tepat 1.800 label −1, ukuran segmen sama dengan tabel profil; dua run menghasilkan file identik.
5. **Setiap angka di laporan Task 3 dilacak ke tabel atau log yang dibuat kode.** Angka yang tidak dapat
   direproduksi dihapus, dan angka lama yang usang diganti hasil run terbaru.
6. **Kesalahan yang ditemukan dicatat dan diperbaiki**: kolom `perangkat_web` sempat membuat cluster palsu
   (dikoreksi dan semua tahap diulang), dua aksi pemasaran gagal uji data dan diganti, dan ringkasan yang
   menjumlahkan angka bulat diganti nilai tepat.

### Alat AI di bagian lain

Alat AI tidak dipakai untuk Task 1 **[ISI: Alifia mengonfirmasi atau mengoreksi; bila memakai alat AI,
tambahkan alat, bagian, dan cara verifikasinya di sini]**. Penggunaan alat AI untuk bagian `laporan.pdf` di luar
Task 3: **[ISI]**.

Pemeriksaan oleh anggota kelompok: **[ISI: siapa yang membaca ulang kode/notebook, apa yang dicek, dan
tanggalnya]**. Dokumen ini harus disetujui semua anggota sebelum deadline.
