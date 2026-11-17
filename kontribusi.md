# Kontribusi Kelompok 13

Dokumen ini berisi peran tiap anggota (dengan tautan pull request) dan penggunaan alat AI oleh kelompok.
Bagian bertanda **[ISI]** harus dilengkapi anggota yang bersangkutan sebelum deadline.

## 1. Peran anggota

| Anggota | Peran / bagian yang dikerjakan | Pull request |
| --- | --- | --- |
| Sandy | Task 2 (klasifikasi fraud detection): kode, notebook, `prediksi_klasifikasi.csv`, bagian Task 2 di `kode/README.md` | [ISI: tautan PR] |
| Alifia | Task 1 (regresi) | [ISI: tautan PR] |
| Abdu | Task 3 (clustering) | [ISI: tautan PR] |

Peran Alifia dan Abdu baru berisi nama task dari informasi Sandy; rincian file yang mereka kerjakan dan
pembagian penulisan `laporan.pdf` perlu ditambahkan oleh masing-masing.

## 2. Penggunaan alat AI

### Alat
Claude Code (CLI dari Anthropic), model Claude Sonnet 5.5, dijalankan di komputer Sandy.

### Bagian yang dibantu
Hanya **Task 2 (klasifikasi fraud detection)**. Bantuan AI mencakup:

* eksplorasi dan audit data latih/uji (kebocoran label, kematangan label, pergeseran distribusi);
* penulisan kode: `kode/fraud_lib.py` dan `kode/klasifikasi_fraud.ipynb` (fitur riwayat, skema validasi
  berbasis waktu, model LightGBM/XGBoost/regresi logistik, penanganan imbalance, kalibrasi, keputusan berbasis
  biaya, analisis error);
* penyusunan `kode/README.md`, `kode/requirements.txt`, dan `.gitignore`;
* penulisan dokumen ini (kerangka dan bagian alat AI).

Alat AI tidak dipakai untuk Task 1, Task 3, maupun `laporan.pdf`. **[ISI: Alifia dan Abdu mengonfirmasi atau
mengoreksi; bila memakai alat AI, tambahkan alat, bagian, dan cara verifikasinya di sini.]**

Tidak ada data eksternal yang dipakai. Model yang dipakai hanya ML klasik (LightGBM dengan seed tetap,
ensemble tiga seed), sesuai ketentuan soal.

### Cara kelompok memverifikasi keluaran AI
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

Pemeriksaan oleh anggota kelompok: **[ISI: siapa yang membaca ulang kode/notebook, apa yang dicek, dan
tanggalnya]**.
