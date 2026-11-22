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
