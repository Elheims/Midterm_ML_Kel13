"""Shared paths and seeds for every task. Import this instead of hard-coding paths."""
import os
from pathlib import Path

SEED = 42  # global seed; report it in laporan

ROOT = Path(__file__).resolve().parents[2]
# Lecturer's data folder (holds clustering.csv.gz etc.): env DATA_DIR if set (same variable as the
# classification code), else data/raw. Intermediate files always go to data/interim and data/processed.
DATA_RAW = Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR") else ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
# Everything except the six graded items lives under kode/, so the repo root holds only those items.
OUTPUTS = ROOT / "kode" / "outputs"
LAPORAN_FIG = ROOT / "kode" / "laporan" / "figures"

# Final submission files live at the repo root (names are graded automatically)
PRED_REGRESI = ROOT / "prediksi_regresi.csv"
PRED_KLASIFIKASI = ROOT / "prediksi_klasifikasi.csv"
CLUSTER_CSV = ROOT / "cluster.csv"
