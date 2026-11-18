"""Shared paths and seeds for every task. Import this instead of hard-coding paths."""
from pathlib import Path

SEED = 42  # global seed; report it in laporan

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
LAPORAN_FIG = ROOT / "laporan" / "figures"

# Final submission files live at the repo root (names are graded automatically)
PRED_REGRESI = ROOT / "prediksi_regresi.csv"
PRED_KLASIFIKASI = ROOT / "prediksi_klasifikasi.csv"
CLUSTER_CSV = ROOT / "cluster.csv"
