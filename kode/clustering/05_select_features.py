"""Task 3, phase 2 (part b): apply the feature selection and group weights.

Evidence for every decision: 04_feature_tests.py (fs_relevance.csv, fs_redundancy.csv) and
kode/docs/clustering_feature_selection_notes.md.

  - Drop noise: R2_outside < 0.02 and eta2_max < 0.01.
  - Device: keep perangkat_ios only (android ~ not-iOS; web is noise and made a fake cluster in 3b).
  - Drop redundant (derived) columns: belanja_90h, rasio_konversi, belanja_30h, frekuensi_30h.
  - Category shares: keep 9 informative parts; amalgamate (sum) the 7 noise parts into
    porsi_lain_gabungan so the composition still sums to 1. Then sqrt / CLR as in phase 1.
  - Group weights (option B): each column gets 1/sqrt(n columns in its group), so every group
    contributes the same total variance to the distance.

Outputs (data/processed/): clustering_features_clr.parquet, clustering_features_sqrt.parquet
  (standardized, NOT weighted; multiply by the weights to get option B)
Tables: kode/outputs/clustering/tables/fs_selection.csv (every column: decision, reason, group, weight)

Run:  .venv/Scripts/python.exe kode/clustering/05_select_features.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import DATA_PROCESSED, DATA_RAW, OUTPUTS  # noqa: E402
from coda import clr, close, multiplicative_replacement  # noqa: E402

TAB = OUTPUTS / "clustering" / "tables"
pd.set_option("display.width", 200)

rel = pd.read_csv(TAB / "fs_relevance.csv", index_col="column")
prep = pd.read_parquet(DATA_PROCESSED / "clustering_prep_sqrt.parquet")  # non-share columns are identical in both versions
bots = pd.read_csv(DATA_PROCESSED / "clustering_bots.csv").id_pelanggan
raw = pd.read_csv(DATA_RAW / "clustering.csv.gz", index_col="id_pelanggan").drop(index=bots).loc[prep.index]

# ---------------------------------------------------------------- decisions
noise = (rel.R2_outside < 0.02) & (rel.eta2_max < 0.01)
REDUNDANT = {
    "belanja_90h": "derived: frekuensi_90h x rata2_keranjang (R2_all 1.000)",
    "rasio_konversi": "derived: orders / sessions (R2_all 0.998)",
    "belanja_30h": "derived from 90-day columns (R2_all 1.000, rho 0.97 with belanja_90h)",
    "frekuensi_30h": "derived from 90-day columns (R2_all 1.000)",
}
GROUP = {
    "recency_hari": "nilai", "frekuensi_90h": "nilai", "rata2_keranjang": "nilai", "item_per_pesanan": "nilai",
    "persen_voucher": "bayar", "persen_flash_sale": "bayar", "persen_paylater": "bayar", "persen_cod": "bayar",
    "sesi_per_minggu": "keterlibatan", "ulasan_90h": "keterlibatan", "retur_90h": "keterlibatan",
    "umur": "profil", "lama_member_bulan": "profil", "perangkat_ios": "profil",
}
# Device: only the iOS contrast carries segment information. Revised 18 Nov after phase 3b: keeping
# the web column (noise) produced a fake "web users" cluster in K-Means and GMM.
DEVICE = {
    "perangkat_ios": ("keep", "iOS vs other is informative: R2_outside 0.123, eta2_max 0.125"),
    "perangkat_android": ("drop", "redundant: android is almost 'not iOS' (rho -0.81 with perangkat_ios)"),
    "perangkat_web": ("drop", "noise (R2_outside -0.003, eta2_max 0.004); created a fake cluster in phase 3b"),
}
rows = []
for c in rel.index:
    if c in REDUNDANT:
        rows.append((c, "drop", REDUNDANT[c]))
    elif c in DEVICE:
        rows.append((c, *DEVICE[c]))
    elif noise[c] and c.startswith("sqrt_porsi_") and not c.startswith("sqrt_porsi_jam_"):
        rows.append((c, "amalgamate", "noise share -> summed into porsi_lain_gabungan"))
    elif noise[c]:
        rows.append((c, "drop", f"noise: R2_outside {rel.R2_outside[c]:.3f}, eta2_max {rel.eta2_max[c]:.3f}"))
    else:
        rows.append((c, "keep", f"informative: R2_outside {rel.R2_outside[c]:.3f}, eta2_max {rel.eta2_max[c]:.3f}"))
sel = pd.DataFrame(rows, columns=["column", "decision", "reason"]).set_index("column")

KAT_ALL = [c.removeprefix("sqrt_") for c in rel.index if c.startswith("sqrt_porsi_") and "jam" not in c]
KAT_KEEP = [c.removeprefix("sqrt_") for c in sel.index[sel.decision.eq("keep")] if c.startswith("sqrt_porsi_") and "jam" not in c]
KAT_AMAL = [c.removeprefix("sqrt_") for c in sel.index[sel.decision.eq("amalgamate")]]
JAM = [c for c in raw if c.startswith("porsi_jam_")]
assert set(KAT_KEEP) | set(KAT_AMAL) == set(KAT_ALL)
for c in KAT_KEEP + ["porsi_lain_gabungan"]:
    GROUP[c] = "kategori"
for c in JAM:
    GROUP[c] = "waktu"

# ---------------------------------------------------------------- build share blocks from raw shares
kat = raw[KAT_KEEP].copy()
kat["porsi_lain_gabungan"] = raw[KAT_AMAL].sum(axis=1)
blocks = {"kategori": kat, "waktu": raw[JAM]}

def winsorize_standardize(frame):
    lo, hi = frame.quantile(0.005), frame.quantile(0.995)
    frame = frame.clip(lo, hi, axis=1)
    return (frame - frame.mean()) / frame.std(ddof=0)

shares = {"sqrt": [], "clr": []}
for name, b in blocks.items():
    x = b.to_numpy()
    shares["sqrt"].append(winsorize_standardize(pd.DataFrame(np.sqrt(close(x)), index=b.index, columns=b.columns)))
    shares["clr"].append(winsorize_standardize(pd.DataFrame(clr(multiplicative_replacement(x)), index=b.index, columns=b.columns)))
print(f"category shares: kept {len(KAT_KEEP)}, amalgamated {len(KAT_AMAL)} -> porsi_lain_gabungan "
      f"(median {kat.porsi_lain_gabungan.median():.3f}, zero in {(kat.porsi_lain_gabungan == 0).sum()} rows)")

# ---------------------------------------------------------------- assemble
OTHER = [c for c in GROUP if GROUP[c] not in ("kategori", "waktu")]
order = ["nilai", "kategori", "waktu", "bayar", "keterlibatan", "profil"]
n_group = pd.Series(GROUP).value_counts()
weights = pd.Series({c: 1 / np.sqrt(n_group[g]) for c, g in GROUP.items()}, name="weight")

for version in ["sqrt", "clr"]:
    F = pd.concat([prep[OTHER]] + shares[version], axis=1)
    F = F[[c for g in order for c in GROUP if GROUP[c] == g]]  # columns ordered by group
    assert not F.isna().any().any()
    F.to_parquet(DATA_PROCESSED / f"clustering_features_{version}.parquet")
    W = F * weights[F.columns]
    var_per_group = W.var(ddof=0).groupby(pd.Series(GROUP)).sum()
    print(f"\n{version}: {F.shape[0]:,} customers x {F.shape[1]} features; "
          f"weighted variance per group: {var_per_group.round(2).to_dict()}")

# ---------------------------------------------------------------- selection table
sel["group"] = [GROUP.get(c.removeprefix("sqrt_"), "") for c in sel.index]
sel["weight"] = [round(weights.get(c.removeprefix("sqrt_"), np.nan), 3) for c in sel.index]
extra = pd.DataFrame({"decision": "keep", "reason": "sum of the 7 amalgamated shares",
                      "group": "kategori", "weight": round(weights["porsi_lain_gabungan"], 3)},
                     index=pd.Index(["porsi_lain_gabungan"], name="column"))
sel = pd.concat([sel, extra])
sel.to_csv(TAB / "fs_selection.csv")
print("\ndecisions:", sel.decision.value_counts().to_dict())
print("\nfinal features per group (weight = 1/sqrt(n)):")
print(pd.DataFrame({"n": n_group, "weight": (1 / np.sqrt(n_group)).round(3)}).loc[order].to_string())
