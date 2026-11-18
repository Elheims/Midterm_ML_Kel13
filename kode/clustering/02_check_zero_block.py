"""Task 3, check for preprocessing decision 2: are the zero-order customers different?

Question: the 6,736 customers with frekuensi_90h == 0 (audit finding F3). Is their purchase data
lost (they otherwise look like everyone else) or are they a genuinely different group?

Two tests, on columns NOT mechanically tied to purchases:
  1. Standardized mean difference (SMD) per column: |SMD| < 0.1 = negligible, > 0.5 = large.
  2. "Can a model tell them apart?": a classifier predicts zero-order vs normal from these columns.
     ROC-AUC 0.5 = impossible to tell apart, 1.0 = perfectly separable.
The 1,800 bot-like customers (F10) are excluded from both groups.

Run:  .venv/Scripts/python.exe kode/clustering/02_check_zero_block.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import DATA_RAW, OUTPUTS, SEED  # noqa: E402

TAB = OUTPUTS / "clustering" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_RAW / "clustering.csv.gz")

# bot-like group, same rule as the audit (robust z > 10 on all three columns)
def robust_z(s):
    med = s.median()
    return (s - med).abs() / ((s - med).abs().median() * 1.4826)

bots = (robust_z(df.sesi_per_minggu) > 10) & (robust_z(df.wishlist) > 10) & (robust_z(df.klik_iklan_30h) > 10)
df = df[~bots].copy()
zero = (df.frekuensi_90h == 0).astype(int)
print(f"after removing {bots.sum():,} bots: {zero.sum():,} zero-order vs {(1 - zero).sum():,} normal")

# columns tied to purchases by definition: excluded from the comparison
TIED = ["frekuensi_90h", "belanja_90h", "rata2_keranjang", "belanja_30h", "frekuensi_30h", "rasio_konversi"]
ANON = [f"n{i:02d}" for i in range(1, 16)]
groups = {
    "category shares": [c for c in df if c.startswith("porsi_") and not c.startswith("porsi_jam_")],
    "time-of-day shares": [c for c in df if c.startswith("porsi_jam_")],
    "payment/promo": ["persen_voucher", "persen_flash_sale", "persen_paylater", "persen_cod"],
    "activity": ["recency_hari", "sesi_per_minggu", "durasi_sesi_menit", "wishlist", "klik_iklan_30h",
                 "retur_90h", "ulasan_90h", "rating_beri_rata2", "item_per_pesanan"],
    "profile": ["lama_member_bulan", "umur", "kota_tier", "jumlah_alamat"],
}
X = df[[c for cols in groups.values() for c in cols]].copy()
X["perangkat"] = df.perangkat.astype("category").cat.codes

# ---------------------------------------------------------------- test 1: SMD
num = X.drop(columns="perangkat")
logged = num.copy()
for c in ["recency_hari", "sesi_per_minggu", "wishlist", "klik_iklan_30h", "lama_member_bulan"]:
    logged[c] = np.log1p(logged[c])  # compare on log scale so a few extremes don't dominate
a, b = logged[zero == 1], logged[zero == 0]
smd = ((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)).rename("SMD")
group_of = {c: g for g, cols in groups.items() for c in cols}
smd_tab = pd.DataFrame({"group": smd.index.map(group_of), "SMD": smd.round(3),
                        "median_zero": a.median().round(3), "median_normal": b.median().round(3)})
smd_tab = smd_tab.reindex(smd.abs().sort_values(ascending=False).index)
print("\nTest 1: standardized mean difference, zero-order minus normal (log scale for activity counts)")
print(smd_tab.to_string())
print("\nlargest |SMD| per group:")
print(smd_tab.assign(abs=smd_tab.SMD.abs()).groupby("group")["abs"].max().round(3).to_string())
smd_tab.to_csv(TAB / "zero_block_smd.csv")

dev = pd.crosstab(df.perangkat, zero, normalize="columns").round(3)
dev.columns = ["normal", "zero-order"]
print("\nperangkat share:\n", dev.to_string())

# ---------------------------------------------------------------- test 2: classifier
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
clf = HistGradientBoostingClassifier(random_state=SEED)
rows = []
sets = dict(groups)
sets["all of the above"] = list(X.columns)
sets["noise check: n01-n15 only"] = ANON
for name, cols in sets.items():
    data = X[cols] if name != "noise check: n01-n15 only" else df[ANON]
    auc = cross_val_score(clf, data, zero, cv=cv, scoring="roc_auc")
    rows.append({"columns used": name, "n_cols": len(cols), "AUC_mean": auc.mean().round(3), "AUC_sd": auc.std().round(3)})
auc_tab = pd.DataFrame(rows)
print("\nTest 2: can a model tell zero-order customers apart? (5-fold ROC-AUC; 0.5 = no)")
print(auc_tab.to_string(index=False))
auc_tab.to_csv(TAB / "zero_block_auc.csv", index=False)

# ---------------------------------------------------------------- test 3: separate group or low tail?
# If zero-order customers are simply the quietest end of the low-frequency customers, then
# (a) the count of customers per frequency should fall smoothly from 1 to 0 orders, and
# (b) a model should barely tell them apart from customers with 1-2 orders.
print("\nTest 3a: customers per frekuensi_90h (bots excluded)")
print(df.frekuensi_90h.value_counts().sort_index().head(8).to_string())

low = df.frekuensi_90h.between(1, 2)
sub = zero.astype(bool) | low
print(f"\nTest 3b: zero-order ({zero.sum():,}) vs 1-2 orders ({low.sum():,}), activity + all non-purchase columns")
rows = []
for name in ["activity", "all of the above"]:
    auc = cross_val_score(clf, X.loc[sub, sets[name]], zero[sub], cv=cv, scoring="roc_auc")
    rows.append({"columns used": name, "AUC_mean": auc.mean().round(3), "AUC_sd": auc.std().round(3)})
print(pd.DataFrame(rows).to_string(index=False))
cmp = pd.DataFrame({
    "zero-order": df.loc[zero == 1, ["recency_hari", "sesi_per_minggu", "ulasan_90h", "persen_cod"]].median(),
    "1-2 orders": df.loc[low, ["recency_hari", "sesi_per_minggu", "ulasan_90h", "persen_cod"]].median(),
    "3+ orders": df.loc[df.frekuensi_90h >= 3, ["recency_hari", "sesi_per_minggu", "ulasan_90h", "persen_cod"]].median(),
}).round(2)
print("\nmedians:\n", cmp.to_string())
print(f"\nulasan_90h > 0 among zero-order: {(df.ulasan_90h[zero == 1] > 0).sum():,}; "
      f"retur_90h > 0 among zero-order: {(df.retur_90h[zero == 1] > 0).sum():,}")
