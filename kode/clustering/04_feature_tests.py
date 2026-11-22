"""Task 3, phase 2 (part b): evidence for feature selection.

Test 1 (filter): can each column be predicted from the others? 3-fold CV R^2 with gradient boosting.
  R2_outside: predicted only from columns OUTSIDE its own group -> shares segment information (relevance).
              ~0 means unrelated to everything (noise).
  R2_all:     predicted from all other columns -> ~1 means derivable from them (redundant).
              Not reported for share columns: shares in a group sum to 1, so each is derivable by construction.
Test 2 (wrapper): does the column differ between clusters it did not help build?
  K-Means (K = 4, 6, 8, 10) on the real columns minus the column's own group ("leave group out");
  eta^2 = share of the column's variance explained by the cluster labels (0 = no difference).
  n01-n15 are never used for clustering, so for them this is a direct test.
Test 3 (redundancy): Spearman correlation |rho| >= 0.8 between non-anonymous columns.

New candidate columns: trend ratios frekuensi_30h / frekuensi_90h and belanja_30h / belanja_90h
(share of the 90-day activity that happened in the last 30 days). Undefined with 0 orders: filled with
the median and excluded from their own Test 1 rows.

Uses the sqrt version of the shares (no zero-replacement spikes); CLR vs sqrt is compared in phase 3.

Run:  .venv/Scripts/python.exe kode/clustering/04_feature_tests.py   (about 5-10 minutes)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import DATA_PROCESSED, DATA_RAW, OUTPUTS, SEED  # noqa: E402

TAB = OUTPUTS / "clustering" / "tables"
pd.set_option("display.width", 200)

X = pd.read_parquet(DATA_PROCESSED / "clustering_prep_sqrt.parquet")

# ---------------------------------------------------------------- trend ratios (from raw values)
raw = pd.read_csv(DATA_RAW / "clustering.csv.gz", index_col="id_pelanggan").loc[X.index]
has_orders = raw.frekuensi_90h > 0
for name, num, den in [("tren_frek", "frekuensi_30h", "frekuensi_90h"),
                       ("tren_belanja", "belanja_30h", "belanja_90h")]:
    r = (raw[num].clip(upper=raw[den]) / raw[den]).where(has_orders)  # clip: same rule as preprocessing
    r = r.fillna(r.median())
    X[name] = (r - r.mean()) / r.std()

GROUPS = {
    "nilai": ["recency_hari", "frekuensi_90h", "rata2_keranjang", "belanja_90h", "item_per_pesanan",
              "belanja_30h", "frekuensi_30h", "tren_frek", "tren_belanja"],
    "kategori": [c for c in X if c.startswith("sqrt_porsi_") and not c.startswith("sqrt_porsi_jam_")],
    "waktu": [c for c in X if c.startswith("sqrt_porsi_jam_")],
    "bayar": ["persen_voucher", "persen_flash_sale", "persen_paylater", "persen_cod"],
    "aktivitas": ["sesi_per_minggu", "durasi_sesi_menit", "rasio_konversi", "wishlist", "klik_iklan_30h"],
    "ulasan_retur": ["retur_90h", "ulasan_90h", "rating_beri_rata2"],
    "profil": ["umur", "kota_tier", "lama_member_bulan", "jumlah_alamat",
               "perangkat_android", "perangkat_ios", "perangkat_web"],
    "anon": [f"n{i:02d}" for i in range(1, 16)],
}
group_of = {c: g for g, cols in GROUPS.items() for c in cols}
missing = set(X.columns) - set(group_of)
assert not missing, f"columns without a group: {missing}"
SHARES = set(GROUPS["kategori"] + GROUPS["waktu"])
REAL = [c for c in X if group_of[c] != "anon"]

# ---------------------------------------------------------------- test 1
rng = np.random.default_rng(SEED)
sample = X.index[rng.choice(len(X), 30_000, replace=False)]
cv = KFold(3, shuffle=True, random_state=SEED)
model = HistGradientBoostingRegressor(random_state=SEED)

def cv_r2(target, predictors):
    rows = sample
    if target in ("tren_frek", "tren_belanja"):
        rows = sample[has_orders.loc[sample].to_numpy()]  # the ratio only exists with orders
    return cross_val_score(model, X.loc[rows, predictors], X.loc[rows, target], cv=cv, scoring="r2").mean()

rows = []
for i, c in enumerate(X.columns, 1):
    g = group_of[c]
    outside = [p for p in X if group_of[p] != g]
    r2_out = cv_r2(c, outside)
    r2_all = np.nan if c in SHARES else cv_r2(c, [p for p in X if p != c])
    rows.append({"column": c, "group": g, "R2_outside": round(r2_out, 3), "R2_all": round(r2_all, 3)})
    print(f"  test 1: {i}/{X.shape[1]} {c}", flush=True)
rel = pd.DataFrame(rows).set_index("column")

# ---------------------------------------------------------------- test 2
def eta2(values, labels):
    total = ((values - values.mean()) ** 2).sum()
    means = values.groupby(labels).transform("mean")
    return 1 - ((values - means) ** 2).sum() / total

eta = {c: [] for c in X}
for K in [4, 6, 8, 10]:
    lab_all = KMeans(K, n_init=3, random_state=SEED).fit_predict(X[REAL])
    for c in GROUPS["anon"]:
        eta[c].append(eta2(X[c], lab_all))
    for g, cols in GROUPS.items():
        if g == "anon":
            continue
        lab = KMeans(K, n_init=3, random_state=SEED).fit_predict(X[[c for c in REAL if group_of[c] != g]])
        for c in cols:
            eta[c].append(eta2(X[c], lab))
    print(f"  test 2: K={K} done", flush=True)
rel["eta2_mean"] = pd.Series({c: np.mean(v) for c, v in eta.items()}).round(3)
rel["eta2_max"] = pd.Series({c: np.max(v) for c, v in eta.items()}).round(3)

rel = rel.sort_values(["group", "R2_outside"], ascending=[True, False])
print("\nTest 1 + 2 per column")
print(rel.to_string())
rel.to_csv(TAB / "fs_relevance.csv")

print("\nper group (mean):")
print(rel.groupby("group")[["R2_outside", "eta2_mean"]].mean().round(3).sort_values("R2_outside").to_string())

# ---------------------------------------------------------------- test 3
corr = X[REAL].corr(method="spearman")
pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().rename("rho").reset_index())
pairs = pairs[pairs.rho.abs() >= 0.8].sort_values("rho", key=abs, ascending=False)
print("\nTest 3: |Spearman rho| >= 0.8")
print(pairs.to_string(index=False) if len(pairs) else "none")
pairs.to_csv(TAB / "fs_redundancy.csv", index=False)
