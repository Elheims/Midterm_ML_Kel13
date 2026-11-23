"""Task 3, phase 1 (part a): preprocessing.

Decisions (see kode/docs/clustering_preprocessing_notes.md for the why):
  1. Set aside the bot-like customers (audit F10); they become cluster -1 later.
  2. Clip three small groups of invalid values (F5-F7). Leave recency/returns as they are (F4, F8).
  3. Keep the zero-order customers' zeros (they are real, see 02_check_zero_block.py).
     rata2_keranjang is undefined for them (0 / 0): fill it from the 10 most similar customers (KNN).
  4. log1p for skewed counts / money / durations; sqrt for rasio_konversi (a 0-1 ratio).
  5. Compositions (16 category shares, 4 time-of-day shares): two versions, compared later.
       clr : replace zeros (multiplicative replacement), then centered log-ratio
       sqrt: square root of each share (needs no zero handling)
  6. perangkat one-hot; kota_tier kept as 1/2/3 (ordered).
  7. Winsorize every column at its 0.5th / 99.5th percentile, then standardize (mean 0, sd 1).
Feature selection (dropping n*, redundancy, weights) is phase 2, so all columns are kept here.

Outputs (data/processed/, not committed):
  clustering_prep_clr.parquet, clustering_prep_sqrt.parquet  standardized features, index id_pelanggan
  clustering_bots.csv                                        ids set aside as anomalies
Tables (kode/outputs/clustering/tables/): prep_rules.csv, prep_skew.csv

Run:  .venv/Scripts/python.exe kode/clustering/03_preprocess.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import DATA_PROCESSED, DATA_RAW, OUTPUTS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coda import DELTA, clr, multiplicative_replacement  # noqa: E402

TAB = OUTPUTS / "clustering" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(DATA_RAW / "clustering.csv.gz").set_index("id_pelanggan")
df = raw.copy()
rules = []  # (step, rule, rows affected)

PORSI_KAT = [c for c in df if c.startswith("porsi_") and not c.startswith("porsi_jam_")]
PORSI_JAM = [c for c in df if c.startswith("porsi_jam_")]
PERSEN = ["persen_voucher", "persen_flash_sale", "persen_paylater", "persen_cod"]
ANON = [f"n{i:02d}" for i in range(1, 16)]
LOG_COLS = ["recency_hari", "frekuensi_90h", "belanja_90h", "rata2_keranjang", "item_per_pesanan",
            "retur_90h", "ulasan_90h", "sesi_per_minggu", "durasi_sesi_menit", "lama_member_bulan",
            "jumlah_alamat", "wishlist", "klik_iklan_30h", "belanja_30h", "frekuensi_30h"]

# ---------------------------------------------------------------- 1. bots
def robust_z(s):
    med = s.median()
    return (s - med).abs() / ((s - med).abs().median() * 1.4826)

bots = ((robust_z(df.sesi_per_minggu) > 10) & (robust_z(df.wishlist) > 10)
        & (robust_z(df.klik_iklan_30h) > 10))
pd.Series(bots[bots].index, name="id_pelanggan").to_csv(DATA_PROCESSED / "clustering_bots.csv", index=False)
rules.append(("1 bots", "robust z > 10 on sessions, wishlist and ad clicks: set aside as -1", int(bots.sum())))
df = df[~bots].copy()

# ---------------------------------------------------------------- 2. clip invalid values
m = df.rasio_konversi > 1
rules.append(("2 clip", "rasio_konversi > 1 -> 1", int(m.sum())))
df.loc[m, "rasio_konversi"] = 1.0

m = df.belanja_30h > df.belanja_90h
rules.append(("2 clip", "belanja_30h > belanja_90h -> belanja_90h", int(m.sum())))
df.loc[m, "belanja_30h"] = df.loc[m, "belanja_90h"]

m = df.ulasan_90h > df.frekuensi_90h
rules.append(("2 clip", "ulasan_90h > frekuensi_90h -> frekuensi_90h", int(m.sum())))
df.loc[m, "ulasan_90h"] = df.loc[m, "frekuensi_90h"]

rules.append(("2 keep", "recency_hari > 90 with orders: kept (carries segment information)",
              int(((df.recency_hari > 90) & (df.frekuensi_90h > 0)).sum())))
rules.append(("2 keep", "retur_90h > frekuensi_90h: kept",
              int((df.retur_90h > df.frekuensi_90h).sum())))

# ---------------------------------------------------------------- 4. transforms (before KNN, so distances are sensible)
skew_before = df[LOG_COLS + ["rasio_konversi"]].skew()
for c in LOG_COLS:
    df[c] = np.log1p(df[c])
df["rasio_konversi"] = np.sqrt(df["rasio_konversi"])
rules.append(("4 transform", f"log1p on {len(LOG_COLS)} count/money/duration columns", len(df)))
rules.append(("4 transform", "sqrt on rasio_konversi", len(df)))

# ---------------------------------------------------------------- 3. fill rata2_keranjang for zero-order customers (KNN)
# Neighbours are found on behaviour columns that are not tied to purchases, standardized so each counts equally.
miss = df.rata2_keranjang.isna()
KNN_COLS = (["recency_hari", "sesi_per_minggu", "durasi_sesi_menit", "lama_member_bulan", "wishlist",
             "klik_iklan_30h", "retur_90h", "rating_beri_rata2", "item_per_pesanan", "umur", "kota_tier"]
            + PERSEN + PORSI_KAT + PORSI_JAM)
Z = StandardScaler().fit_transform(df[KNN_COLS])
nn = NearestNeighbors(n_neighbors=10).fit(Z[~miss.values])
_, idx = nn.kneighbors(Z[miss.values])
donor = df.loc[~miss, "rata2_keranjang"].to_numpy()
df.loc[miss, "rata2_keranjang"] = np.median(donor[idx], axis=1)  # median of 10 neighbours (log scale)
rules.append(("3 impute", "rata2_keranjang undefined (0 orders): median of 10 nearest customers", int(miss.sum())))
q = pd.DataFrame({"observed": np.expm1(df.loc[~miss, "rata2_keranjang"]).quantile([.1, .5, .9]),
                  "filled": np.expm1(df.loc[miss, "rata2_keranjang"]).quantile([.1, .5, .9])}).round(-2)
print("rata2_keranjang (rupiah), observed vs filled-in, p10/p50/p90:\n", q.to_string(), "\n")

# ---------------------------------------------------------------- 5. compositions
comp_clr, comp_sqrt = {}, {}
for name, cols in [("kat", PORSI_KAT), ("jam", PORSI_JAM)]:
    x = df[cols].to_numpy()
    n_zero_rows = int((x == 0).any(axis=1).sum())
    rules.append(("5 composition", f"{name}: rows with >= 1 zero share replaced (delta={DELTA:.1e})", n_zero_rows))
    comp_clr[name] = pd.DataFrame(clr(multiplicative_replacement(x, DELTA)), index=df.index,
                                  columns=[f"clr_{c}" for c in cols])
    comp_sqrt[name] = pd.DataFrame(np.sqrt(x / x.sum(axis=1, keepdims=True)), index=df.index,
                                   columns=[f"sqrt_{c}" for c in cols])

# ---------------------------------------------------------------- 6. categoricals
onehot = pd.get_dummies(df.perangkat, prefix="perangkat", dtype=float)
rules.append(("6 categorical", "perangkat -> 3 one-hot columns; kota_tier kept as 1/2/3", len(df)))

base = df.drop(columns=PORSI_KAT + PORSI_JAM + ["perangkat"])
versions = {
    "clr": pd.concat([base, comp_clr["kat"], comp_clr["jam"], onehot], axis=1),
    "sqrt": pd.concat([base, comp_sqrt["kat"], comp_sqrt["jam"], onehot], axis=1),
}

# ---------------------------------------------------------------- 7. winsorize + standardize
for name, X in versions.items():
    cont = [c for c in X if not c.startswith("perangkat_")]
    lo, hi = X[cont].quantile(0.005), X[cont].quantile(0.995)
    clipped = ((X[cont] < lo) | (X[cont] > hi)).sum().sum()
    X[cont] = X[cont].clip(lo, hi, axis=1)
    rules.append(("7 winsorize", f"{name}: values clipped to p0.5/p99.5 (cells)", int(clipped)))
    assert not X.isna().any().any(), f"{name}: missing values left"
    Xs = pd.DataFrame(StandardScaler().fit_transform(X), index=X.index, columns=X.columns)
    Xs.to_parquet(DATA_PROCESSED / f"clustering_prep_{name}.parquet")
    versions[name] = X  # keep unscaled (transformed + winsorized) for the skew table

rules_tab = pd.DataFrame(rules, columns=["step", "rule", "rows_affected"])
print(rules_tab.to_string(index=False))
rules_tab.to_csv(TAB / "prep_rules.csv", index=False)

skew_tab = pd.DataFrame({"skew_raw": skew_before,
                         "skew_after": versions["clr"][LOG_COLS + ["rasio_konversi"]].skew()}).round(2)
print("\nskew before (raw, bots removed) and after (transformed + winsorized):")
print(skew_tab.to_string())
skew_tab.to_csv(TAB / "prep_skew.csv")

clr_cols = [c for c in versions["clr"] if c.startswith("clr_")]
print("\nCLR columns, range after winsorizing (zero replacement makes long left tails):")
print(versions["clr"][clr_cols].describe().loc[["min", "50%", "max"]].T.round(2).to_string())

for name in versions:
    Xs = pd.read_parquet(DATA_PROCESSED / f"clustering_prep_{name}.parquet")
    print(f"\n{name}: {Xs.shape[0]:,} customers x {Xs.shape[1]} features, "
          f"NaN={int(Xs.isna().sum().sum())}, mean range [{Xs.mean().min():.2e}, {Xs.mean().max():.2e}], "
          f"sd range [{Xs.std().min():.3f}, {Xs.std().max():.3f}]")
