"""Task 3, step 1: data audit of clustering.csv.gz.

Read-only: checks structure, missing values, validity rules from kamus_data.md,
internal consistency, distributions/outliers, categoricals and redundancy.
Writes tables to kode/outputs/clustering/tables/ and prints a summary.

Run:  .venv/Scripts/python.exe kode/clustering/01_audit.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import DATA_RAW, OUTPUTS  # noqa: E402

TAB = OUTPUTS / "clustering" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 100)


def header(t):
    print(f"\n{'=' * 8} {t} {'=' * (60 - len(t))}")


df = pd.read_csv(DATA_RAW / "clustering.csv.gz")
ID = "id_pelanggan"

# Column groups from kamus_data.md
PORSI_KAT = [c for c in df.columns if c.startswith("porsi_") and not c.startswith("porsi_jam_")]
PORSI_JAM = [c for c in df.columns if c.startswith("porsi_jam_")]
PERSEN = ["persen_voucher", "persen_flash_sale", "persen_paylater", "persen_cod"]
ANON = [c for c in df.columns if c[0] == "n" and c[1:].isdigit()]
CAT = ["kota_tier", "perangkat"]
NUM = [c for c in df.columns if c not in [ID, "perangkat"]]

# ---------------------------------------------------------------- 1. structure
header("1. Structure")
print(f"rows={len(df):,}  cols={df.shape[1]}")
print(f"porsi kategori: {len(PORSI_KAT)} cols | porsi jam: {len(PORSI_JAM)} | anonymous n*: {len(ANON)}")
documented_anon = {f"n{i:02d}" for i in range(1, 11)}
undoc = sorted(set(ANON) - documented_anon)
print(f"columns not in kamus_data.md: {undoc}")
print(f"duplicate {ID}: {df[ID].duplicated().sum():,}")
print(f"fully duplicated rows (all cols): {df.duplicated().sum():,}")
print(f"duplicated rows ignoring {ID}: {df.drop(columns=ID).duplicated().sum():,}")

# ---------------------------------------------------------------- 2. missing
header("2. Missing values")
miss = df.isna().sum()
miss = miss[miss > 0].sort_values(ascending=False)
miss_tab = pd.DataFrame({"n_missing": miss, "pct": (miss / len(df) * 100).round(2)})
print(miss_tab if len(miss_tab) else "no missing values")
miss_tab.to_csv(TAB / "audit_missing.csv")
print(f"rows with any missing: {df.isna().any(axis=1).sum():,} ({df.isna().any(axis=1).mean():.1%})")

# ---------------------------------------------------------------- 3. validity rules
header("3. Validity rules (from kamus_data.md)")
rules = {
    "recency_hari < 0": df.recency_hari < 0,
    "recency_hari > 90": df.recency_hari > 90,
    "frekuensi_90h <= 0": df.frekuensi_90h <= 0,
    "belanja_90h <= 0": df.belanja_90h <= 0,
    "rata2_keranjang <= 0": df.rata2_keranjang <= 0,
    "item_per_pesanan <= 0": df.item_per_pesanan <= 0,
    "porsi_kategori outside [0,1]": ((df[PORSI_KAT] < 0) | (df[PORSI_KAT] > 1)).any(axis=1),
    "porsi_jam outside [0,1]": ((df[PORSI_JAM] < 0) | (df[PORSI_JAM] > 1)).any(axis=1),
    "persen_* outside [0,1]": ((df[PERSEN] < 0) | (df[PERSEN] > 1)).any(axis=1),
    "rating_beri_rata2 outside [1,5]": (df.rating_beri_rata2 < 1) | (df.rating_beri_rata2 > 5),
    "rasio_konversi outside [0,1]": (df.rasio_konversi < 0) | (df.rasio_konversi > 1),
    "umur < 15": df.umur < 15,
    "umur > 90": df.umur > 90,
    "lama_member_bulan < 0": df.lama_member_bulan < 0,
    "retur_90h > frekuensi_90h": df.retur_90h > df.frekuensi_90h,
    "ulasan_90h > frekuensi_90h": df.ulasan_90h > df.frekuensi_90h,
    "frekuensi_30h > frekuensi_90h": df.frekuensi_30h > df.frekuensi_90h,
    "belanja_30h > belanja_90h": df.belanja_30h > df.belanja_90h,
    "sesi_per_minggu < 0": df.sesi_per_minggu < 0,
    "durasi_sesi_menit < 0": df.durasi_sesi_menit < 0,
    "jumlah_alamat < 1": df.jumlah_alamat < 1,
    "wishlist < 0": df.wishlist < 0,
    "klik_iklan_30h < 0": df.klik_iklan_30h < 0,
}
viol = pd.DataFrame({"n_rows": {k: int(v.sum()) for k, v in rules.items()}})
viol["pct"] = (viol.n_rows / len(df) * 100).round(3)
print(viol)
viol.to_csv(TAB / "audit_validity.csv")

# ---------------------------------------------------------------- 4. compositional sums
header("4. Compositional sums (should be 1)")
comp = {}
for name, cols in [("porsi_kategori", PORSI_KAT), ("porsi_jam", PORSI_JAM)]:
    s = df[cols].sum(axis=1, min_count=len(cols))  # NaN if any part missing
    dev = (s - 1).abs()
    comp[name] = {
        "rows_with_missing_part": int(df[cols].isna().any(axis=1).sum()),
        "|sum-1| > 0.01": int((dev > 0.01).sum()),
        "|sum-1| > 0.05": int((dev > 0.05).sum()),
        "sum min": round(s.min(), 4),
        "sum max": round(s.max(), 4),
        "zeros per row (mean)": round((df[cols] == 0).sum(axis=1).mean(), 2),
        "rows with >=1 zero part": int((df[cols] == 0).any(axis=1).sum()),
    }
comp = pd.DataFrame(comp)
print(comp)
comp.to_csv(TAB / "audit_compositional.csv")
print("\nshare of exact zeros per category column:")
print((df[PORSI_KAT + PORSI_JAM] == 0).mean().round(3).sort_values(ascending=False).to_string())

# ---------------------------------------------------------------- 5. internal consistency
header("5. Internal consistency: belanja_90h vs frekuensi_90h x rata2_keranjang")
ratio = df.belanja_90h / (df.frekuensi_90h * df.rata2_keranjang)
print(ratio.describe(percentiles=[.001, .01, .05, .5, .95, .99, .999]).round(3))
for lo, hi in [(0.9, 1.1), (0.0009, 0.0011), (900, 1100)]:
    print(f"ratio in [{lo}, {hi}]: {((ratio >= lo) & (ratio <= hi)).sum():,}")
print("\nbelanja_30h / belanja_90h:")
print((df.belanja_30h / df.belanja_90h).describe().round(3))

# ---------------------------------------------------------------- 6. distributions / outliers
header("6. Distributions, skew, outliers")
num = df[NUM].select_dtypes("number")
q = num.quantile([0, .001, .01, .5, .99, .999, 1]).T
q.columns = ["min", "p0.1", "p1", "median", "p99", "p99.9", "max"]
q["skew"] = num.skew()
q["n_unique"] = num.nunique()
q["pct_zero"] = (num == 0).mean().mul(100).round(1)
# robust z: |x - median| / (1.4826 * MAD) > 10
med = num.median()
mad = (num - med).abs().median() * 1.4826
rz = (num - med).abs() / mad.replace(0, np.nan)
q["n_robust_z>10"] = (rz > 10).sum()
q = q.round(3)
print(q.to_string())
q.to_csv(TAB / "audit_distributions.csv")
print(f"\nrows with any robust z > 10 (any column): {(rz > 10).any(axis=1).sum():,}")

# heaped / sentinel values: a single value holding an unusually large share
header("6b. Possible sentinel or heaped values (one value >= 2% of a continuous column)")
for c in num.columns:
    if num[c].nunique() > 50:
        top = num[c].value_counts(normalize=True).head(1)
        if top.iloc[0] >= 0.02:
            print(f"{c:22s} value={top.index[0]!r:>12}  share={top.iloc[0]:.1%}")

# ---------------------------------------------------------------- 7. categoricals
header("7. Categorical columns")
for c in CAT:
    print(f"\n{c}:")
    print(df[c].value_counts(dropna=False).to_string())

# ---------------------------------------------------------------- 8. redundancy / anon columns
header("8. Redundancy: |Spearman| >= 0.8 between columns")
corr = num.corr(method="spearman")
pairs = (
    corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    .stack()
    .rename("rho")
    .reset_index()
)
pairs = pairs[pairs.rho.abs() >= 0.8].sort_values("rho", key=abs, ascending=False)
print(pairs.to_string(index=False) if len(pairs) else "none")
corr.round(3).to_csv(TAB / "audit_spearman.csv")

header("8b. Anonymous n* columns: strongest link to a documented column")
documented = [c for c in num.columns if c not in ANON]
rows = []
for a in ANON:
    s = corr.loc[a, documented].abs()
    s2 = corr.loc[a, [x for x in ANON if x != a]].abs()
    rows.append({
        "col": a, "documented": a in documented_anon,
        "best_documented": s.idxmax(), "rho": round(corr.loc[a, s.idxmax()], 3),
        "best_anon": s2.idxmax(), "rho_anon": round(corr.loc[a, s2.idxmax()], 3),
        "n_unique": df[a].nunique(), "skew": round(df[a].skew(), 2),
    })
anon_tab = pd.DataFrame(rows)
print(anon_tab.to_string(index=False))
anon_tab.to_csv(TAB / "audit_anon.csv", index=False)

anon_shape = pd.DataFrame({
    "mean": df[ANON].mean(), "sd": df[ANON].std(), "min": df[ANON].min(), "max": df[ANON].max(),
    "rows_at_min_or_max": [int(((df[a] == df[a].min()) | (df[a] == df[a].max())).sum()) for a in ANON],
}).round(3)
print("\nshape of n* columns (compare: U(0,100) sd=28.87, Beta(.5,.5) sd=0.354, N(0,1) sd=1):")
print(anon_shape.to_string())

# ---------------------------------------------------------------- 9. follow-ups
header("9a. Zero-order block (frekuensi_90h == 0)")
f0 = df.frekuensi_90h == 0
print(f"rows: {f0.sum():,}")
print(f"rata2_keranjang missing exactly on these rows: {(df.rata2_keranjang.isna() == f0).all()}")
print(f"belanja_90h == 0 on same rows: {((df.belanja_90h == 0) == f0).all()}  "
      f"belanja_30h == 0 on same rows: {((df.belanja_30h == 0) == f0).all()}")
print(f"rasio_konversi == 0: {(df.rasio_konversi[f0] == 0).sum():,} of these rows, "
      f"{((df.rasio_konversi == 0) & ~f0).sum()} elsewhere")
print("contradictions (a customer with no order in 90 days should have recency > 90, no returns):")
print(f"  recency_hari <= 90: {(df.recency_hari[f0] <= 90).sum():,} "
      f"(median {df.recency_hari[f0].median():.1f} days)")
print(f"  retur_90h > 0: {(df.retur_90h[f0] > 0).sum():,}")
print(f"  porsi_kategori still sums to 1: {np.allclose(df.loc[f0, PORSI_KAT].sum(axis=1), 1, atol=1e-3)}")

header("9b. Other contradictions")
fpos = ~f0
print(f"recency_hari > 90 although frekuensi_90h > 0: {((df.recency_hari > 90) & fpos).sum():,}")
print(f"retur_90h > frekuensi_90h with frekuensi_90h > 0: {((df.retur_90h > df.frekuensi_90h) & fpos).sum():,}")
print(f"membership years > umur - 17: {((df.lama_member_bulan / 12) > (df.umur - 17)).sum():,}; "
      f"lama_member_bulan > 120: {(df.lama_member_bulan > 120).sum():,}")
small = {
    "rasio_konversi > 1": df.rasio_konversi > 1,
    "belanja_30h > belanja_90h": df.belanja_30h > df.belanja_90h,
    "ulasan_90h > frekuensi_90h": (df.ulasan_90h > df.frekuensi_90h) & fpos,
}
for k, m in small.items():
    others = [o for o in small if o != k]
    print(f"{k:28s} n={m.sum():4d}  overlap with others: "
          + ", ".join(f"{(m & small[o]).sum()}" for o in others))

header("9c. Extreme-activity group (robust z > 10)")
hi = pd.DataFrame({c: rz[c] > 10 for c in ["sesi_per_minggu", "wishlist", "klik_iklan_30h"]})
grp = hi.all(axis=1)
print(f"per column: {hi.sum().to_dict()}  all three: {grp.sum():,}  any: {hi.any(axis=1).sum():,}")
print(df.loc[grp, ["sesi_per_minggu", "wishlist", "klik_iklan_30h", "durasi_sesi_menit",
                   "rasio_konversi", "frekuensi_90h"]].describe().loc[["min", "50%", "max"]].round(2))
print("rest of customers (median):",
      df.loc[~grp, ["sesi_per_minggu", "wishlist", "klik_iklan_30h", "durasi_sesi_menit",
                    "rasio_konversi"]].median().round(2).to_dict())

header("9d. Skew before/after log1p (customers with orders)")
sk = pd.DataFrame({c: [df.loc[fpos, c].skew(), np.log1p(df.loc[fpos, c]).skew()]
                   for c in ["recency_hari", "frekuensi_90h", "belanja_90h", "rata2_keranjang",
                             "item_per_pesanan", "sesi_per_minggu", "lama_member_bulan",
                             "wishlist", "klik_iklan_30h", "retur_90h", "ulasan_90h"]},
                  index=["skew_raw", "skew_log1p"]).T.round(2)
print(sk)
sk.to_csv(TAB / "audit_skew.csv")

print("\nAudit tables written to", TAB.relative_to(OUTPUTS.parents[1]).as_posix())  # relative: no local path in the log
