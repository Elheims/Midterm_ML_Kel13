"""Task 3, phase 6 (part f): segment names, profiles in original units, one marketing action per segment.

Model: the final K-Means (K = 6, sqrt_B, seed 42). The 1,800 bots are not part of any segment.

Names do not depend on the cluster number: each name is given by the segment's defining measure (NAME_RULES).

Statistics:
  median : skewed measures (recency, orders, basket, spending, sessions, membership, age, conversion)
  mean   : shares and small counts, where the median is often 0
  buyers : payment and category shares use customers with at least one order in 90 days only,
           because a customer without orders has no payment or category mix
  return rate = total returns / total orders of the segment

belanja_90h was left out of the clustering because it is redundant (orders x basket). Using it here is valid:
it describes the segments and did not shape them.

Action checks, rule fixed before seeing the results:
  higher    : segment value >= 1.10 x value of all customers
  lower     : segment value <= 0.90 x value of all customers
  not_lower : segment value >= 0.90 x value of all customers
  rho       : Spearman correlation inside the segment >= 0.10
A passed check means the data pattern fits the idea behind the action. It does not show that the action works;
that needs an experiment.

The first actions for Paylater Sering Retur and Pelanggan Dorman each failed one check and were replaced (decision of
member 1, 18 Nov). Their checks stay in profile_checks.csv with peran = "aksi awal (diganti)". The correlation behind
the new paylater action was examined after the first check failed, so it is marked exploratory.

Outputs (outputs/clustering/tables/):
  profile_segments.csv    : all measures per segment, with the value for all customers
  profile_categories.csv  : the three categories most over-represented in each segment
  profile_actions.csv     : segment name, marketing action, success measure
  profile_checks.csv      : the check of each idea behind the actions

Run:  .venv/Scripts/python.exe kode/clustering/11_profiles.py   (under a minute)
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
scan = importlib.import_module("06_k_scan")
SEED, TAB = scan.SEED, scan.TAB
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 70)

K = 6
MARGIN = 0.10
MIN_RHO = 0.10
ALL = "Semua pelanggan"

LOYAL, PROMO, DORMANT = "Loyal Aktif", "Pemburu Promo", "Pelanggan Dorman"
PREMIUM, PAYLATER, NEW = "Premium", "Paylater Sering Retur", "Pelanggan Baru Penjelajah"

# segment name: (measure, "max" or "min" over the six segments)
NAME_RULES = {PAYLATER: ("persen_paylater", "max"), PREMIUM: ("keranjang", "max"), DORMANT: ("recency", "max"),
              NEW: ("lama_member", "min"), PROMO: ("persen_voucher", "max"), LOYAL: ("frekuensi", "max")}

ACTIONS = {
    LOYAL: ("Paket langganan kebutuhan harian", "Jumlah order berulang per pelanggan"),
    PROMO: ("Flash sale malam dengan minimum belanja", "Nilai keranjang rata-rata"),
    DORMANT: ("Penawaran win-back terbatas waktu untuk order COD, tanpa syarat voucher", "Porsi pelanggan yang kembali order"),
    PREMIUM: ("Akses awal produk baru tanpa diskon", "Belanja per pelanggan"),
    PAYLATER: ("Konfirmasi pesanan dan info kebijakan retur saat checkout paylater", "Tingkat retur dan jumlah pesanan selesai"),
    NEW: ("Insentif untuk order pertama atau kedua", "Rasio konversi"),
}
REPLACED = {DORMANT: "Voucher win-back terbatas waktu yang bisa dipakai dengan COD",
            PAYLATER: "Panduan ukuran fashion sebelum checkout"}
FINAL, OLD = "aksi final", "aksi awal (diganti)"

LABEL = {
    "pelanggan": "Jumlah pelanggan", "porsi_pelanggan": "Porsi pelanggan", "porsi_pendapatan": "Porsi pendapatan 90 hari",
    "porsi_pendapatan_winsor": "Porsi pendapatan 90 hari (belanja dibatasi di p99,5)",
    "belanja": "Belanja 90 hari, median (Rp)", "belanja_rata2": "Belanja 90 hari, rata-rata (Rp)",
    "keranjang": "Nilai keranjang, median (Rp)", "frekuensi": "Order 90 hari, median",
    "recency": "Hari sejak order terakhir, median", "tanpa_order_30h": "Porsi tanpa order 30 hari terakhir",
    "tanpa_order_90h": "Porsi tanpa order 90 hari terakhir", "maks_2_order": "Porsi dengan paling banyak 2 order 90 hari",
    "item": "Barang per pesanan, rata-rata", "persen_voucher": "Pesanan dengan voucher, rata-rata",
    "persen_flash_sale": "Pesanan flash sale, rata-rata", "persen_paylater": "Pesanan paylater, rata-rata",
    "persen_cod": "Pesanan COD, rata-rata", "tingkat_retur": "Tingkat retur (retur / order)",
    "ada_retur": "Porsi dengan minimal 1 retur", "ulasan": "Ulasan 90 hari, rata-rata",
    "sesi": "Sesi per minggu, median", "konversi": "Rasio konversi, median",
    "jam_pagi": "Belanja pagi, rata-rata", "jam_siang": "Belanja siang, rata-rata", "jam_sore": "Belanja sore, rata-rata",
    "jam_malam": "Belanja malam, rata-rata", "fashion": "Porsi belanja fashion, rata-rata",
    "kebutuhan_harian": "Porsi makanan-minuman dan rumah tangga, rata-rata",
    "lama_member": "Lama menjadi member (bulan), median", "umur": "Umur (tahun), median", "ios": "Porsi pengguna iOS",
}

# segment, idea behind the action, measure, direction
CHECKS = [
    (LOYAL, "Sering order", "frekuensi", "higher"),
    (LOYAL, "Banyak membeli kebutuhan harian", "kebutuhan_harian", "higher"),
    (PROMO, "Responsif terhadap flash sale", "persen_flash_sale", "higher"),
    (PROMO, "Aktif belanja malam", "jam_malam", "higher"),
    (PROMO, "Nilai keranjang masih bisa dinaikkan", "keranjang", "lower"),
    (DORMANT, "Sudah lama tidak order", "tanpa_order_30h", "higher"),
    (DORMANT, "Sering memakai COD", "persen_cod", "higher"),
    (PREMIUM, "Nilai keranjang tinggi", "keranjang", "higher"),
    (PREMIUM, "Jarang memakai voucher", "persen_voucher", "lower"),
    (PREMIUM, "Jarang membeli saat flash sale", "persen_flash_sale", "lower"),
    (PAYLATER, "Tingkat retur tinggi", "tingkat_retur", "higher"),
    (PAYLATER, "Sering memakai paylater", "persen_paylater", "higher"),
    (NEW, "Baru menjadi member", "lama_member", "lower"),
    (NEW, "Sering membuka aplikasi", "sesi", "higher"),
    (NEW, "Konversi rendah", "konversi", "lower"),
    (NEW, "Order masih sedikit", "maks_2_order", "higher"),
]
# ideas behind the two first actions that were replaced
OLD_CHECKS = [
    (DORMANT, "Pemakaian voucher tidak rendah", "persen_voucher", "not_lower"),
    (PAYLATER, "Banyak membeli fashion", "fashion", "higher"),
]


def measures(d):
    """All profile measures of one group of customers."""
    b = d[d.frekuensi_90h > 0]
    return {
        "belanja": d.belanja_90h.median(), "belanja_rata2": d.belanja_90h.mean(), "keranjang": b.rata2_keranjang.median(),
        "frekuensi": d.frekuensi_90h.median(), "recency": d.recency_hari.median(),
        "tanpa_order_30h": (d.frekuensi_30h == 0).mean(), "tanpa_order_90h": (d.frekuensi_90h == 0).mean(),
        "maks_2_order": (d.frekuensi_90h <= 2).mean(), "item": b.item_per_pesanan.mean(),
        "persen_voucher": b.persen_voucher.mean(), "persen_flash_sale": b.persen_flash_sale.mean(),
        "persen_paylater": b.persen_paylater.mean(), "persen_cod": b.persen_cod.mean(),
        "tingkat_retur": d.retur_90h.sum() / d.frekuensi_90h.sum(), "ada_retur": (d.retur_90h > 0).mean(),
        "ulasan": d.ulasan_90h.mean(), "sesi": d.sesi_per_minggu.median(), "konversi": d.rasio_konversi.median(),
        "jam_pagi": b.porsi_jam_pagi.mean(), "jam_siang": b.porsi_jam_siang.mean(), "jam_sore": b.porsi_jam_sore.mean(),
        "jam_malam": b.porsi_jam_malam.mean(), "fashion": b.porsi_fashion.mean(),
        "kebutuhan_harian": (b.porsi_makanan_minuman + b.porsi_rumah_tangga).mean(),
        "lama_member": d.lama_member_bulan.median(), "umur": d.umur.median(), "ios": (d.perangkat.str.lower() == "ios").mean(),
    }


def passes(value, reference, direction):
    ratio = value / reference
    return {"higher": ratio >= 1 + MARGIN, "lower": ratio <= 1 - MARGIN, "not_lower": ratio >= 1 - MARGIN}[direction]


def main():
    # ------------------------------------------------------------ 1. final model
    F = pd.read_parquet(scan.DATA_PROCESSED / "clustering_features_sqrt.parquet")
    X = F.to_numpy() * scan.weights[F.columns].to_numpy()
    lab = KMeans(K, n_init=10, random_state=SEED).fit_predict(X)
    raw = pd.read_csv(scan.DATA_PROCESSED.parent / "raw" / "clustering.csv.gz", index_col="id_pelanggan").loc[F.index]
    bots = pd.read_csv(scan.DATA_PROCESSED / "clustering_anomalies.csv").id_pelanggan
    assert not raw.index.isin(bots).any(), "bots must not be part of the profiles"

    # ------------------------------------------------------------ 2. measures and names
    by_cluster = pd.DataFrame({c: measures(raw[lab == c]) for c in range(K)})
    names = {}
    for name, (measure, rule) in NAME_RULES.items():
        names[int(getattr(by_cluster.loc[measure], f"idxm{'ax' if rule == 'max' else 'in'}")())] = name
    assert len(names) == K, f"two segment names point to the same cluster: {names}"
    seg = pd.Series(lab, index=raw.index).map(names)

    # ------------------------------------------------------------ 3. size and revenue
    cap = raw.belanja_90h.quantile(0.995)
    size = pd.DataFrame({"pelanggan": seg.value_counts(), "porsi_pelanggan": seg.value_counts(normalize=True),
                         "porsi_pendapatan": raw.belanja_90h.groupby(seg).sum() / raw.belanja_90h.sum(),
                         "porsi_pendapatan_winsor": raw.belanja_90h.clip(upper=cap).groupby(seg).sum() / raw.belanja_90h.clip(upper=cap).sum()})
    order = size.sort_values("porsi_pendapatan", ascending=False).index.tolist()
    prof = pd.concat([size.T, pd.DataFrame({s: measures(raw[seg == s]) for s in order})])[order]
    prof[ALL] = pd.Series({"pelanggan": len(raw), "porsi_pelanggan": 1.0, "porsi_pendapatan": 1.0,
                           "porsi_pendapatan_winsor": 1.0, **measures(raw)})
    prof.insert(0, "ukuran", [LABEL[m] for m in prof.index])
    prof.to_csv(TAB / "profile_segments.csv", index_label="kode")

    # ------------------------------------------------------------ 4. categories over-represented in each segment
    cats = [c for c in raw if c.startswith("porsi_") and not c.startswith("porsi_jam_")]
    buyers = raw.frekuensi_90h > 0
    overall = raw.loc[buyers, cats].mean()
    rows = []
    for s in order:
        mean = raw.loc[buyers & (seg == s), cats].mean()
        lift = (mean / overall).sort_values(ascending=False)[:3]
        rows += [{"segmen": s, "kategori": c.removeprefix("porsi_"), "porsi_segmen": mean[c], "porsi_semua": overall[c],
                  "rasio": lift[c]} for c in lift.index]
    categories = pd.DataFrame(rows)
    categories.round(4).to_csv(TAB / "profile_categories.csv", index=False)

    # ------------------------------------------------------------ 5. do the data fit the idea behind each action?
    rows = [{"segmen": s, "peran": role, "eksploratif": False, "gagasan": idea, "ukuran": LABEL[m], "arah": d,
             "nilai_segmen": prof.loc[m, s], "nilai_semua": prof.loc[m, ALL], "rasio": prof.loc[m, s] / prof.loc[m, ALL],
             "didukung": passes(prof.loc[m, s], prof.loc[m, ALL], d)}
            for role, items in [(FINAL, CHECKS), (OLD, OLD_CHECKS)] for s, idea, m, d in items]
    d = raw[(seg == PAYLATER) & buyers]
    returns_all = raw.retur_90h[buyers] / raw.frekuensi_90h[buyers]
    for col, role, exploratory, idea, name in [
            ("porsi_fashion", OLD, False, "Makin banyak fashion, makin banyak retur", "porsi fashion"),
            ("persen_paylater", FINAL, True, "Makin sering paylater, makin banyak retur", "porsi paylater")]:
        rho = d[col].corr(d.retur_90h / d.frekuensi_90h, method="spearman")
        rows.append({"segmen": PAYLATER, "peran": role, "eksploratif": exploratory, "gagasan": idea,
                     "ukuran": f"Korelasi Spearman {name} dan retur per order", "arah": "rho", "nilai_segmen": rho,
                     "nilai_semua": raw.loc[buyers, col].corr(returns_all, method="spearman"), "rasio": np.nan,
                     "didukung": rho >= MIN_RHO})
    checks = pd.DataFrame(rows)
    checks.round(4).to_csv(TAB / "profile_checks.csv", index=False)

    final = checks[checks.peran == FINAL]
    actions = pd.DataFrame([{"segmen": s, "aksi": ACTIONS[s][0], "ukuran_keberhasilan": ACTIONS[s][1],
                             "gagasan_didukung": int(final[final.segmen == s].didukung.sum()),
                             "gagasan_diuji": int((final.segmen == s).sum()), "aksi_awal": REPLACED.get(s, "")}
                            for s in order])
    actions.to_csv(TAB / "profile_actions.csv", index=False)

    # ------------------------------------------------------------ 6. report
    print("cluster number -> segment:", dict(sorted(names.items())))
    print("\nProfiles"); print(prof.drop(columns="ukuran").round(3).to_string())
    print("\nCategories over-represented"); print(categories.round(3).to_string(index=False))
    print("\nChecks of the ideas behind the actions")
    print(checks.drop(columns="ukuran").round(3).to_string(index=False))
    print("\nActions"); print(actions.to_string(index=False))


if __name__ == "__main__":
    main()
