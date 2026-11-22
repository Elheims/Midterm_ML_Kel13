"""Task 3, phase 5 (part g): anomalies, labelled -1 in cluster.csv.

Decision (approved by member 1, 18 Nov): -1 = the 1,800 bots only.
Bot rule: robust z > 10 on sessions per week, wishlist AND ad clicks at the same time.

This script checks the rule again on the raw data and saves the evidence that nobody else should get -1:
  anomaly_bot_rule.csv       : the gap between bots and all other customers on the three rule columns
  anomaly_behaviour.csv      : median behaviour of bots, customers extreme on one rule column, all others
  anomaly_distance.csv       : distance to the nearest segment centre of the final model (K-Means, K = 6)
  anomaly_detectors.csv      : overlap of the customers flagged by distance, Isolation Forest and LOF
  anomaly_checked_groups.csv : unusual-looking groups that were checked and kept in their segments
                               (incl. customers with more returns than orders, added 22 Nov)
  anomaly_ari_cost.csv       : simulated ARI lost if normal customers were labelled -1

The simulation treats the K-Means labels as the truth and counts -1 as one extra group; the real scoring is unknown.

Output: data/processed/clustering_anomalies.csv (id_pelanggan, reason)
Run:  .venv/Scripts/python.exe kode/clustering/10_anomalies.py   (about 2 minutes)
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import LocalOutlierFactor

sys.path.insert(0, str(Path(__file__).resolve().parent))
scan = importlib.import_module("06_k_scan")
SEED, TAB = scan.SEED, scan.TAB
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

RULE = ["sesi_per_minggu", "wishlist", "klik_iklan_30h"]
BEHAVIOUR = RULE + ["durasi_sesi_menit", "frekuensi_90h", "rata2_keranjang", "rasio_konversi", "recency_hari",
                    "lama_member_bulan", "umur"]
Z_LIMIT = 10
REASON = "bot: robust z > 10 on sessions per week, wishlist and ad clicks"


def robust_z(frame):
    med = frame.median()
    return (frame - med) / (1.4826 * (frame - med).abs().median())


def overlap(a, b, share):
    k = int(share * len(a))
    first, second = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(first & second) / len(first | second)


def modal_segment(labels):
    share = labels.value_counts(normalize=True)
    return int(share.index[0]), float(share.iloc[0])


def main():
    raw = pd.read_csv(scan.DATA_RAW / "clustering.csv.gz", index_col="id_pelanggan")
    saved = pd.Index(pd.read_csv(scan.DATA_PROCESSED / "clustering_bots.csv").id_pelanggan)

    # ------------------------------------------------------------ 1. the bot rule, checked again on raw data
    z = robust_z(raw[RULE])
    n_high = (z > Z_LIMIT).sum(axis=1)
    bots = n_high.index[n_high == len(RULE)]
    assert set(bots) == set(saved), "bot rule does not reproduce clustering_bots.csv"
    single = n_high.index[n_high == 1]
    others = raw.index.difference(bots)
    rule = pd.DataFrame({"limit_at_z10": raw[RULE].median() + Z_LIMIT * 1.4826 * (raw[RULE] - raw[RULE].median()).abs().median(),
                         "max_z_non_bots": z.loc[others].max(), "min_z_bots": z.loc[bots].min()})
    rule["gap"] = rule.min_z_bots - rule.max_z_non_bots
    rule.round(2).to_csv(TAB / "anomaly_bot_rule.csv", index_label="column")
    print(f"bots: {len(bots):,} of {len(raw):,} customers ({len(bots) / len(raw):.2%}); same ids as clustering_bots.csv")
    print(f"customers above the limit on exactly 2 columns: {(n_high == 2).sum()}; on exactly 1 column: {len(single)}")
    print(rule.round(2).to_string())

    behaviour = pd.DataFrame({"other_customers": raw.loc[others.difference(single), BEHAVIOUR].median(),
                              "one_rule_column": raw.loc[single, BEHAVIOUR].median(),
                              "bots": raw.loc[bots, BEHAVIOUR].median()})
    behaviour.round(2).to_csv(TAB / "anomaly_behaviour.csv", index_label="column")
    print("\nMedian behaviour"); print(behaviour.round(2).to_string())

    # ------------------------------------------------------------ 2. final model: is anyone else far away?
    F = pd.read_parquet(scan.DATA_PROCESSED / "clustering_features_sqrt.parquet")
    X = F.to_numpy() * scan.weights[F.columns].to_numpy()
    km = KMeans(6, n_init=10, random_state=SEED).fit(X)
    lab = km.labels_
    D = np.sort(km.transform(X), axis=1)
    d1, d2 = D[:, 0], D[:, 1]
    z_seg = np.zeros(len(d1))
    for c in range(6):
        m = lab == c
        z_seg[m] = robust_z(pd.Series(d1[m])).to_numpy()
    dist = {f"distance_q{q}": np.quantile(d1, q) for q in [0.5, 0.9, 0.99, 0.999, 1.0]}
    dist.update({f"customers_z_above_{t}": int((z_seg > t).sum()) for t in [3, 4, 5]})
    dist["boundary_customers_d1_d2_above_0.95"] = int((d1 / d2 > 0.95).sum())
    pd.Series(dist, name="value").round(3).to_csv(TAB / "anomaly_distance.csv", index_label="metric")
    print("\nDistance to the nearest segment centre"); print(pd.Series(dist).round(3).to_string())

    # ------------------------------------------------------------ 3. do three detectors agree?
    iso = -IsolationForest(n_estimators=300, random_state=SEED, n_jobs=8).fit(X).score_samples(X)
    idx = np.random.default_rng(SEED).choice(len(X), 30_000, replace=False)
    lof = -LocalOutlierFactor(n_neighbors=30, n_jobs=8).fit(X[idx]).negative_outlier_factor_
    det = pd.DataFrame([{"top_share": s, "distance_vs_isolation_forest": overlap(d1, iso, s),
                         "distance_vs_lof_30k": overlap(d1[idx], lof, s)} for s in [0.001, 0.005, 0.01]])
    det.round(3).to_csv(TAB / "anomaly_detectors.csv", index=False)
    print("\nOverlap of flagged customers (Jaccard)"); print(det.round(3).to_string(index=False))

    # ------------------------------------------------------------ 4. unusual groups that stay in their segments
    seg = pd.Series(lab, index=F.index)
    clean = raw.loc[others]
    conv = robust_z(np.log1p(clean.rasio_konversi.clip(lower=0)))
    # added 22 Nov (member 1 asked whether customers with more returns than orders could be scammers)
    groups = {"extreme on one rule column": single, "very high conversion (robust z > 6, log scale)": conv.index[conv > 6],
              "no order in 90 days": clean.index[clean.frekuensi_90h == 0],
              "more returns than orders": clean.index[clean.retur_90h > clean.frekuensi_90h]}
    excess = clean.retur_90h - clean.frekuensi_90h
    farthest_1pct = pd.Series(d1 > np.quantile(d1, 0.99), index=F.index)  # 0.01 if a group sat there by chance
    rows = []
    for name, ids in groups.items():
        top, share = modal_segment(seg.loc[ids])
        rows.append({"group": name, "customers": len(ids), "median_sessions_week": clean.loc[ids, "sesi_per_minggu"].median(),
                     "median_session_minutes": clean.loc[ids, "durasi_sesi_menit"].median(),
                     "median_orders_90d": clean.loc[ids, "frekuensi_90h"].median(),
                     "median_returns_minus_orders": excess.loc[ids].median(),
                     "share_in_farthest_1pct": farthest_1pct.loc[ids].mean(),
                     "most_common_segment": top, "share_in_that_segment": share})
    checked = pd.DataFrame(rows).round(3)
    checked.to_csv(TAB / "anomaly_checked_groups.csv", index=False)
    print("\nGroups checked and kept"); print(checked.to_string(index=False))

    # ------------------------------------------------------------ 5. simulated cost of extra -1 labels
    order = np.argsort(-d1)
    far = np.where(z_seg > 3)[0]
    boundary = np.where(d1 / d2 > 0.95)[0]
    options = [("A. Bots only", np.array([], dtype=int), True), ("Bots + 118 farthest (0.1%)", order[:118], False),
               (f"B. Bots + {len(far)} farthest in segment (z > 3)", far, True),
               ("Bots + 591 farthest (0.5%)", order[:591], False), ("Bots + 1,182 farthest (1%)", order[:1182], False),
               ("Bots + 2,364 farthest (2%)", order[:2364], False),
               (f"C. Bots + {len(boundary):,} boundary customers", boundary, True)]
    cost = []
    for name, ids, main_option in options:
        l = lab.copy()
        l[ids] = -1
        cost.append({"option": name, "extra_customers": len(ids), "ari_lost": 1 - adjusted_rand_score(lab, l), "main": main_option})
    cost = pd.DataFrame(cost).round(4)
    cost.to_csv(TAB / "anomaly_ari_cost.csv", index=False)
    print("\nSimulated ARI lost"); print(cost.to_string(index=False))

    # ------------------------------------------------------------ 6. the final list
    pd.DataFrame({"id_pelanggan": bots, "reason": REASON}).to_csv(scan.DATA_PROCESSED / "clustering_anomalies.csv", index=False)
    print(f"\nsaved {len(bots):,} anomalies to data/processed/clustering_anomalies.csv")


if __name__ == "__main__":
    main()
