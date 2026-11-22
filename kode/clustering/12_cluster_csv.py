"""Task 3, phase 7: write the graded file cluster.csv at the repo root.

Format required by the exam: columns id_pelanggan, cluster; one row per customer; integer labels; -1 = anomaly.

  segments 0..5 : final K-Means (K = 6, sqrt_B, seed 42) on the 118,200 customers that are not bots
  -1            : the 1,800 bots from data/processed/clustering_anomalies.csv (written by 10_anomalies.py)

Cluster numbers are arbitrary for the ARI score. At seed 42 they are:
  0 Pelanggan Dorman, 1 Loyal Aktif, 2 Premium, 3 Pelanggan Baru Penjelajah, 4 Paylater Sering Retur, 5 Pemburu Promo
(11_profiles.py names the segments by measure, so a different numbering would not change the names.)

Rows keep the order of the raw file. The script stops with an error if any format check fails, and checks
that the segment sizes match kode/outputs/clustering/tables/profile_segments.csv from phase 6.

Run:  .venv/Scripts/python.exe kode/clustering/12_cluster_csv.py   (under a minute)
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import CLUSTER_CSV, DATA_RAW  # noqa: E402

scan = importlib.import_module("06_k_scan")
SEED, TAB = scan.SEED, scan.TAB
K = 6


def main():
    ids = pd.read_csv(DATA_RAW / "clustering.csv.gz", usecols=["id_pelanggan"]).id_pelanggan
    F = pd.read_parquet(scan.DATA_PROCESSED / "clustering_features_sqrt.parquet")
    X = F.to_numpy() * scan.weights[F.columns].to_numpy()
    seg = pd.Series(KMeans(K, n_init=10, random_state=SEED).fit_predict(X), index=F.index)
    bots = pd.read_csv(scan.DATA_PROCESSED / "clustering_anomalies.csv").id_pelanggan

    # every customer is either clustered or a bot, never both
    assert not F.index.isin(bots).any(), "a bot is also in the clustered data"
    assert set(F.index) | set(bots) == set(ids), "clustered customers + bots do not cover the raw file"

    label = pd.concat([seg, pd.Series(-1, index=pd.Index(bots))])
    out = pd.DataFrame({"id_pelanggan": ids, "cluster": label.reindex(ids).to_numpy()})

    # format checks
    assert list(out.columns) == ["id_pelanggan", "cluster"]
    assert len(out) == 120_000 and out.id_pelanggan.is_unique
    assert out.cluster.notna().all()
    out["cluster"] = out.cluster.astype(np.int64)
    assert set(out.cluster) == {-1, *range(K)}
    assert (out.cluster == -1).sum() == len(bots) == 1_800

    # same segments as the profiles of phase 6
    prof = pd.read_csv(TAB / "profile_segments.csv", index_col="kode")
    sizes = prof.loc["pelanggan"].drop(["ukuran", "Semua pelanggan"]).astype(float).astype(int)
    assert sorted(sizes) == sorted(out.cluster[out.cluster >= 0].value_counts()), "sizes differ from profile_segments.csv"

    out.to_csv(CLUSTER_CSV, index=False, lineterminator="\n")  # same bytes on Windows and Linux

    back = pd.read_csv(CLUSTER_CSV)
    assert back.equals(out) and back.cluster.dtype.kind == "i", "file read back differs"
    counts = out.cluster.value_counts().sort_index()
    print(f"saved {CLUSTER_CSV.name}: {len(out):,} rows, columns {list(out.columns)}, dtype {back.cluster.dtype}")
    print("customers per cluster:", counts.to_dict())
    print("share per cluster:", (counts / len(out)).round(4).to_dict())


if __name__ == "__main__":
    main()
