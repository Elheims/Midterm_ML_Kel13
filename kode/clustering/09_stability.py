"""Task 3, phase 4 (part e): stability of the final clustering (K-Means, K = 6, sqrt_B).

Question: if the data change a little, do the same segments come back?

Reference model: K-Means on all customers (n_init = 10, seed 42).
Resampling schemes, 50 replicates each:
  bootstrap   : n customers drawn WITH replacement (the standard scheme, Hennig 2007)
  subsample20 : 20% of the customers drawn WITHOUT replacement (harder: centroids move more on a small sample)
Each replicate refits K-Means with the same settings, then labels ALL customers with its own centroids.
K = 5 and K = 7 run on the same resamples as a comparison for the chosen K = 6.

Measures:
  ARI vs reference : each replicate against the reference model, on all customers
  ARI pairwise     : every pair of replicates, on a fixed 15,000-customer sample (no reference involved)
  Jaccard          : per reference cluster, overlap with its best-matching cluster in each replicate.
                     Rule fixed before seeing the results (Hennig 2007): mean >= 0.75 stable,
                     0.60-0.75 doubtful, < 0.60 not trustworthy. "dissolved" = share of replicates below 0.5.

Limit: preprocessing (scaling, weights) stays fixed from the full data; only the clustering step is resampled.

Outputs (kode/outputs/clustering/tables/): stability_global.csv, stability_jaccard.csv

Run:  .venv/Scripts/python.exe kode/clustering/09_stability.py   (a few minutes, 8 parallel jobs)
"""
import importlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
scan = importlib.import_module("06_k_scan")  # reuse paths, seed and group weights
SEED, TAB = scan.SEED, scan.TAB
pd.set_option("display.width", 200)

KS = [5, 6, 7]
B = 50
SUB_SHARE = 0.20
PAIR_N = 15_000
SCHEMES = {"bootstrap": 0, "subsample20": 1}


def resample(scheme, b, n):
    """Indices and K-Means seed of replicate b. The same resample is used for every K (paired comparison)."""
    s_sample, s_fit = np.random.SeedSequence([SEED, SCHEMES[scheme], b]).generate_state(2)
    rng = np.random.default_rng(s_sample)
    idx = rng.integers(0, n, n) if scheme == "bootstrap" else rng.choice(n, int(SUB_SHARE * n), replace=False)
    return idx, int(s_fit)


def replicate(X, K, scheme, b):
    idx, seed = resample(scheme, b, len(X))
    with threadpool_limits(2):
        model = KMeans(K, n_init=10, random_state=seed).fit(X[idx])
        return K, scheme, b, model.predict(X).astype(np.int8)


def best_jaccard(ref, lab, K):
    """For each reference cluster: the highest Jaccard overlap with any cluster of the replicate."""
    inter = np.bincount(ref.astype(int) * K + lab, minlength=K * K).reshape(K, K)
    union = inter.sum(axis=1, keepdims=True) + inter.sum(axis=0, keepdims=True) - inter
    return (inter / union).max(axis=1)


def main(ks=KS, n_rep=B, save=True):
    F = pd.read_parquet(scan.DATA_PROCESSED / "clustering_features_sqrt.parquet")
    X = F.to_numpy() * scan.weights[F.columns].to_numpy()
    pair_idx = np.random.default_rng(SEED).choice(len(X), PAIR_N, replace=False)
    ref = {K: KMeans(K, n_init=10, random_state=SEED).fit_predict(X).astype(np.int8) for K in ks}
    print("reference models done", flush=True)

    jobs = [(X, K, s, b) for K in ks for s in SCHEMES for b in range(n_rep)]
    res = Parallel(n_jobs=8)(delayed(replicate)(*j) for j in jobs)
    print(f"{len(res)} refits done", flush=True)

    glob, jac = [], []
    for K, s in itertools.product(ks, SCHEMES):
        labs = [r[3] for r in res if r[0] == K and r[1] == s]
        vs_ref = np.array([adjusted_rand_score(ref[K], l) for l in labs])
        pair = np.array([adjusted_rand_score(a[pair_idx], b[pair_idx]) for a, b in itertools.combinations(labs, 2)])
        J = np.array([best_jaccard(ref[K], l, K) for l in labs])
        glob.append({"K": K, "scheme": s, "replicates": len(labs),
                     "ARI_ref_mean": vs_ref.mean(), "ARI_ref_sd": vs_ref.std(ddof=1), "ARI_ref_min": vs_ref.min(),
                     "ARI_pair_mean": pair.mean(), "ARI_pair_sd": pair.std(ddof=1), "ARI_pair_min": pair.min(),
                     "Jaccard_worst_cluster": J.mean(axis=0).min()})
        share = np.bincount(ref[K], minlength=K) / len(X)
        for c in range(K):
            jac.append({"K": K, "scheme": s, "cluster": c, "share": share[c], "J_mean": J[:, c].mean(),
                        "J_sd": J[:, c].std(ddof=1), "J_min": J[:, c].min(),
                        "recovered": (J[:, c] >= 0.75).mean(), "dissolved": (J[:, c] < 0.5).mean()})
    glob, jac = pd.DataFrame(glob).round(3), pd.DataFrame(jac).round(3)

    print("\nGlobal stability (ARI)")
    print(glob.to_string(index=False))
    print("\nPer-cluster stability (Jaccard), chosen K = 6")
    print(jac[jac.K == 6].to_string(index=False))
    print("\nPer-cluster stability (Jaccard), comparison K")
    print(jac[jac.K != 6].to_string(index=False))
    if 6 in ks:
        print("\nReference clusters at K = 6 (mean of standardized features, top 3)")
        for c in range(6):
            m = F[ref[6] == c].mean()
            top = m.reindex(m.abs().sort_values(ascending=False).index)[:3]
            print(f"  {c}: " + ", ".join(f"{k} {v:+.2f}" for k, v in top.items()))
    if save:
        glob.to_csv(TAB / "stability_global.csv", index=False)
        jac.to_csv(TAB / "stability_jaccard.csv", index=False)


if __name__ == "__main__":
    main()
