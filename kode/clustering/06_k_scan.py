"""Task 3, phase 3a (parts c, d): choose the data representation and candidate K.

Representations: share version {sqrt, clr} x weights {A: none, B: 1/sqrt(n per group)} = 4.
Methods: K-Means and Gaussian Mixture (full covariance), K = 2..15, on a 30,000-customer pool.
Criteria per (representation, method, K):
  silhouette  : on 10,000 customers of the pool, labels from the fit on the whole pool (higher = better)
  BIC         : GMM only, fit on the whole pool (lower = better; look where it stops improving)
  stability   : 5 times: split the pool into two random halves, fit each half, label the WHOLE pool with
                both models, ARI between the two labelings (1 = identical; von Luxburg 2010)
Only stability is fair across representations (silhouette/BIC depend on the distance scale).

GMM reg_covar = 1e-3 (default 1e-6): one-hot device columns have zero variance inside a cluster,
which would otherwise let the likelihood blow up.

Run:  .venv/Scripts/python.exe kode/clustering/06_k_scan.py   (about 10-15 minutes, 8 parallel jobs)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import DATA_PROCESSED, DATA_RAW, OUTPUTS, SEED  # noqa: E402

TAB = OUTPUTS / "clustering" / "tables"
pd.set_option("display.width", 200)

KS = range(2, 16)
POOL, SIL_N, PAIRS = 30_000, 10_000, 5
SIL_MEMORY_MB = 128  # distance matrix in row blocks of this size: same silhouette, much less memory per job

sel = pd.read_csv(TAB / "fs_selection.csv", index_col="column")
weights = sel[sel.decision == "keep"].weight
weights.index = weights.index.str.removeprefix("sqrt_")


def representations():
    rng = np.random.default_rng(SEED)
    reps = {}
    for version in ["sqrt", "clr"]:
        F = pd.read_parquet(DATA_PROCESSED / f"clustering_features_{version}.parquet")
        idx = rng.choice(len(F), POOL, replace=False) if not reps else reps["idx"]
        reps["idx"] = idx
        X = F.to_numpy()[idx]
        w = weights[F.columns].to_numpy()
        reps[f"{version}_A"] = X
        reps[f"{version}_B"] = X * w
    del reps["idx"]
    return reps


def silhouette(X, labels):
    """silhouette_score with a memory cap (8 parallel jobs x a full 10,000 x 10,000 matrix can run out of RAM)."""
    with config_context(working_memory=SIL_MEMORY_MB):
        return silhouette_score(X, labels)


def fit(method, K, X, seed):
    if method == "kmeans":
        return KMeans(K, n_init=5, random_state=seed).fit(X)
    return GaussianMixture(K, covariance_type="full", reg_covar=1e-3, n_init=2, max_iter=300,
                           random_state=seed).fit(X)


def evaluate(rep_name, X, method, K):
    with threadpool_limits(2):
        main = fit(method, K, X, SEED)
        labels = main.predict(X)
        sil = silhouette(X[:SIL_N], labels[:SIL_N])
        bic = main.bic(X) if method == "gmm" else np.nan
        rng = np.random.default_rng(SEED + K)
        aris = []
        for p in range(PAIRS):
            perm = rng.permutation(len(X))
            a, b = perm[: len(X) // 2], perm[len(X) // 2:]
            la = fit(method, K, X[a], SEED + 100 + 2 * p).predict(X)
            lb = fit(method, K, X[b], SEED + 101 + 2 * p).predict(X)
            aris.append(adjusted_rand_score(la, lb))
        sizes = np.bincount(labels, minlength=K) / len(labels)
    return {"rep": rep_name, "method": method, "K": K, "silhouette": sil, "bic": bic,
            "stab_mean": np.mean(aris), "stab_sd": np.std(aris), "smallest_cluster": sizes.min()}


if __name__ == "__main__":
    reps = representations()
    jobs = [(r, X, m, K) for r, X in reps.items() for m in ["kmeans", "gmm"] for K in KS]
    print(f"{len(jobs)} jobs", flush=True)
    res = Parallel(n_jobs=8, verbose=5)(delayed(evaluate)(*j) for j in jobs)
    out = pd.DataFrame(res).round({"silhouette": 4, "bic": 0, "stab_mean": 3, "stab_sd": 3, "smallest_cluster": 3})
    out.to_csv(TAB / "k_scan.csv", index=False)

    for metric in ["stab_mean", "silhouette"]:
        print(f"\n{metric}: rows = K, columns = representation / method")
        print(out.pivot_table(index="K", columns=["rep", "method"], values=metric).to_string())
    print("\nBIC (GMM), in thousands")
    print((out[out.method == "gmm"].pivot_table(index="K", columns="rep", values="bic") / 1000).round(1).to_string())
    print("\nsmallest cluster share")
    print(out.pivot_table(index="K", columns=["rep", "method"], values="smallest_cluster").to_string())
