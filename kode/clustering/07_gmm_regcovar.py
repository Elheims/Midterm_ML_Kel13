"""Task 3, phase 3a fix: GMM with a variance floor (reg_covar) against the "discrete trap".

Problem (06_k_scan.py): one-hot device columns have zero spread inside a cluster, so GMM's likelihood
rewards clusters built from device combinations -> tiny, unstable clusters and a BIC without a minimum.
Fix: reg_covar adds a floor to every variance in every cluster. Weighted column variances in the
sqrt_B representation are 0.10 (kategori) to 0.33 (keterlibatan), so we test floors from 1% to ~100%
of the smallest one and pick the smallest floor that removes the trap (sensitivity analysis).

Representation: sqrt_B (chosen in 3a). Same pool, criteria and stability procedure as 06_k_scan.py.

Run:  .venv/Scripts/python.exe kode/clustering/07_gmm_regcovar.py   (about 10 minutes)
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
scan = importlib.import_module("06_k_scan")  # reuse pool, weights and settings
SEED, TAB, KS, SIL_N, PAIRS = scan.SEED, scan.TAB, scan.KS, scan.SIL_N, scan.PAIRS
REGS = [1e-3, 1e-2, 3e-2, 1e-1]


def fit(K, X, seed, reg):
    return GaussianMixture(K, covariance_type="full", reg_covar=reg, n_init=2, max_iter=300,
                           random_state=seed).fit(X)


def evaluate(X, K, reg):
    with threadpool_limits(2):
        main = fit(K, X, SEED, reg)
        labels = main.predict(X)
        rng = np.random.default_rng(SEED + K)
        aris = []
        for p in range(PAIRS):
            perm = rng.permutation(len(X))
            a, b = perm[: len(X) // 2], perm[len(X) // 2:]
            la = fit(K, X[a], SEED + 100 + 2 * p, reg).predict(X)
            lb = fit(K, X[b], SEED + 101 + 2 * p, reg).predict(X)
            aris.append(adjusted_rand_score(la, lb))
    return {"reg_covar": reg, "K": K, "bic": main.bic(X), "silhouette": silhouette_score(X[:SIL_N], labels[:SIL_N]),
            "stab_mean": np.mean(aris), "stab_sd": np.std(aris),
            "smallest_cluster": (np.bincount(labels, minlength=K) / len(labels)).min()}


if __name__ == "__main__":
    X = scan.representations()["sqrt_B"]
    print("weighted column variances: min %.3f, max %.3f" % (X.var(axis=0).min(), X.var(axis=0).max()))
    res = Parallel(n_jobs=8, verbose=5)(delayed(evaluate)(X, K, r) for r in REGS for K in KS)
    out = pd.DataFrame(res).round({"bic": 0, "silhouette": 4, "stab_mean": 3, "stab_sd": 3, "smallest_cluster": 3})
    out.to_csv(TAB / "gmm_regcovar.csv", index=False)
    for metric in ["stab_mean", "smallest_cluster", "silhouette"]:
        print(f"\n{metric}: rows = K, columns = reg_covar")
        print(out.pivot_table(index="K", columns="reg_covar", values=metric).to_string())
    print("\nBIC in thousands")
    print((out.pivot_table(index="K", columns="reg_covar", values="bic") / 1000).round(1).to_string())
