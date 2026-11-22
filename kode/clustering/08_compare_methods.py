"""Task 3, phase 3b (part c): compare four methods for K = 4..7 on sqrt_B.

  K-Means      : all 118,200 customers, n_init = 10
  GMM          : all customers, full covariance, reg_covar = 0.03 (07_gmm_regcovar.py), n_init = 3
  Ward         : hierarchical clustering on a 15,000-customer sample (needs n^2 memory); one tree, cut at K;
                 other customers go to the nearest cluster centre. Stability: 2 extra trees on other samples.
  HDBSCAN      : density-based, finds its own number of clusters and labels sparse points -1. Grid over
                 min_cluster_size / min_samples, on all features and on the first 10 principal components
                 (density estimates degrade in many dimensions, so reducing dimensions first is common).

Comparison on the same 15,000-customer evaluation sample:
  agreement  : ARI between methods at the same K (high = different methods find the same groups)
  diagnostic : methods_diagnostic.csv, where each K-Means K = 6 cluster goes at K = 4 and in GMM K = 6
  silhouette : on the evaluation sample
  sizes      : cluster shares on all customers (HDBSCAN: on its sample)

Run:  .venv/Scripts/python.exe kode/clustering/08_compare_methods.py   (about 10-20 minutes)
"""
import importlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
scan = importlib.import_module("06_k_scan")
SEED, TAB = scan.SEED, scan.TAB
pd.set_option("display.width", 200)
KS = [4, 5, 6, 7]
REG = 0.03
S_N = 15_000


def nearest_centre(X, centres):
    d = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def ward_labels(XS, Xeval, Ks):
    """One Ward tree on XS, cut at each K; return labels for Xeval via nearest centre."""
    Z = linkage(XS, method="ward")
    out = {}
    for K in Ks:
        lab = fcluster(Z, K, criterion="maxclust") - 1
        centres = np.vstack([XS[lab == k].mean(axis=0) for k in range(K)])
        out[K] = (lab, centres, np.concatenate([nearest_centre(c, centres) for c in np.array_split(Xeval, 20)]))
    return out


def run_hdbscan(XS, mcs, ms, space):
    with threadpool_limits(1):
        lab = HDBSCAN(min_cluster_size=mcs, min_samples=ms, copy=True).fit_predict(XS)
    return {"space": space, "min_cluster_size": mcs, "min_samples": ms, "labels": lab}


if __name__ == "__main__":
    F = pd.read_parquet(scan.DATA_PROCESSED / "clustering_features_sqrt.parquet")
    X = F.to_numpy() * scan.weights[F.columns].to_numpy()
    rng = np.random.default_rng(SEED)
    s_idx = rng.choice(len(X), S_N, replace=False)
    XS = X[s_idx]
    labels, sizes, rows, full_labels = {}, {}, [], {}

    # ------------------------------------------------------------ K-Means and GMM on all customers
    for K in KS:
        km = KMeans(K, n_init=10, random_state=SEED).fit(X)
        full = km.labels_
        labels[("kmeans", K)] = full[s_idx]
        full_labels[("kmeans", K)] = full
        sizes[("kmeans", K)] = np.bincount(full, minlength=K) / len(full)
        gm = GaussianMixture(K, covariance_type="full", reg_covar=REG, n_init=3, max_iter=300,
                             random_state=SEED).fit(X)
        full = gm.predict(X)
        labels[("gmm", K)] = full[s_idx]
        full_labels[("gmm", K)] = full
        sizes[("gmm", K)] = np.bincount(full, minlength=K) / len(full)
        print(f"K={K}: kmeans + gmm done", flush=True)

    # ------------------------------------------------------------ Ward on the sample (+ stability)
    ward_main = ward_labels(XS, X, KS)
    for K, (lab, centres, full) in ward_main.items():
        labels[("ward", K)] = lab
        sizes[("ward", K)] = np.bincount(full, minlength=K) / len(full)
    ward_stab = {K: [] for K in KS}
    others = [ward_labels(X[rng.choice(len(X), S_N, replace=False)], XS, KS) for _ in range(2)]
    for K in KS:
        ward_stab[K].append(adjusted_rand_score(others[0][K][2], others[1][K][2]))
        ward_stab[K].append(adjusted_rand_score(labels[("ward", K)], others[0][K][2]))
    print("ward done", flush=True)

    # ------------------------------------------------------------ summary per method and K
    k_scan = pd.read_csv(TAB / "k_scan.csv").query("rep == 'sqrt_B' and method == 'kmeans'").set_index("K")
    g_scan = pd.read_csv(TAB / "gmm_regcovar.csv").query("reg_covar == @REG").set_index("K")
    for (m, K), lab in labels.items():
        stab = {"kmeans": k_scan.stab_mean.get(K), "gmm": g_scan.stab_mean.get(K), "ward": np.mean(ward_stab[K])}[m]
        rows.append({"method": m, "K": K, "silhouette": scan.silhouette(XS, lab), "stability": stab,
                     "smallest": sizes[(m, K)].min(), "largest": sizes[(m, K)].max()})
    summary = pd.DataFrame(rows).round(3).sort_values(["K", "method"])
    print("\nSummary (silhouette on the evaluation sample; stability from 3a / Ward refits)")
    print(summary.to_string(index=False))
    summary.to_csv(TAB / "methods_summary.csv", index=False)

    agree = []
    for K in KS:
        for a, b in itertools.combinations(["kmeans", "gmm", "ward"], 2):
            agree.append({"K": K, "pair": f"{a} vs {b}", "ARI": adjusted_rand_score(labels[(a, K)], labels[(b, K)])})
    agree = pd.DataFrame(agree).round(3)
    print("\nAgreement between methods (ARI on the evaluation sample)")
    print(agree.pivot(index="K", columns="pair", values="ARI").assign(mean=lambda d: d.mean(axis=1).round(3)).to_string())
    agree.to_csv(TAB / "methods_agreement.csv", index=False)

    # ------------------------------------------------------------ HDBSCAN grid
    pca = PCA(10, random_state=SEED).fit(X)
    spaces = {f"{XS.shape[1]} features": XS, "10 PCs": pca.transform(XS)}  # label follows the feature count
    grid = [(spaces[s], mcs, ms, s) for s in spaces for mcs in [75, 150, 300, 750] for ms in [10, 50]]
    res = Parallel(n_jobs=8)(delayed(run_hdbscan)(*g) for g in grid)
    hrows = []
    for r in res:
        lab = r.pop("labels")
        keep = lab >= 0
        n_cl = len(set(lab[keep]))
        r.update({"n_clusters": n_cl, "noise_share": round(1 - keep.mean(), 3),
                  "largest_share": round(np.bincount(lab[keep]).max() / len(lab), 3) if n_cl else np.nan})
        for K in [5, 6]:
            r[f"ARI_vs_kmeans{K}"] = round(adjusted_rand_score(labels[("kmeans", K)][keep], lab[keep]), 3) if n_cl > 1 else np.nan
        hrows.append(r)
    hdb = pd.DataFrame(hrows)
    print("\nHDBSCAN grid (evaluation sample; ARI computed on non-noise points)")
    print(hdb.to_string(index=False))
    hdb.to_csv(TAB / "hdbscan_grid.csv", index=False)
    print(f"\nPCA: first 10 components explain {pca.explained_variance_ratio_.sum():.1%} of the variance")

    # ------------------------------------------------------------ diagnostic: how the clusterings relate
    # (added 22 Nov so the report can cite these numbers; all customers, same fits as above)
    def standout(lab, c, n=2):
        m = F[lab == c].mean()
        top = m.abs().sort_values(ascending=False).index[:n]
        return ", ".join(f"{col} {m[col]:+.2f}" for col in top)

    diag = []
    for name, a, b in [("kmeans6 -> kmeans4", ("kmeans", 6), ("kmeans", 4)),
                       ("kmeans6 -> gmm6", ("kmeans", 6), ("gmm", 6)),
                       ("gmm6 -> kmeans6", ("gmm", 6), ("kmeans", 6))]:
        la, lb = full_labels[a], full_labels[b]
        tab = pd.crosstab(la, lb, normalize="index")
        for c in tab.index:
            diag.append({"comparison": name, "cluster": c, "size_share": (la == c).mean(),
                         "partner_cluster": tab.loc[c].idxmax(), "share_in_partner": tab.loc[c].max(),
                         "partner_size_share": (lb == tab.loc[c].idxmax()).mean(), "stands_out": standout(la, c)})
    diag = pd.DataFrame(diag).round(3)
    diag.to_csv(TAB / "methods_diagnostic.csv", index=False)
    print("\nDiagnostic: where each cluster goes in the other clustering (all customers; stands_out = mean in sd units)")
    print(diag.to_string(index=False))
