"""Task 3, phase 5 (part g): figures of the anomaly evidence.

  anomaly_1_bots.png       : bots against all other customers on the three columns of the bot rule
  anomaly_2_distance.png   : distance to the nearest segment centre (is there a separate outlier group?)
  anomaly_3_detectors.png  : do three outlier detectors flag the same customers?
  anomaly_4_ari_cost.png   : simulated ARI lost when normal customers are labelled -1

Figures 3 and 4 read the tables written by 10_anomalies.py, so run that script first.

Run:  .venv/Scripts/python.exe kode/clustering/fig_anomaly_evidence.py   (under a minute)
"""
import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
scan = importlib.import_module("06_k_scan")
SEED = scan.SEED
OUT = scan.OUTPUTS / "clustering" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

SURFACE, INK, INK2, GRID, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#b9b8b1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
DASH = (0, (4, 3))
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
})


def titled(fig, title, subtitle):
    fig.text(0.015, 0.975, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.015, 0.915, subtitle, fontsize=9.5, color=INK2, va="top")


# ---------------------------------------------------------------- data
F = pd.read_parquet(scan.DATA_PROCESSED / "clustering_features_sqrt.parquet")
X = F.to_numpy() * scan.weights[F.columns].to_numpy()
d1 = KMeans(6, n_init=10, random_state=SEED).fit(X).transform(X).min(axis=1)
raw = pd.read_csv(scan.DATA_PROCESSED.parent / "raw" / "clustering.csv.gz", index_col="id_pelanggan")
bots = pd.read_csv(scan.DATA_PROCESSED / "clustering_bots.csv").id_pelanggan

# ---------------------------------------------------------------- 1. bots
B = ["sesi_per_minggu", "wishlist", "klik_iklan_30h"]
med, mad = raw[B].median(), 1.4826 * (raw[B] - raw[B].median()).abs().median()
limit = med + 10 * mad
n_high = (raw[B] > limit).sum(axis=1)
single = n_high.index[n_high == 1]
rest = raw.index.difference(pd.Index(bots)).difference(single)
rest = np.random.default_rng(SEED).choice(rest, 20_000, replace=False)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
for ax, (col, name) in zip(axes, [("klik_iklan_30h", "Ad clicks in 30 days + 1"), ("wishlist", "Wishlist items + 1")]):
    ax.scatter(raw.loc[rest, "sesi_per_minggu"], raw.loc[rest, col] + 1, s=4, color=MUTED, alpha=0.35,
               linewidths=0, rasterized=True, label="Other customers (20,000 shown)")
    ax.scatter(raw.loc[bots, "sesi_per_minggu"], raw.loc[bots, col] + 1, s=7, color=BLUE, alpha=0.55,
               linewidths=0, rasterized=True, label="Bots (1,800)")
    ax.scatter(raw.loc[single, "sesi_per_minggu"], raw.loc[single, col] + 1, s=16, color=ORANGE,
               edgecolors=SURFACE, linewidths=0.5, label=f"Extreme on one column only ({len(single)})")
    ax.axvline(limit["sesi_per_minggu"], color=INK2, lw=0.8, ls=DASH)
    ax.axhline(limit[col] + 1, color=INK2, lw=0.8, ls=DASH)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sessions per week")
    ax.set_ylabel(name)
handles, labels = axes[0].get_legend_handles_labels()
leg = fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, markerscale=2)
for h in leg.legend_handles:
    h.set_alpha(1)
titled(fig, "The 1,800 bots form their own group",
       "Dashed lines: robust z = 10, the rule used to find bots. A bot passes it on all three columns.")
fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.2, wspace=0.2)
fig.savefig(OUT / "anomaly_1_bots.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 2. distance
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.hist(d1, bins=110, color=BLUE, linewidth=0)
ax.set_yscale("log")
ax.set_ylim(0.7, 30_000)
ax.set_xlim(right=3.75)
ax.set_xlabel("Distance to the nearest segment centre")
ax.set_ylabel("Customers (log scale)")
ax.grid(axis="x", visible=False)
for q, name, y in [(0.99, "99%", 9_000), (0.999, "99.9%", 2_500), (1.0, "farthest", 700)]:
    v = np.quantile(d1, q)
    ax.axvline(v, color=INK2, lw=0.8, ls=DASH)
    ax.text(v + 0.012, y, f"{name}: {v:.2f}", color=INK2, fontsize=9)
titled(fig, "Beyond the bots, no separate outlier group appears",
       "118,200 customers, bots excluded. The count falls steadily toward the farthest customer, with no second bump.")
fig.subplots_adjust(left=0.08, right=0.985, top=0.83, bottom=0.14)
fig.savefig(OUT / "anomaly_2_distance.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 3. detectors
det = pd.read_csv(scan.TAB / "anomaly_detectors.csv")
vals = {"Distance vs Isolation Forest": det.distance_vs_isolation_forest.tolist(),
        "Distance vs LOF (30,000 customers)": det.distance_vs_lof_30k.tolist()}
fig, ax = plt.subplots(figsize=(10, 4.4))
w = 0.34
for i, ((name, v), col) in enumerate(zip(vals.items(), [BLUE, ORANGE])):
    pos = np.arange(3) + (i - 0.5) * (w + 0.02)
    ax.bar(pos, v, w, color=col, label=name)
    for p, y in zip(pos, v):
        ax.text(p, y + 0.02, f"{y:.2f}", ha="center", fontsize=9.5, color=INK)
ax.axhline(1, color=INK2, lw=0.8, ls=DASH)
ax.text(2.54, 0.97, "1.00 = same customers", ha="right", va="top", fontsize=9, color=INK2)
ax.set_xticks(range(3), ["Top 0.1% most unusual", "Top 0.5%", "Top 1%"])
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.56, 2.56)
ax.set_ylabel("Overlap of flagged customers (Jaccard)")
ax.grid(axis="x", visible=False)
ax.legend(frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=1, loc="upper left", bbox_to_anchor=(0, 0.93))
titled(fig, "Three detectors flag mostly different customers",
       "A real outlier group should be flagged by all three, which would push the bars toward 1.")
fig.subplots_adjust(left=0.08, right=0.985, top=0.83, bottom=0.1)
fig.savefig(OUT / "anomaly_3_detectors.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 4. cost
cost = pd.read_csv(scan.TAB / "anomaly_ari_cost.csv")
rows = list(zip(cost.option, cost.ari_lost, cost.main))
fig, ax = plt.subplots(figsize=(10, 4.4))
y = np.arange(len(rows))[::-1]
ax.barh(y, [r[1] for r in rows], 0.62, color=[BLUE if r[2] else MUTED for r in rows])
for yy, r in zip(y, rows):
    ax.text(r[1] + 0.002, yy, f"{r[1]:.4f}", va="center", fontsize=9.5, color=INK)
ax.set_yticks(y, [r[0] for r in rows])
ax.set_xlim(0, 0.185)
ax.set_xlabel("ARI lost (simulation)")
ax.grid(axis="y", visible=False)
titled(fig, "Each normal customer labelled -1 costs ARI",
       "Simulation: K-Means labels are treated as the truth, and -1 counts as one extra group. Blue: options A, B and C.")
fig.subplots_adjust(left=0.33, right=0.985, top=0.83, bottom=0.14)
fig.savefig(OUT / "anomaly_4_ari_cost.png", dpi=200)
plt.close(fig)
print("saved to", OUT)
