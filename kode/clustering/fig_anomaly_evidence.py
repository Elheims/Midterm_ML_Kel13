"""Task 3, part g: figures of the anomaly evidence (Indonesian, no titles; see figstyle.py).

  clustering_anomali_bot.png        (report)   : bots against all other customers on the columns of the bot rule
  clustering_anomali_jarak.png      (appendix) : distance to the nearest segment centre (a separate outlier group?)
  clustering_anomali_detektor.png   (appendix) : do three outlier detectors flag the same customers?
  clustering_anomali_biaya_ari.png  (appendix) : simulated ARI lost when normal customers are labelled -1

The last two read tables written by 10_anomalies.py, so run that script first.
Run:  .venv/Scripts/python.exe kode/clustering/fig_anomaly_evidence.py   (under a minute)
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402

scan = importlib.import_module("06_k_scan")
SEED = scan.SEED

# ---------------------------------------------------------------- data
F = pd.read_parquet(scan.DATA_PROCESSED / "clustering_features_sqrt.parquet")
X = F.to_numpy() * scan.weights[F.columns].to_numpy()
d1 = KMeans(6, n_init=10, random_state=SEED).fit(X).transform(X).min(axis=1)
raw = pd.read_csv(scan.DATA_RAW / "clustering.csv.gz", index_col="id_pelanggan")
bots = pd.read_csv(scan.DATA_PROCESSED / "clustering_bots.csv").id_pelanggan

# ---------------------------------------------------------------- 1. bots
B = ["sesi_per_minggu", "wishlist", "klik_iklan_30h"]
med, mad = raw[B].median(), 1.4826 * (raw[B] - raw[B].median()).abs().median()
limit = med + 10 * mad
n_high = (raw[B] > limit).sum(axis=1)
single = n_high.index[n_high == 1]
rest = raw.index.difference(pd.Index(bots)).difference(single)
rest = np.random.default_rng(SEED).choice(rest, 20_000, replace=False)
fig, axes = plt.subplots(1, 2, figsize=(fs.WIDTH, 2.9))
for ax, (col, name) in zip(axes, [("klik_iklan_30h", "Klik iklan 30 hari + 1"), ("wishlist", "Barang wishlist + 1")]):
    ax.scatter(raw.loc[rest, "sesi_per_minggu"], raw.loc[rest, col] + 1, s=2.5, color=fs.LIGHT_GREY, alpha=0.4,
               linewidths=0, rasterized=True, label=f"Pelanggan lain ({fs.num(len(rest))} ditampilkan)")
    ax.scatter(raw.loc[bots, "sesi_per_minggu"], raw.loc[bots, col] + 1, s=4, color=fs.BLUE, alpha=0.55,
               linewidths=0, rasterized=True, label=f"Bot ({fs.num(len(bots))})")
    ax.scatter(raw.loc[single, "sesi_per_minggu"], raw.loc[single, col] + 1, s=12, color=fs.ORANGE,
               edgecolors=fs.SURFACE, linewidths=0.5, label=f"Ekstrem di satu kolom saja ({fs.num(len(single))})")
    ax.axvline(limit["sesi_per_minggu"], color=fs.INK2, lw=0.8, ls=fs.DASH)
    ax.axhline(limit[col] + 1, color=fs.INK2, lw=0.8, ls=fs.DASH)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sesi per minggu")
    ax.set_ylabel(name)
handles, labels = axes[0].get_legend_handles_labels()
leg = fig.legend(handles, labels, loc="lower center", ncol=3, markerscale=2.5, fontsize=8, handletextpad=0.3)
for h in leg.legend_handles:
    h.set_alpha(1)
fig.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.27, wspace=0.25)
fs.save(fig, "anomali_bot")

# ---------------------------------------------------------------- 2. distance
fig, ax = plt.subplots(figsize=(fs.WIDTH, 2.6))
ax.hist(d1, bins=110, color=fs.BLUE, linewidth=0)
ax.set_yscale("log")
ax.set_ylim(0.7, 30_000)
ax.set_xlim(right=3.8)
ax.set_xlabel("Jarak ke pusat segmen terdekat")
ax.set_ylabel("Pelanggan (skala log)")
fs.axis_format(ax, "x", dec=1)
ax.grid(axis="x", visible=False)
for q, name, y in [(0.99, "P99", 9_000), (0.999, "P99,9", 2_500), (1.0, "terjauh", 700)]:
    v = np.quantile(d1, q)
    ax.axvline(v, color=fs.INK2, lw=0.8, ls=fs.DASH)
    ax.text(v + 0.012, y, f"{name}: {fs.num(v, 2)}", color=fs.INK2, fontsize=8,
            bbox=dict(facecolor=fs.SURFACE, edgecolor="none", pad=1))
fig.subplots_adjust(left=0.1, right=0.99, top=0.96, bottom=0.18)
fs.save(fig, "anomali_jarak")

# ---------------------------------------------------------------- 3. detectors
det = pd.read_csv(scan.TAB / "anomaly_detectors.csv")
vals = {"Jarak vs Isolation Forest": det.distance_vs_isolation_forest.tolist(),
        "Jarak vs LOF (30.000 pelanggan)": det.distance_vs_lof_30k.tolist()}
fig, ax = plt.subplots(figsize=(fs.WIDTH, 2.6))
w = 0.34
for i, ((name, v), col) in enumerate(zip(vals.items(), [fs.BLUE, fs.ORANGE])):
    pos = np.arange(3) + (i - 0.5) * (w + 0.02)
    ax.bar(pos, v, w, color=col, label=name)
    for p, y in zip(pos, v):
        ax.text(p, y + 0.02, fs.num(y, 2), ha="center", fontsize=8, color=fs.INK)
ax.axhline(1, color=fs.INK2, lw=0.8, ls=fs.DASH)
ax.text(2.54, 0.97, "1,00 = pelanggan yang sama", ha="right", va="top", fontsize=8, color=fs.INK2)
ax.set_xticks(range(3), [f"{fs.pct(s, 1)} paling tidak biasa" for s in det.top_share])
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.56, 2.56)
ax.set_ylabel("Irisan pelanggan yang ditandai\n(Jaccard)")
fs.axis_format(ax, "y", dec=1)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=8)
fig.subplots_adjust(left=0.11, right=0.99, top=0.96, bottom=0.12)
fs.save(fig, "anomali_detektor")

# ---------------------------------------------------------------- 4. ARI cost
LABELS = {  # option in anomaly_ari_cost.csv -> Indonesian label
    "A. Bots only": "A. Hanya bot",
    "Bots + 118 farthest (0.1%)": "Bot + 118 terjauh (0,1%)",
    "B. Bots + 317 farthest in segment (z > 3)": "B. Bot + 317 terjauh di segmennya (z > 3)",
    "Bots + 591 farthest (0.5%)": "Bot + 591 terjauh (0,5%)",
    "Bots + 1,182 farthest (1%)": "Bot + 1.182 terjauh (1%)",
    "Bots + 2,364 farthest (2%)": "Bot + 2.364 terjauh (2%)",
    "C. Bots + 13,346 boundary customers": "C. Bot + 13.346 pelanggan di perbatasan",
}
cost = pd.read_csv(scan.TAB / "anomaly_ari_cost.csv")
assert set(cost.option) == set(LABELS), "options in anomaly_ari_cost.csv changed; update LABELS"
fig, ax = plt.subplots(figsize=(fs.WIDTH, 2.6))
y = np.arange(len(cost))[::-1]
ax.barh(y, cost.ari_lost, 0.62, color=[fs.BLUE if m else fs.LIGHT_GREY for m in cost.main])
for yy, v in zip(y, cost.ari_lost):
    ax.text(v + 0.002, yy, fs.num(v, 4), va="center", fontsize=8, color=fs.INK)
ax.set_yticks(y, [LABELS[o] for o in cost.option], fontsize=8)
ax.set_xlim(0, 0.185)
ax.set_xticks(np.arange(0, 0.19, 0.05))
ax.set_xlabel("ARI yang hilang (simulasi)")
fs.axis_format(ax, "x", dec=2)
ax.grid(axis="y", visible=False)
fig.subplots_adjust(left=0.37, right=0.99, top=0.97, bottom=0.17)
fs.save(fig, "anomali_biaya_ari")
