"""Task 3, phase 7: report figures for parts c-d and f (Indonesian, no titles; see figstyle.py).

  clustering_pemilihan_k.png      : the criteria for K, from k_scan.csv (K-Means, sqrt_B) and gmm_regcovar.csv (0.03)
                                    a. K-Means stability (ARI)  b. GMM BIC  c. K-Means silhouette (supporting only)
  clustering_profil_segmen.png    : 6 segments x 16 measures; colour = segment / all customers, cell = real value
  clustering_porsi_pendapatan.png : share of customers vs share of 90-day revenue per segment

Reads only tables written by 06, 07 and 11, so it takes a few seconds.
Run:  .venv/Scripts/python.exe kode/clustering/13_report_figures.py
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402

scan = importlib.import_module("06_k_scan")
TAB, K_FINAL, REG = scan.TAB, 6, 0.03

SEGMENTS = ["Loyal Aktif", "Premium", "Pemburu Promo", "Paylater Sering Retur", "Pelanggan Dorman",
            "Pelanggan Baru Penjelajah"]  # order: revenue share, high to low
ALL = "Semua pelanggan"


# ---------------------------------------------------------------- 1. criteria for K
def fig_k():
    km = pd.read_csv(TAB / "k_scan.csv").query("rep == 'sqrt_B' and method == 'kmeans'").set_index("K")
    gm = pd.read_csv(TAB / "gmm_regcovar.csv").query("reg_covar == @REG").set_index("K")
    assert len(km) == len(gm) == 14
    panels = [
        ("a. Stabilitas K-Means (ARI)", km.stab_mean, km.stab_sd, 3, "lebih tinggi lebih baik", (12, -26)),
        ("b. BIC GMM, ribu", gm.bic / 1000, None, 1, "lebih rendah lebih baik", (6, 8)),
        ("c. Silhouette K-Means", km.silhouette, None, 3, "lebih tinggi lebih baik", (6, 8)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(fs.WIDTH, 2.35))
    for ax, (title, y, sd, dec, note, offset) in zip(axes, panels):
        ax.axvline(K_FINAL, color=fs.AXIS, lw=1, ls=fs.DASH, zorder=1)
        if sd is not None:
            ax.fill_between(y.index, y - sd, (y + sd).clip(upper=1), color=fs.BLUE, alpha=0.15, linewidth=0)
        ax.plot(y.index, y, color=fs.BLUE, marker="o", ms=3.5, zorder=3)
        ax.plot([K_FINAL], [y[K_FINAL]], "o", ms=8, color=fs.BLUE, mec=fs.SURFACE, mew=1.5, zorder=4)
        ax.annotate(f"K = 6: {fs.num(y[K_FINAL], dec)}", (K_FINAL, y[K_FINAL]), xytext=offset,
                    textcoords="offset points", fontsize=8.5, color=fs.INK, zorder=5,
                    bbox=dict(facecolor=fs.SURFACE, edgecolor="none", alpha=0.9, pad=1))
        ax.set_title(title, pad=13)
        ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=7.5, color=fs.INK2, va="bottom")
        ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
        ax.set_xlabel("Jumlah cluster K")
        ax.grid(axis="x", visible=False)
        fs.axis_format(ax, "y", dec=0 if dec == 1 else 2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.8, bottom=0.2, wspace=0.32)
    fs.save(fig, "pemilihan_k")


# ---------------------------------------------------------------- 2. profile heatmap
ROWS = [  # (code in profile_segments.csv, label, formatter of the real value)
    ("frekuensi", "Order 90 hari (median)", lambda v: fs.num(v)),
    ("recency", "Hari sejak order terakhir (median)", lambda v: fs.num(v, 1)),
    ("sesi", "Sesi per minggu (median)", lambda v: fs.num(v, 1)),
    ("konversi", "Rasio konversi (median)", lambda v: fs.num(v, 3)),
    ("lama_member", "Lama member, bulan (median)", lambda v: fs.num(v, 1)),
    ("keranjang", "Nilai keranjang, Rp ribu (median)", lambda v: fs.num(v / 1000, 0)),
    ("item", "Barang per pesanan", lambda v: fs.num(v, 1)),
    ("kebutuhan_harian", "Porsi belanja kebutuhan harian", lambda v: fs.pct(v, 0)),
    ("persen_voucher", "Pesanan dengan voucher", lambda v: fs.pct(v, 0)),
    ("persen_flash_sale", "Pesanan flash sale", lambda v: fs.pct(v, 0)),
    ("jam_malam", "Porsi belanja malam hari", lambda v: fs.pct(v, 0)),
    ("persen_paylater", "Pesanan paylater", lambda v: fs.pct(v, 0)),
    ("persen_cod", "Pesanan COD", lambda v: fs.pct(v, 0)),
    ("tingkat_retur", "Tingkat retur", lambda v: fs.pct(v, 1)),
    ("ios", "Pengguna iOS", lambda v: fs.pct(v, 0)),
    ("umur", "Umur, tahun (median)", lambda v: fs.num(v)),
]
GROUP_BREAKS = [5, 8, 11, 14]  # lines between activity, value, promo, payment and returns, people
CLIP = 2.0  # colour saturates at 4x or 1/4 of all customers


def fig_profiles():
    prof = pd.read_csv(TAB / "profile_segments.csv", index_col="kode").drop(columns="ukuran").astype(float)
    codes = [r[0] for r in ROWS]
    vals = prof.loc[codes, SEGMENTS + [ALL]]
    ratio = np.log2(vals[SEGMENTS].div(vals[ALL], axis=0)).clip(-CLIP, CLIP).to_numpy()
    n_r, n_c = len(ROWS), len(SEGMENTS)

    fig, ax = plt.subplots(figsize=(fs.WIDTH, 5.0))
    ax.imshow(ratio, cmap=fs.DIVERGING, vmin=-CLIP, vmax=CLIP, aspect="auto",
              extent=(-0.5, n_c - 0.5, n_r - 0.5, -0.5))
    for i, (code, _, f) in enumerate(ROWS):
        for j, seg in enumerate(SEGMENTS):
            dark = abs(ratio[i, j]) > 1.25
            ax.text(j, i, f(vals.loc[code, seg]), ha="center", va="center", fontsize=8,
                    color="#ffffff" if dark else fs.INK)
        ax.text(n_c + 0.05, i, f(vals.loc[code, ALL]), ha="center", va="center", fontsize=8, color=fs.INK2)
    for x in np.arange(n_c) + 0.5:  # 2 px surface gaps between cells
        ax.axvline(x, color=fs.SURFACE, lw=2)
    for y in np.arange(n_r) + 0.5:
        ax.axhline(y, color=fs.SURFACE, lw=4 if y + 0.5 in GROUP_BREAKS else 1.5)
    labels = ["Loyal\nAktif", "Premium", "Pemburu\nPromo", "Paylater\nSering\nRetur", "Pelanggan\nDorman",
              "Pelanggan\nBaru\nPenjelajah", "Semua\npelanggan"]
    ax.set_xticks(list(range(n_c)) + [n_c + 0.05], labels, fontsize=8, linespacing=1.1)
    ax.xaxis.tick_top()
    ax.get_xticklabels()[-1].set_color(fs.INK2)
    ax.set_yticks(range(n_r), [r[1] for r in ROWS], fontsize=8)
    ax.set_xlim(-0.5, n_c + 0.6)
    ax.set_ylim(n_r - 0.5, -0.5)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)

    cax = fig.add_axes([0.52, 0.045, 0.36, 0.022])
    cb = fig.colorbar(ax.images[0], cax=cax, orientation="horizontal")
    cb.set_ticks([-2, -1, 0, 1, 2], labels=["¼×", "½×", "sama", "2×", "4×"])
    cb.outline.set_visible(False)
    cax.tick_params(labelsize=8)
    fig.text(0.5, 0.056, "Warna: nilai segmen\ndibanding semua pelanggan", ha="right", va="center",
             fontsize=8, color=fs.INK2, linespacing=1.1)
    fig.subplots_adjust(left=0.3, right=0.985, top=0.87, bottom=0.1)
    fs.save(fig, "profil_segmen")


# ---------------------------------------------------------------- 3. customers vs revenue
def fig_revenue():
    prof = pd.read_csv(TAB / "profile_segments.csv", index_col="kode").drop(columns="ukuran").astype(float)
    cust, rev = prof.loc["porsi_pelanggan", SEGMENTS], prof.loc["porsi_pendapatan", SEGMENTS]
    assert rev.is_monotonic_decreasing, "SEGMENTS must be ordered by revenue share"
    fig, ax = plt.subplots(figsize=(fs.WIDTH, 2.7))
    y = np.arange(len(SEGMENTS))[::-1]
    h = 0.36
    for off, s, col, name in [(h / 2 + 0.02, cust, fs.BLUE, "Porsi pelanggan"),
                              (-h / 2 - 0.02, rev, fs.ORANGE, "Porsi pendapatan 90 hari")]:
        ax.barh(y + off, s, h, color=col, label=name)
        for yy, v in zip(y + off, s):
            ax.text(v + 0.006, yy, fs.pct(v), va="center", fontsize=8, color=fs.INK)
    ax.set_yticks(y, SEGMENTS)
    ax.set_xlim(0, 0.55)
    fs.axis_format(ax, "x", dec=0, percent=True)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=1, fontsize=8.5, handlelength=1.2)
    fig.subplots_adjust(left=0.3, right=0.985, top=0.97, bottom=0.1)
    fs.save(fig, "porsi_pendapatan")


if __name__ == "__main__":
    fig_k()
    fig_profiles()
    fig_revenue()
