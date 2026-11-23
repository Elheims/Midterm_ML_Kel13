# Task 3: Anomalies (phase 5, part g)

Script: `kode/clustering/10_anomalies.py` (log `kode/outputs/clustering/anomalies.log`; tables `anomaly_*.csv`).
Figures: `kode/clustering/fig_anomaly_evidence.py` (`kode/laporan/figures/clustering_anomali_*.png`, Indonesian, redone
on 21 Nov; the English `kode/outputs/clustering/figures/anomaly_1..4_*.png` were removed).
Output: `data/processed/clustering_anomalies.csv` (`id_pelanggan`, `reason`), used for `cluster.csv` in phase 7.

## Decision (approved by member 1, 18 Nov)

**Label −1 = the 1,800 bots only** (1.50% of 120,000 customers). The other 118,200 customers keep their segment.

Part g asks for customers who do not fit any segment. A customer between two segments still fits a segment, so
boundary customers are not anomalies.

## Evidence 1: the bots are a separate group

Rule: robust z > 10 on sessions per week, wishlist and ad clicks at the same time. Rerunning the rule on the raw data
gives the same 1,800 ids. No customer passes it on exactly two columns.

| Column | Limit at z = 10 | Highest z, non-bots | Lowest z, bots |
|---|---|---|---|
| Sessions per week | 42.58 | 17.44 | 20.16 |
| Wishlist | 84.13 | 10.66 | 14.03 |
| Ad clicks, 30 days | 49.48 | 11.02 | 32.38 |

| Median behaviour | Other customers | Extreme on one rule column (85) | Bots (1,800) |
|---|---|---|---|
| Sessions per week | 5.43 | 48.11 | 241.11 |
| Minutes per session | 8.01 | 8.11 | 0.60 |
| Wishlist | 9 | 10 | 150 |
| Ad clicks, 30 days | 5 | 5 | 200 |
| Orders, 90 days | 7 | 4 | 7 |
| Conversion | 0.10 | 0.01 | 0.00 |
| Months as member | 16.0 | 3.8 | 15.8 |

The purchases of bots look like those of other customers; only their activity in the app gives them away.

## Evidence 2: no second anomaly group

| Check | Result | Meaning |
|---|---|---|
| Distance to the nearest segment centre | Falls steadily to the maximum (median 2.04, 99.9% 3.03, maximum 3.41), no second bump | No separate far-away group |
| Robust z of the distance inside each segment | 317 customers above 3, 12 above 4, none above 5 | Nobody is extreme inside a segment |
| Agreement between detectors (Jaccard, top 0.1% / 0.5% / 1%) | Distance vs Isolation Forest 0.151 / 0.174 / 0.196; distance vs LOF 0.224 / 0.240 / 0.325 | The detectors flag mostly different customers |

## Unusual groups that were checked and kept

| Group | Customers | Why they stay | Most common segment |
|---|---|---|---|
| Extreme on one rule column | 85 | Normal session length (8.11 min), normal wishlist and ad clicks; mostly new members who browse a lot | Cluster 3, new and browsing (76.5%) |
| Very high conversion | 1,173 | Heavy buyers: median 40 orders in 90 days | Cluster 1, active loyal (68.6%) |
| No order in 90 days | 6,647 | Real low-activity customers (phase 1 test) | Cluster 0, dormant (77.2%) |
| More returns than orders (added 22 Nov) | 5,997 | Median 1 order and 1 extra return; 2.8% are in the farthest 1% (1% if by chance); normal session length (7.99 min). Likely returns of orders placed before the 90-day window (not tested: the data dictionary does not say how returns are counted). No fraud label exists in this data, so "scammers" can be neither confirmed nor ruled out | Cluster 0, dormant (49.7%) |

## Options compared (simulation)

The simulation treats the K-Means labels as the truth and counts −1 as one extra group.

| Option | Extra customers labelled −1 | ARI lost |
|---|---|---|
| **A. Bots only (chosen)** | 0 | 0.0000 |
| B. Bots + farthest in segment (z > 3) | 317 | 0.0034 |
| C. Bots + boundary customers (d1/d2 > 0.95) | 13,346 | 0.1620 |

## Limits to state in the report

- Features are winsorized at p0.5/p99.5, so the distance understates extreme values; the raw columns were checked separately.
- The z = 10 limit is our choice, but the result does not depend on it: every limit tested from 4 to 14 (4, 5, 6, 8,
  10, 12, 14) flags the same 1,800 customers. A limit of 3 adds 3 other customers; a limit of 15 misses 20 bots.
- The hidden reference anomalies are unknown, and so is how the score treats a normal customer labelled −1.
