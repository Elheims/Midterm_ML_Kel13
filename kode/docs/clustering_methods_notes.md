# Task 3: Methods and number of clusters (phase 3, parts c and d)

> **Read first.** Sections 3a and 3b below are **version 1** (30 features, three device columns). They are kept
> because they show how the web artefact was found; their logs are in `kode/outputs/clustering/archive_v1_device3/`.
> The numbers for the report are in **"Rerun with 28 features (v2)"** at the end.

## 3a. K scan (18 Nov)

Script: `kode/clustering/06_k_scan.py` (log `kode/outputs/clustering/k_scan.log`, table `kode/outputs/clustering/tables/k_scan.csv`).
K-Means and GMM (full covariance), K = 2–15, four representations (sqrt/CLR shares × weights A/B), 30k-customer pool.
Stability = ARI between models fitted on two random halves, 5 repeats.

### What the numbers say

| Observation | Evidence | Meaning |
|---|---|---|
| **Weights B are more stable than A** | K-Means stability at K = 5: sqrt_B 0.975 vs sqrt_A 0.812; clr_B 0.922 vs clr_A 0.712 | Equal group weights give more reproducible clusters → keep B |
| **sqrt vs CLR: close** | K = 5: sqrt_B 0.975 vs clr_B 0.922; K = 4: clr_B 0.981 vs sqrt_B 0.905 | No clear winner; sqrt_B slightly ahead at K ≥ 5 |
| **K-Means is stable up to K = 5, then drops** | sqrt_B: K = 3 0.986, K = 5 0.975, K = 6 0.832, K = 8 0.808 | Candidate K: 3–5 for K-Means |
| **Silhouette is low everywhere** | 0.05–0.11; best K = 3 (0.111) but K = 3–7 within 0.01 | Segments overlap heavily (normal for behaviour data); silhouette barely separates K values |
| **GMM is unstable and makes tiny clusters** | Stability 0.25–0.74; smallest cluster often 0.2–1% | Something is wrong with GMM here (below) |
| **BIC has no clear minimum** | Keeps falling to K ≈ 12–14 | Not trustworthy while the GMM problem exists |

### Why GMM fails: the discrete trap

Diagnostic (exploratory, sqrt_B, GMM K = 8): the smallest cluster (0.7%) is defined by device: inside it `perangkat_ios`
has a single value, and it is mostly `perangkat_web` (+2.7 sd). GMM models each cluster as a bell-shaped cloud; a
0/1 column with zero spread inside a cluster makes the "cloud" infinitely thin, which the likelihood rewards. GMM then
carves clusters out of device combinations instead of behaviour. This is a known weakness of GMM on one-hot or
integer columns, and it also breaks BIC.

### Preliminary look: K-Means K = 5 (sqrt_B) already gives readable segments

| Cluster | Size | Stands out by (mean, sd units) | Tentative reading |
|---|---|---|---|
| 0 | 23% | frequency +0.88, reviews +0.79, recency −0.57 | Active loyal |
| 1 | 21% | recency +1.36, frequency −1.11, sessions −1.17 | Dormant |
| 2 | 15% | basket +1.26, voucher −1.03, age +0.74 | Premium, big baskets |
| 3 | 11% | paylater +1.95, returns +1.36, age −0.68 | Paylater users |
| 4 | 30% | voucher +0.89, flash sale +0.83, basket −0.71, age −0.74 | Bargain hunters |

Not final (see the GMM fix below): the true number of segments may be larger if some segments differ mainly by category shares (weak signal),
which K-Means could merge.

### GMM fix: variance floor (`reg_covar`)

Script: `kode/clustering/07_gmm_regcovar.py` (table `gmm_regcovar.csv`, log `kode/outputs/clustering/gmm_regcovar.log`).
`reg_covar` adds a minimum variance to every column in every cluster, so a 0/1 column can no longer make a
cluster "infinitely thin". Weighted column variances in sqrt_B run from 0.099 (category shares) to 0.331.

| reg_covar | % of smallest column variance | Smallest cluster, K = 5–7 | Stability K = 4 / 5 / 6 | BIC shape |
|---|---|---|---|---|
| 0.001 (old) | 1% | 4–12% | 0.39 / 0.25 / 0.40 | no minimum |
| 0.01 | 10% | 7.5–9% | 0.76 / 0.55 / 0.57 | flat from K = 6 |
| **0.03** | **30%** | **6.7–9%** | **0.93 / 0.72 / 0.55** | big drops at K = 5 and 6, flat after (min K = 9, within 1%) |
| 0.1 | 100% | 5–8% | 0.82 / 0.79 / 0.72 | flat from K = 5 |

**Choice: 0.03.** It is the smallest floor that removes the tiny clusters for K ≤ 7 and gives BIC a clear elbow.
0.1 is rejected: it equals the whole variance of a category-share column, so GMM could no longer see any structure
in category shares.

**BIC elbow (reg 0.03):** 756.7k (K = 4) → 686.8k (K = 5) → 649.6k (K = 6) → ~640–650k for K = 7–15. Most of the
improvement is gained by K = 6.

### Where the evidence points so far

| Criterion | Suggests |
|---|---|
| K-Means stability (sqrt_B) | ≤ 5 (0.975 at 5, 0.832 at 6) |
| GMM BIC elbow (reg 0.03) | 5–6 |
| Silhouette | flat for K = 3–7, little help |

Candidate K: **5 or 6**. Step 3b compares all four methods for K = 4–7; agreement between methods that see clusters
differently is the tie-breaker.

## 3b. Four methods compared, K = 4–7 (18 Nov)

Script: `kode/clustering/08_compare_methods.py` (log `kode/outputs/clustering/compare_methods.log`; tables
`methods_summary.csv`, `methods_agreement.csv`, `hdbscan_grid.csv`). sqrt_B; K-Means and GMM on all customers,
Ward on a 15k sample, HDBSCAN on the same 15k sample.

| K | Silhouette K-Means / GMM / Ward | Stability K-Means / GMM / Ward | Mean agreement (ARI between methods) |
|---|---|---|---|
| 4 | 0.104 / 0.112 / 0.105 | 0.905 / 0.931 / 0.852 | 0.690 |
| 5 | 0.099 / 0.097 / 0.093 | 0.975 / 0.717 / 0.803 | 0.572 |
| 6 | 0.101 / 0.075 / 0.085 | 0.832 / 0.553 / 0.653 | 0.520 |
| 7 | 0.100 / 0.096 / 0.085 | 0.836 / 0.626 / 0.695 | **0.733** (K-Means vs GMM 0.810) |

**HDBSCAN finds no segments.** Across 16 settings it finds at most 2 clusters (one holding 49–85% of customers) or
labels everything noise; ARI with K-Means ≈ 0–0.14. Density-based clustering needs gaps of low density between
segments; here the segments overlap without such gaps (consistent with silhouette ≈ 0.1). Reported as a negative
result, not used further.

### Diagnostic: what the clusters are at K = 7 (exploratory)

K-Means and GMM at K = 7 find the same 7 groups (ARI 0.81). Six are behavioural; **one is an artefact**:

| Group (K-Means K = 7) | Share | Stands out by |
|---|---|---|
| **Web users** | 7.7% | `perangkat_web` +3.22 and nothing else of note |
| Active loyal | 20.5% | frequency +0.93, reviews +0.86, items/order +0.84, morning +0.75, food +0.61 |
| New, browsing a lot | 9.3% | membership −1.50, sessions +1.08, frequency −0.64 |
| Paylater + returns | 9.0% | paylater +2.14, returns +1.48, age −0.72, fashion +0.60 |
| Dormant | 18.4% | recency +1.38, sessions −1.24, frequency −1.12 |
| Premium | 13.9% | basket +1.32, iOS +1.25, voucher −1.06 |
| Promo hunters | 21.1% | voucher +1.06, flash sale +1.02, age −0.82, night +0.78 |

**Why the web cluster is fake:** in phase 2 `perangkat_web` alone had R²_outside −0.003 and η² 0.004 (noise). Web
users are 8.8%, so after standardizing the 0/1 column a web user sits at +3.22: a big, clean jump that K-Means and
GMM both carve into its own cluster. iOS is different: it is tied to the premium segment (+1.25). Keeping all three
device columns "because device is one variable" (phase 2) was the wrong call; the evidence says only the iOS
contrast carries segment information.

**Implication:** with the fake web cluster removed, K = 7 becomes **6 behavioural segments**, and the "new, browsing"
segment only appears from K = 6. This also explains why K = 6 looked weak: one of its clusters was being spent on
web users.

## Rerun with 28 features (v2, 18 Nov)

Same scripts (06, 07, 08), same seeds; only change: device = `perangkat_ios` only. Logs in `kode/outputs/clustering/`.

### Criteria per K (sqrt_B)

| K | K-Means stability | GMM stability (reg 0.03) | GMM BIC (thousands) | Ward stability | Silhouette K-Means | Mean agreement between methods |
|---|---|---|---|---|---|---|
| 4 | 0.910 | 0.839 | 787.8 | 0.893 | 0.111 | **0.832** |
| 5 | 0.851 | 0.659 | 782.9 | 0.722 | 0.101 | 0.698 |
| 6 | **0.979** | 0.695 | **746.1** (−36.8) | 0.849 | 0.106 | 0.614 (K-Means vs Ward 0.739) |
| 7 | 0.939 | 0.722 | 743.1 (−3.0) | 0.792 | 0.096 | 0.587 |
| 8 | 0.786 | 0.812 | 736.3 | – | – | – |

(K = 4–7 from 08 on the 15k evaluation sample; K = 8 from the 3a scan only. Stability for K-Means and GMM from the
30k pool, 5 split-half pairs.)

- **K-Means stability peaks at K = 6** (0.979), the best value for any K ≥ 4. In v1 it fell at K = 6 (0.832)
  because one cluster went to web users.
- **GMM BIC elbow at K = 6:** the drop from 5 to 6 (−36.8k) is the only large one; after K = 6 BIC is flat.
- **Agreement is highest at K = 4**, because K = 4 is the coarse level that every method finds (below).
- **HDBSCAN is still negative:** on 28 features almost everything is noise (93–100%); on 10 PCs it finds 2 groups,
  ARI with K-Means ≤ 0.13. Same conclusion as v1.

### Diagnostic: what the clusters are (exploratory, all customers)

K-Means K = 6 (the web cluster is gone; these are the six behavioural segments seen in v1 at K = 7):

| Cluster | Share | Stands out by (mean, sd units) | Tentative reading |
|---|---|---|---|
| 1 | 22.8% | frequency +0.90, items/order +0.81, reviews +0.81, morning +0.75, food +0.61 | Active loyal |
| 5 | 23.7% | voucher +1.06, flash sale +1.01, age −0.84, basket −0.78, night +0.76 | Promo hunters |
| 0 | 20.1% | recency +1.36, sessions −1.22, frequency −1.11 | Dormant |
| 2 | 14.0% | basket +1.33, iOS +1.17, voucher −1.08, age +0.79 | Premium |
| 4 | 9.9% | paylater +2.11, returns +1.42, age −0.72, fashion +0.60 | Paylater + returns |
| 3 | 9.5% | membership −1.69, sessions +1.09, frequency −0.66 | New, browsing |

**K = 4 is nested inside K = 6.** Dormant, active loyal and premium are the same at K = 4 and K = 6 (99–100% of
customers stay together). The fourth K = 4 cluster (41%, "young, promo") holds promo hunters (98%), paylater (97%)
and new browsing customers (84%). So K = 4 merges three segments that differ clearly (paylater +2.11, membership
−1.69); the higher agreement at K = 4 only says that the coarse split is easy, not that it is the right level.

**Why GMM disagrees at K = 6.** GMM K = 6 matches K-Means on four segments (83–84% overlap) but (a) makes a cluster
of 13.7% that stands out on `perangkat_ios` (+1.67) and little else, and (b) merges paylater into promo hunters (84%).
The same discrete trap as in 3a, now on the one remaining 0/1 column: a 0/1 column gives a cluster where iOS has
almost no spread, which the likelihood rewards. K-Means and Ward do not use a likelihood, so they are not affected.

## 3c. Final decision (18 Nov, approved by member 1)

**Method: K-Means, K = 6**, on the sqrt_B representation (28 features, group weights B), `n_init = 10`, seed 42.

| Requirement | Evidence |
|---|---|
| Part c, at least 3 methods | K-Means, GMM, Ward and HDBSCAN compared; HDBSCAN reported as a negative result |
| Part d, criterion 1: stability | K-Means stability is highest at K = 6 among K ≥ 4 (0.979) |
| Part d, criterion 2: BIC | GMM (reg_covar 0.03) has its only large drop at K = 6 (−36.8k), flat afterwards |
| Supporting evidence | K-Means and Ward agree at K = 6 (ARI 0.739); the six segments are readable; K = 4 merges three distinct segments |

Limits to state in the report: silhouette is low (0.106), so the segments overlap; GMM agrees only partly at K = 6
(ARI 0.571) because of the 0/1 iOS column.

## Update 22 Nov: numbers for the report

- `08_compare_methods.py` now saves `methods_diagnostic.csv` (all customers): where each K-Means K = 6 cluster goes at
  K = 4 and in GMM K = 6, and where each GMM K = 6 cluster goes in K-Means. It reproduces the exploratory numbers above:
  dormant, active loyal and premium stay whole at K = 4 (99.3-99.8%); promo (98.4%), paylater (97.2%) and new (83.9%)
  merge into one K = 4 cluster (41.1%); GMM cluster 3 (13.7%) stands out on iOS (+1.67) and matches no K-Means segment
  (at most 32.5%); 84.1% of paylater and 83.0% of promo customers share one GMM cluster (30.5%).
- The HDBSCAN space label in `hdbscan_grid.csv` said "30 features" (left over from v1); it now follows the feature
  count ("28 features"). All other tables of 08 are byte-identical after the rerun.
- The v1 statements in the first half of this file (K-Means stability 0.832 at K = 6, BIC 649.6k at K = 6, v1 method
  table) are outdated; the report uses the v2 numbers only.
