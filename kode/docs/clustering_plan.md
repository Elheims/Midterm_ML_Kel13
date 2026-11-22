# Task 3 plan: customer segmentation (clustering)

Deadline 24 Nov 2026 23:59. Points: preprocessing + features 8, methods + K 6, stability + profiles + anomalies 6, hidden ARI 5.

## Core idea

We never see the ARI. Every decision must rest on evidence we *can* measure: whether a feature shows group
structure, cluster stability across reruns, agreement between methods, silhouette and BIC. Clustering has no single
correct answer (Hennig, 2015), so the report must state each decision and why.

## Phases

The order follows the standard applied workflow (Milligan, 1996; Milligan & Cooper): objects → variables →
standardization → distance → method → number of clusters → interpret, test, replicate.

| Phase | Part | What | Evidence for the report | Status |
|---|---|---|---|---|
| 0. Audit | — | Find data problems | `kode/docs/clustering_audit_notes.md`, `kode/clustering/01_audit.py` | done 12 Nov |
| 1. Preprocessing | a | Fix impossible values; zero-order block as missing + impute; set bots aside; log1p skewed columns; CLR on shares (zero replacement); one-hot `perangkat`, ordinal `kota_tier`; scale | Skew before/after, rule table, plots | next |
| 2. Feature selection | b | Drop `n*` noise (with a test); remove redundant information; weight feature groups | Keep/drop table with a reason per column | |
| 3. Methods + K | c, d | K-Means, GMM, Agglomerative (Ward), HDBSCAN; K = 2–15 by silhouette, BIC, stability; agreement between methods | K-selection plot, method comparison table | |
| 4. Stability | e | 30–50 bootstrap/subsample refits; ARI between runs; per-cluster stability | Mean ± SD ARI | |
| 5. Anomalies | g | Bots + customers the final model fits badly; `-1` used sparingly | Counts and reasons | |
| 6. Profiles + actions | f | Median profile per segment, heatmap, names, one action each | Profile table, heatmap | |
| 7. Wrap-up | — | `cluster.csv`, one-command reproduction, ~5–6 report pages | — | |

Optional: build a synthetic dataset with known segments and check that the pipeline recovers them.

## Standard practice vs our own choices

| Choice | Standard? | Why |
|---|---|---|
| CLR for spending shares | Standard in compositional data analysis (Aitchison, 1986); often skipped in marketing | Shares summing to 1 are not independent; part a names compositional data explicitly |
| Remove bots before fitting | Yes (robust clustering, e.g. trimmed K-Means) | Extreme points pull cluster centers |
| Zero-order block as missing | Our call, from audit evidence | Values contradict other columns; test both options |
| Weight feature groups | Established (variable weighting), not universal | Otherwise 16 share columns outvote 5 purchase columns |
| Sparing use of `-1` | Exam-specific | A normal customer labeled `-1` likely costs ARI |
| Test on synthetic data | Yes (simulation studies, Milligan & Cooper) | Only way to check against a known answer |

## Working rule for each phase

1. Before code: what the step does, why, and the alternatives.
2. Member 1 decides where there is a real choice.
3. Run the code and show the evidence.
4. Write a notes file (source for the report).
5. Move on only when it is understood.

## Schedule

| Dates | Work |
|---|---|
| 15–16 Nov | Preprocessing |
| 17 Nov | Feature selection |
| 18–19 Nov | Methods and K |
| 20 Nov | Stability and anomalies |
| 21 Nov | Profiles |
| 22–23 Nov | Report |
| 24 Nov | Buffer; merge pull requests |

## Sources (verify before citing)

- Milligan, G. W. (1996). Clustering validation: results and implications for applied analyses.
- Hennig, C. (2015). What are the true clusters? *Pattern Recognition Letters*.
- von Luxburg, U. (2010). Clustering stability: an overview.
- Aitchison, J. (1986). *The Statistical Analysis of Compositional Data*.
- Greenacre, M. *Compositional Data Analysis in Practice*.
- Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of clusters via the gap statistic.
- Hennig, C. (2007). Cluster-wise assessment of cluster stability.
- Bruce, Bruce & Gedeck. *Practical Statistics for Data Scientists*, chapter on unsupervised learning.
