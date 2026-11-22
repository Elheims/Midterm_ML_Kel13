# Task 3: Stability of the final clustering (phase 4, part e)

Script: `kode/clustering/09_stability.py` (log `kode/outputs/clustering/stability.log`; tables `stability_global.csv`,
`stability_jaccard.csv`). Final model: K-Means, K = 6, sqrt_B, `n_init = 10`, seed 42.

## Design (approved by member 1, 18 Nov)

| Item | Choice | Why |
|---|---|---|
| Bootstrap | 50 replicates, n customers drawn with replacement | Standard scheme (Hennig, 2007) |
| Subsample | 50 replicates, 20% of customers (23,640) without replacement | Harder test: with 118,200 customers the centroids barely move under the bootstrap |
| Comparison | K = 5 and K = 7 on the same resamples | Shows whether K = 6 is more stable than its neighbours |
| Global measure | ARI against the reference model (all customers); ARI between all 1,225 pairs of replicates (15,000 customers) | Part e asks for ARI |
| Per-cluster measure | Best-match Jaccard per reference cluster | ARI can hide one weak segment |
| Rule, fixed before the run | Mean Jaccard ≥ 0.75 stable; 0.60–0.75 doubtful; < 0.60 not trustworthy | Hennig (2007) |

## Results: global (ARI)

| K | Scheme | ARI vs reference, mean ± SD (min) | ARI between replicates, mean ± SD (min) | Weakest cluster, mean Jaccard |
|---|---|---|---|---|
| 5 | bootstrap | 0.988 ± 0.027 (0.801) | 0.981 ± 0.036 (0.802) | 0.979 |
| 5 | subsample 20% | 0.944 ± 0.080 (0.791) | 0.916 ± 0.086 (0.790) | 0.876 |
| **6** | **bootstrap** | **0.994 ± 0.001 (0.992)** | **0.992 ± 0.001 (0.988)** | **0.991** |
| **6** | **subsample 20%** | **0.988 ± 0.002 (0.984)** | **0.984 ± 0.003 (0.974)** | **0.981** |
| 7 | bootstrap | 0.989 ± 0.002 (0.984) | 0.986 ± 0.003 (0.975) | 0.975 |
| 7 | subsample 20% | 0.980 ± 0.004 (0.972) | 0.972 ± 0.006 (0.952) | 0.952 |

## Results: per segment at K = 6 (mean Jaccard)

Segment names are tentative until phase 6.

| Cluster | Tentative segment | Share | Bootstrap | Subsample 20% (lowest replicate) |
|---|---|---|---|---|
| 0 | Dormant | 20.1% | 0.997 | 0.995 (0.993) |
| 1 | Active loyal | 22.8% | 0.996 | 0.991 (0.985) |
| 2 | Premium | 14.0% | 0.995 | 0.990 (0.980) |
| 3 | New, browsing | 9.5% | 0.991 | 0.981 (0.968) |
| 4 | Paylater + returns | 9.9% | 0.992 | 0.984 (0.974) |
| 5 | Promo hunters | 23.7% | 0.995 | 0.990 (0.986) |

All six segments pass the 0.75 rule in all 100 replicates; none dissolved (Jaccard < 0.5).

## Reading

- **K = 6 is the most stable of the three K values** under both schemes, with the highest mean and the smallest spread.
- **K = 5 is clearly weaker:** on 20% subsamples two clusters are recovered in only 78% of replicates, and one
  dissolves in 6%.
- **K = 7 is only slightly weaker than K = 6** (0.980 vs 0.988 on subsamples). Stability alone does not rule out
  K = 7; the choice of K = 6 also rests on the BIC elbow (phase 3).

## Limits to state in the report

- Stability shows that the segments can be reproduced, not that they equal the hidden reference segments.
- Scaling and weights stay fixed from the full data, so only the clustering step is resampled.
- Replicates overlap with the data of the reference model, so ARI against the reference is somewhat optimistic.
