# Task 3: Preprocessing (phase 1, part a)

Script: `kode/clustering/03_preprocess.py`. Tables: `kode/outputs/clustering/tables/prep_rules.csv`, `prep_skew.csv`.
Output: `data/processed/clustering_prep_clr.parquet` and `clustering_prep_sqrt.parquet` (118,200 customers × 61
standardized features each), `clustering_bots.csv` (1,800 ids).

## Why preprocess at all

Clustering compares customers by distance. Without preprocessing, columns with big numbers (rupiah) dominate,
long tails let a few customers stretch the scale, and shares that sum to 1 distort distances.

## Steps, in order

| Step | What | Rows | Why |
|---|---|---|---|
| 1. Bots | Set aside customers with robust z > 10 on sessions, wishlist and ad clicks | 1,800 | Extreme points pull cluster centers; they become `-1` |
| 2. Clip | `rasio_konversi` > 1 → 1 | 656 | Impossible; few rows, simplest fix |
| | `belanja_30h` > `belanja_90h` → `belanja_90h` | 100 | Impossible |
| | `ulasan_90h` > `frekuensi_90h` → `frekuensi_90h` | 136 | Impossible |
| | Recency > 90 with orders: **kept** | 5,248 | Probably carries segment information (see audit notes, 17 Nov update) |
| | Returns > orders: **kept** | 5,997 | Same |
| 3. Fill `rata2_keranjang` | For the zero-order customers, median of the 10 most similar customers | 6,647 | Undefined (0 / 0), not lost. KNN = "ask your 10 nearest look-alikes" |
| 4. Transform | `log1p` on 15 count/money/duration columns; `sqrt` on `rasio_konversi` | all | Pulls in long right tails. `sqrt` for the 0–1 ratio because `log1p` barely changes values that small |
| 5. Compositions | Two versions: **CLR** (zeros replaced by δ = 0.65 × 0.0001, then log-ratio) and **sqrt** | 72,109 rows with a zero category share; 146 with a zero time share | Shares are not independent (one up → another down). CLR is the standard fix; sqrt is a simpler alternative that needs no zero handling. Phase 3 decides which works better |
| 6. Categoricals | `perangkat` → 3 one-hot columns; `kota_tier` kept as 1/2/3 | all | Devices have no order; city tiers do |
| 7. Winsorize + scale | Clip each column to its 0.5th–99.5th percentile, then mean 0 / sd 1 | ~0.8% of cells | Limits the pull of remaining extremes; makes every column count equally |

## Evidence

Skew before → after: recency 7.96 → 0.79, rata2_keranjang 3.57 → 0.29, sessions 2.29 → −0.01, membership
3.27 → −0.25, frequency 3.54 → −0.21 (full table in `prep_skew.csv`). Most columns now have |skew| < 1.

Filled-in `rata2_keranjang` (rupiah): median 178,800 vs 183,900 observed, so the level matches. The spread is
narrower (p10–p90: 118k–291k filled vs 70k–596k observed), which is expected because a median of 10 neighbours
averages out extremes.

## Two problems to resolve later

1. **Spending columns have a gap at zero.** After `log1p`, `belanja_90h` and `belanja_30h` still have skew −3. The
   6,647 zero-order customers sit at 0 while the smallest real spend (~10,000 rupiah) maps to ~9.2: a gap made by
   the unit (rupiah), not by behaviour. It would push these customers into their own cluster. Likely fix in phase 2:
   `belanja_90h = frekuensi_90h × rata2_keranjang`, so keep frequency + basket (no gap) and drop the spending
   columns as redundant.
2. **CLR has spikes at the low end.** Zero shares become δ = 0.000065, whose log-ratio (about −5 to −6) sits far
   below real small shares. With 18.6% zeros in `porsi_pertanian` this could form fake structure. The sqrt version
   has no such spike. Phase 3 compares both.
