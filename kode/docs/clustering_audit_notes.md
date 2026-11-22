# Task 3: Clustering data audit (part 1)

Source: `kode/clustering/01_audit.py` (all numbers below come from it; tables in `kode/outputs/clustering/tables/audit_*.csv`).
Data: `clustering.csv.gz`, 120,000 customers × 60 columns, one row per customer, 90-day summary.

## Clean (no action needed)

- `id_pelanggan` unique; no duplicate rows, even ignoring the ID.
- Compositions are clean: the 16 `porsi_<kategori>` columns and the 4 `porsi_jam_*` columns each sum to 1 (±0.0005), all in [0, 1].
- `persen_*`, `rating_beri_rata2` (2.44–5), `umur` (17–66) are in range.
- Categoricals are clean: `kota_tier` ∈ {1, 2, 3} (ordinal), `perangkat` ∈ {android, ios, web}, no typos or missing values.
- `belanja_90h = frekuensi_90h × rata2_keranjang` holds exactly (ratio 0.997–1.004), so the three columns carry only two pieces of information.

## Findings

| # | Finding | Evidence | Rows | Likely meaning | Options (decide in preprocessing) |
|---|---|---|---|---|---|
| F1 | **Anonymous `n01`–`n15` look like pure noise** | Every n* column has \|Spearman ρ\| < 0.011 with every other column. Their shapes match textbook distributions, each used 2–3 times: U(0,100) ×3, lognormal ×2, Poisson(4) ×2, Cauchy clipped at ±500 ×2, Pareto-like ×2, Beta(0.5,0.5) ×2 (bimodal), N(0,1) ×2 | all | Distractor columns | Drop, but first confirm in feature selection that they carry no cluster structure. Note: n06/n13 are bimodal and would create fake clusters if kept |
| F2 | **`n11`–`n15` are not in `kamus_data.md`** | Dictionary says `n01`–`n10` | all | Undocumented columns | Mention in the report; same handling as F1 |
| F3 | **Zero-order block** | `frekuensi_90h = 0`, `belanja_90h = 0`, `belanja_30h = 0` and `rata2_keranjang` missing on exactly the same rows. But 5,400 of them have recency ≤ 90 days (median 38.5), 2,797 have returns > 0, and spending shares still sum to 1 | 6,736 (5.6%) | Purchase-volume fields probably lost and coded as 0, not truly inactive customers | (a) set to missing + impute from other features, (b) keep as a real "inactive" signal. Test both: a fake segment of 5.6% could cost ARI |
| F4 | **Recency over 90 days although the customer ordered within 90 days** | `recency_hari > 90` with `frekuensi_90h > 0`; max 2,039 days | 5,319 (4.4%) | Impossible by definition | Clip to 90, or set missing + impute |
| F5 | **Conversion ratio over 1** | `rasio_konversi` up to 4.28 | 656 | Invalid value | Clip to 1 or set missing |
| F6 | **30-day spend over 90-day spend** | ratio up to 1.65 | 101 | Invalid value | Set missing + impute |
| F7 | **More reviews than orders** | `ulasan_90h > frekuensi_90h` | 136 | Invalid value | Clip, minor |
| F8 | Returns over orders (soft) | `retur_90h > frekuensi_90h` with orders > 0 | 3,289 | Could be item-level returns, so not clearly wrong | Leave, mention |
| F9 | Membership age (soft) | joined before age 17: 6,404; membership > 10 years: 415 (max 31 years) | — | Implausible tail | Log transform / winsorize |
| F10 | **Bot-like anomaly group** | Exactly 1,800 customers are extreme (robust z > 10) on sessions/week, wishlist **and** ad clicks at the same time: median 241 sessions/week (others: 5.4), session length < 1 min (others: 8), conversion ≈ 0 (others: 0.10) | 1,800 (1.5%) | Bots / scrapers: a natural `-1` group | Label `-1`, exclude before fitting clusters |
| F11 | Heavy right skew | Skew 3–9 on spend, frequency, basket, recency, sessions, wishlist, clicks, membership; log1p brings most to \|skew\| < 0.9 | all | Normal for behavior data | log1p before scaling |
| F12 | Many zeros in compositions | 61% of customers have ≥ 1 category share of exactly 0 (`porsi_pertanian` 18.6%) | 73,187 | Customer never bought that category | A log-ratio (CLR) transform needs zero replacement first; alternatives: sqrt (Hellinger) |
| F13 | Redundant pairs | `belanja_90h`–`belanja_30h` ρ = 0.97, `frekuensi_90h`–`frekuensi_30h` ρ = 0.87, and F-clean identity above | — | Same information counted twice → over-weighted in distance | Keep one of each, or turn 30-day values into a trend ratio (30d / 90d) |

## Update 17 Nov: F3 hypothesis tested and rejected

Script: `kode/clustering/02_check_zero_block.py` (tables `zero_block_smd.csv`, `zero_block_auc.csv`). Bots excluded.

Hypothesis from the audit: the zero-order block is lost data, so these customers should otherwise look like everyone else.

| Test | Result | Reading |
|---|---|---|
| Classifier, zero-order vs all others, activity columns | AUC 0.899 | Easy to tell apart → **not** lost at random |
| Same, category shares only | AUC 0.597 | They buy the same kinds of things |
| Same, n01–n15 only (sanity check) | AUC 0.499 | The test works: noise gives 0.5 |
| Largest differences (SMD) | recency +1.09, reviews −1.06, sessions −0.76, COD +0.59 | Less active, longer since last visit, more COD |
| Zero-order vs customers with 1–2 orders | AUC 0.67 | Only mildly different |
| Gradient 3+ → 1–2 → 0 orders | recency 8.5 → 25.2 → 38.5 days; sessions 5.9 → 3.4 → 2.5; COD 0.23 → 0.37 → 0.42 | Smooth trend |
| Customers per order count | 0: 6,647 · 1: 9,526 · 2: 9,520 · 3: 8,781 | No odd jump at 0 |

**Conclusion:** zero-order customers are the quiet end of the low-activity customers, not lost data. Their
zeros are real. `rata2_keranjang` is missing because it is undefined (0 spend / 0 orders), not lost.

**Side lesson:** the "contradictions" (recency ≤ 90 with no orders, returns with no orders) are probably quirks of how
the synthetic data was generated (columns drawn separately per segment), not errors. Example: recency > 90 occurs in
20% of zero-order customers but 4.7% of the others, so even the "impossible" recency values carry segment information.
Fixing them could remove signal.

## Open questions for the next part (preprocessing)

1. F3: treat the zero-order block as missing data or as a real inactive group?
2. F4–F7: clip or set missing and impute?
3. Compositions: CLR with zero replacement, or sqrt?
4. Remove the 1,800 bot-like customers before fitting, then assign them `-1`?
