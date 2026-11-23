# Task 3: Feature selection (phase 2, part b)

Script: `kode/clustering/04_feature_tests.py` (log: `kode/outputs/clustering/fs_tests.log`).
Tables: `kode/outputs/clustering/tables/fs_relevance.csv`, `fs_redundancy.csv`. Bots excluded; sqrt version of shares.

## Tests

| Test | Question | Reading |
|---|---|---|
| 1. R²_outside | Can the column be predicted from columns **outside** its group? (3-fold CV, gradient boosting, 30k sample) | ≈ 0: unrelated to everything → noise |
| 1. R²_all | Can it be predicted from **all** other columns? | ≈ 1: derivable → redundant |
| 2. η² (leave group out) | Cluster (K-Means, K = 4, 6, 8, 10) without the column's group; how much of the column's variance do those clusters explain? | ≈ 0: does not differ between segments |
| 3. Spearman | Pairs with \|ρ\| ≥ 0.8 | Redundant pairs |

## Results

**Noise: R²_outside ≈ 0 (−0.006 to 0.001) and η² ≈ 0 (max ≤ 0.007).**

| Columns | Note |
|---|---|
| `n01`–`n15` (all 15) | Confirms audit finding F1 with a direct test |
| `durasi_sesi_menit`, `wishlist`, `klik_iklan_30h` | Surprise: documented columns, but noise for segments. They only mark the bots (phase 1) |
| `kota_tier`, `jumlah_alamat`, `rating_beri_rata2` | Documented, but noise |
| `tren_frek`, `tren_belanja` (new trend ratios) | No new information: the 30-day activity is a random part of the 90-day activity |
| 7 category shares: `pertanian`, `lainnya`, `otomotif`, `kesehatan`, `olahraga`, `hobi`, `buku_alat_tulis` | R²_outside ≤ 0.014, η² ≤ 0.008 |

**Redundant: R²_all ≥ 0.95, i.e. derivable from other columns.**

| Dependency | R²_all | Keep | Drop (derived) |
|---|---|---|---|
| spend = orders × basket | `belanja_90h` 1.000, `rata2_keranjang` 0.989, `frekuensi_90h` 0.999 | `frekuensi_90h`, `rata2_keranjang` | `belanja_90h` (also removes the zero gap from phase 1) |
| conversion ≈ orders ÷ sessions | `rasio_konversi` 0.998, `sesi_per_minggu` 0.953 | `frekuensi_90h`, `sesi_per_minggu` | `rasio_konversi` |
| 30-day columns from 90-day ones | `belanja_30h` 1.000, `frekuensi_30h` 1.000; ρ(belanja_30h, belanja_90h) = 0.97 | — | `belanja_30h`, `frekuensi_30h` |

Rule: keep the basic quantities (counts, amounts), drop the ones computed from them (products, ratios).

**Informative (kept): by group, mean R²_outside / η².**

| Group | Columns kept | Strongest |
|---|---|---|
| nilai | `recency_hari`, `frekuensi_90h`, `rata2_keranjang`, `item_per_pesanan` | frequency, basket, recency |
| bayar | all 4 `persen_*` | voucher 0.40, flash sale 0.34 |
| ulasan/retur | `ulasan_90h`, `retur_90h` | reviews 0.55 |
| aktivitas | `sesi_per_minggu` | 0.37 |
| profil | `umur`, `lama_member_bulan`, `perangkat_ios` | age 0.33 (η² 0.32), membership 0.24, iOS 0.12 |
| waktu | all 4 time shares | night 0.20, morning 0.12 |
| kategori | 9 shares: fashion, elektronik, makanan_minuman, ibu_bayi, voucher_digital, kecantikan, gadget_aksesoris, rumah_tangga, perabot | fashion 0.12 |

Device: only `perangkat_ios` is kept. `perangkat_android` is almost "not iOS" (ρ −0.81), and `perangkat_web`
alone is noise (R²_outside −0.003, η² 0.004).

> **Correction (18 Nov).** The first version kept all three device columns "because device is one variable".
> Phase 3b showed this was wrong: K-Means and GMM spent a whole cluster on web users (7.7%, standing out on
> `perangkat_web` only). The results of that version are archived in `kode/outputs/clustering/archive_v1_device3/`.

## Applied (17 Nov)

Script: `kode/clustering/05_select_features.py`. Table with the decision and reason for every column:
`kode/outputs/clustering/tables/fs_selection.csv`. Output: `data/processed/clustering_features_{sqrt,clr}.parquet`
(118,200 × 28, standardized, unweighted).

| Decision | Columns |
|---|---|
| Drop, noise | 15 `n*` + 6 documented columns + 2 trend ratios + `perangkat_web` = 24 |
| Drop, redundant | `belanja_90h`, `rasio_konversi`, `belanja_30h`, `frekuensi_30h`, `perangkat_android` = 5 |
| Amalgamate | 7 noise category shares → one part `porsi_lain_gabungan` (median share 0.217) |
| Keep | 27 + `porsi_lain_gabungan` = **28 features** |

**Amalgamation** (standard in compositional data analysis): summing parts into one keeps the composition summing
to 1, which CLR needs. Simply dropping them would break that.

**Group weights (option B):** each column × 1/√(n in group), so every group adds the same total variance (checked:
1.0 for all six groups in both versions).

| Group | n | Weight |
|---|---|---|
| nilai (recency, frequency, basket, items per order) | 4 | 0.500 |
| kategori (9 shares + combined rest) | 10 | 0.316 |
| waktu (4 time-of-day shares) | 4 | 0.500 |
| bayar (voucher, flash sale, paylater, COD) | 4 | 0.500 |
| keterlibatan (sessions, reviews, returns) | 3 | 0.577 |
| profil (age, membership, iOS) | 3 | 0.577 |

Phase 3 compares option B with option A (no weights) and the sqrt version with the CLR version.
