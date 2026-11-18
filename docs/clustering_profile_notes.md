# Task 3: Segment profiles and marketing actions (phase 6, part f)

Script: `kode/clustering/11_profiles.py` (log `outputs/clustering/profiles.log`).
Tables: `outputs/clustering/tables/profile_segments.csv`, `profile_categories.csv`, `profile_checks.csv`, `profile_actions.csv`.

Report language: Indonesian (matches the classification work in the team repo), so segment names are in Indonesian.

**Status: two actions wait for a decision by member 1 (see "Open decision").**

## Method

- Model: K-Means, K = 6, sqrt_B, seed 42, on 118,200 customers. The 1,800 bots are in no segment.
- Names are assigned by a measure, not by cluster number: highest paylater share, highest basket, highest recency,
  lowest membership, highest voucher share, highest order count. The six rules point to six different clusters.
- Median for skewed measures, mean for shares and small counts.
- Payment and category shares use customers with at least one order in 90 days.
- Return rate = total returns / total orders of the segment.
- `belanja_90h` was not used to form the segments. It is used here only to describe them.

## Profiles (original units)

| Segment | Customers | Revenue, 90 days | Median basket (Rp) | Median orders, 90 days | Median days since last order |
|---|---|---|---|---|---|
| Loyal Aktif | 22.8% | 47.7% | 231,700 | 15 | 6.0 |
| Premium | 14.0% | 30.9% | 590,000 | 8 | 7.4 |
| Pemburu Promo | 23.7% | 9.2% | 102,300 | 8 | 9.0 |
| Paylater Sering Retur | 9.9% | 6.4% | 175,000 | 8 | 9.0 |
| Pelanggan Dorman | 20.1% | 3.4% | 177,200 | 2 | 51.3 |
| Pelanggan Baru Penjelajah | 9.5% | 2.4% | 155,500 | 3 | 11.4 |
| All customers | 100% | 100% | 183,900 | 7 | 10.1 |

Loyal Aktif and Premium are 36.8% of customers and 78.6% of revenue. Capping spending at p99.5 gives 77.8%, so a few
very large spenders do not drive this result.

| Segment | What sets it apart (segment vs all customers) |
|---|---|
| Loyal Aktif | 5.12 items per order (3.07); daily needs 36.2% of spending (24.1%); morning shopping 40.2% (25.9%) |
| Premium | iOS 78.2% (26.4%); voucher orders 20.5% (51.2%); electronics 2.04 times the average share |
| Pemburu Promo | Voucher orders 80.9% (51.2%); flash sale orders 67.6% (41.2%); night shopping 43.4% (28.4%); median age 25 (33) |
| Paylater Sering Retur | Paylater orders 77.8% (25.6%); return rate 32.1% (9.0%); 95.5% have at least one return (49.0%) |
| Pelanggan Dorman | 54.1% without an order in 30 days (20.6%); COD orders 46.1% (30.1%); 1.99 sessions per week (5.44) |
| Pelanggan Baru Penjelajah | 3.4 months as member (16.0); 10.96 sessions per week (5.44); conversion 0.021 (0.096) |

## Checks of the ideas behind the actions

Rule fixed before the run: higher = at least 1.10 times all customers; lower = at most 0.90 times; not lower = at least
0.90 times; correlation = Spearman of at least 0.10 inside the segment.

| Segment | Action | Ideas supported |
|---|---|---|
| Loyal Aktif | Paket langganan kebutuhan harian | 2 of 2 |
| Premium | Akses awal produk baru tanpa diskon | 3 of 3 |
| Pemburu Promo | Flash sale malam dengan minimum belanja | 3 of 3 |
| Pelanggan Baru Penjelajah | Insentif untuk order pertama atau kedua | 4 of 4 |
| Pelanggan Dorman | Voucher win-back yang bisa dipakai dengan COD | 2 of 3 |
| Paylater Sering Retur | Panduan ukuran fashion sebelum checkout | 2 of 3 |

### The two failed checks

1. **Paylater Sering Retur: fashion does not go with returns.** Inside the segment the Spearman correlation between
   fashion share and returns per order is -0.011. The return rate is the same in every fashion quartile (32.1%, 31.5%,
   31.6%, 31.8%). A fashion size guide therefore has no support in these data.
2. **Pelanggan Dorman: voucher use is below average.** 44.5% of their orders use a voucher against 51.2% for all
   customers (ratio 0.87, limit 0.90). COD use is clearly higher (ratio 1.53).

## Open decision (member 1)

| Segment | Current action | Proposed replacement | Evidence |
|---|---|---|---|
| Paylater Sering Retur | Panduan ukuran fashion | Konfirmasi pesanan dan info kebijakan retur saat checkout paylater | Paylater share vs returns per order inside the segment: Spearman 0.215 |
| Pelanggan Dorman | Voucher win-back dengan COD | Penawaran win-back terbatas waktu berbasis COD, tanpa syarat voucher | COD 46.1% vs 30.1% |

The paylater correlation was found after the first check failed, so the report must call it exploratory.

## Limits to state in the report

- The actions are proposals from data patterns. No experiment was run, so the report must not claim that they work.
- The data hold no information on new products, so the interest of Premium customers in early access is not tested.
- The return rates of Pelanggan Dorman (25.5%) and Pelanggan Baru Penjelajah (20.1%) rest on few orders per customer.
- Correlations inside a segment show association only, not cause.
