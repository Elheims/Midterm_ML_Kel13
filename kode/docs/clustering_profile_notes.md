# Task 3: Segment profiles and marketing actions (phase 6, part f)

Script: `kode/clustering/11_profiles.py` (log `kode/outputs/clustering/profiles.log`).
Tables: `kode/outputs/clustering/tables/profile_segments.csv`, `profile_categories.csv`, `profile_checks.csv`, `profile_actions.csv`.

Report language: Indonesian (matches the classification work in the team repo), so segment names are in Indonesian.

**Status: final. Member 1 replaced two actions on 18 Nov (see "Replaced actions").**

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

Loyal Aktif and Premium are 36.9% of customers and 78.5% of revenue (exact sums; the 36.8% and 78.6% written here first were sums of rounded shares). Capping spending at p99.5 gives 77.9%, so a few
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
| Pelanggan Dorman | Penawaran win-back terbatas waktu untuk order COD, tanpa syarat voucher | 2 of 2 |
| Paylater Sering Retur | Konfirmasi pesanan dan info kebijakan retur saat checkout paylater | 3 of 3 (one exploratory) |

The two replaced actions were chosen after their first versions failed, so their passed checks are weaker evidence than
the checks of the other four actions.

## Replaced actions (decision of member 1, 18 Nov)

| Segment | First action | Why it was replaced | Final action | Evidence for the final action |
|---|---|---|---|---|
| Paylater Sering Retur | Panduan ukuran fashion sebelum checkout | Fashion share vs returns per order inside the segment: Spearman -0.011; return rate by fashion quartile 32.1%, 31.5%, 31.6%, 31.8% | Konfirmasi pesanan dan info kebijakan retur saat checkout paylater | Paylater orders 77.8% vs 25.6%; paylater share vs returns per order inside the segment: Spearman 0.215 (exploratory) |
| Pelanggan Dorman | Voucher win-back yang bisa dipakai dengan COD | Voucher orders 44.5% vs 51.2% (ratio 0.87, limit 0.90) | Penawaran win-back terbatas waktu untuk order COD, tanpa syarat voucher | COD orders 46.1% vs 30.1% (ratio 1.53); 54.1% without an order in 30 days |

The paylater correlation was examined after the first check failed, so the report must call it exploratory. The success
measure of the paylater action also counts completed orders, because an extra step at checkout can make customers cancel.
The form of the COD offer (for example free shipping) is a business choice: the data hold no shipping costs.

## Limits to state in the report

- The actions are proposals from data patterns. No experiment was run, so the report must not claim that they work.
- The data hold no information on new products, so the interest of Premium customers in early access is not tested.
- The return rates of Pelanggan Dorman (25.5%) and Pelanggan Baru Penjelajah (20.1%) rest on few orders per customer.
- Correlations inside a segment show association only, not cause.
- The data count returns per customer, not which item was returned or why.
