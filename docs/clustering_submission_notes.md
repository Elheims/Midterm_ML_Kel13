# Task 3: Submission files (phase 7)

Phase 7 plan (approved by member 1, 21 Nov), one step at a time with a review after each:

1. `cluster.csv` (done, see below)
2. `run_all.py` and the Task 3 part of `kode/README.md`, tested in a clean clone with a new venv
3. Report figures in Indonesian (the four anomaly figures are redone)
4. Task 3 section of the report in LaTeX, about 6 of 18 pages, drafted part by part (a to g) and reviewed by member 1
5. `kontribusi.md`: Task 3 row and the AI statement

Agreed rules: Task 3 keeps Python 3.11 and its own pinned versions; scripts also read `DATA_DIR` like the
classification code; no pull request to the group repo until member 1 asks (planned around 22-23 Nov).

## Step 1: cluster.csv

Script: `kode/clustering/12_cluster_csv.py` (log `outputs/clustering/cluster_csv.log`). Output: `cluster.csv` at the repo root.

| Cluster | Segment | Customers | Share |
|---|---|---|---|
| -1 | Anomaly (bots) | 1,800 | 1.50% |
| 0 | Pelanggan Dorman | 23,740 | 19.78% |
| 1 | Loyal Aktif | 26,976 | 22.48% |
| 2 | Premium | 16,593 | 13.83% |
| 3 | Pelanggan Baru Penjelajah | 11,187 | 9.32% |
| 4 | Paylater Sering Retur | 11,670 | 9.72% |
| 5 | Pemburu Promo | 28,034 | 23.36% |

Shares here are of all 120,000 customers; the profile notes use the 118,200 non-bots.

Checks in the script (it stops if one fails):

- Columns exactly `id_pelanggan, cluster`; 120,000 rows; unique ids; no empty value; integer labels.
- Clustered customers and bots never overlap and together cover every raw id.
- Exactly 1,800 labels are -1.
- Segment sizes equal those in `profile_segments.csv` (phase 6).
- The file read back equals what was written.

Checked separately: rows follow the raw file order; every bot is -1 and no other customer is; LF line endings.
Two runs give byte-identical files (MD5 `02dadaa8c1d141b631796d2c9148c81a`).
