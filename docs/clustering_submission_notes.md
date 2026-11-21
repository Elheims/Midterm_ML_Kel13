# Task 3: Submission files (phase 7)

Phase 7 plan (approved by member 1, 21 Nov), one step at a time with a review after each:

1. `cluster.csv` (done, see below)
2. `run_all.py` and the Task 3 README, tested in a clean clone with a new venv (done, see below)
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

## Step 2: run_all.py and the Task 3 README

Files: `kode/clustering/run_all.py`, `kode/clustering/README.md` (Indonesian), `kode/clustering/requirements.txt`.

Decisions of member 1 (21 Nov): the quick run starts from the raw data too (03, 04, 05, 10, 11, 12; no saved
table reused); Task 3 has its own requirements file (8 libraries, Python 3.11); the runner lives in
`kode/clustering/` and the group runner `kode/run_all.py` will call it once the other tasks are in; a local
commit (no push) before the clean-clone test.

The README is in `kode/clustering/README.md`, not in `kode/README.md`, because Sandy's open pull request rewrites
`kode/README.md`. When the branches are merged, `kode/README.md` gets a short Task 3 part that links to it.

Other changes in this step:

- `config.py` reads `DATA_DIR` (folder with `clustering.csv.gz`), else `data/raw`. Scripts 10, 11 and the
  figure script read the raw file through `DATA_RAW` now, so `DATA_DIR` reaches every stage.
- `.gitattributes`: `cluster.csv` is always checked out with LF. Without it, git on Windows (`core.autocrlf=true`)
  checks it out with CRLF and its MD5 no longer matches the README.
- Silhouette in 06, 07 and 08 runs with `working_memory=128` (helper `silhouette()` in `06_k_scan.py`). The first
  clean-clone run stopped in 06: 8 parallel jobs each built a full 10,000 x 10,000 distance matrix (763 MiB) and
  Windows ran out of memory. With row blocks the value is identical (checked on 10,000 customers: same float).

### Test

| Run | Where | Result |
|---|---|---|
| `--quick` | project folder, existing venv | 2.6 min; all rewritten tables byte-identical to the committed ones; same `cluster.csv` MD5 |
| full (1st) | clean clone of commit f0dec0d, new venv, `DATA_DIR` set | stopped in 06: out of memory (see above) |
| full (2nd) | clean clone of commit 73d6227, new venv, `DATA_DIR` set | 65.5 min, exit 0; 36 of 36 files byte-identical to the project folder (`cluster.csv`, 31 tables, 4 figures) |

Time per stage of the full run: 06 k-scan 33.5 min, 07 GMM 24.7 min, 08 methods 2.6 min, 04 feature tests 1.8 min,
09 stability 1.9 min, every other stage under 20 s.

Logs differ only in the byte-order mark (old logs were written by PowerShell) and in blank lines from joblib's
progress output. No log holds a local path.
