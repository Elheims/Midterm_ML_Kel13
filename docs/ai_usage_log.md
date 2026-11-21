# AI usage log (source for kontribusi.md)

Record each AI-assisted step: date, tool, what it did, and how we verified it.

| Date | Tool | Part | What the AI did | How we verified |
|---|---|---|---|---|
| 2026-11-12 | Claude Code | Setup | Created folder layout, config, venv, requirements | Reviewed files; ran import check |
| 2026-11-12 | Claude Code | Report setup | Installed Tectonic 0.17.0, created LaTeX skeleton (`laporan/`) | Compiled skeleton to PDF |
| 2026-11-12 | Claude Code | Task 3 audit | Wrote `kode/clustering/01_audit.py` and `docs/clustering_audit_notes.md` (validity, missingness, compositions, outliers, redundancy) | _member 1: rerun the script, check each number in the notes against the output_ |
| 2026-11-12 | Claude Code | Task 3 exploration | Wrote `kode/clustering/00_explore.ipynb` (viewing notebook), installed JupyterLab | Ran all cells |
| 2026-11-17 | Claude Code | Task 3 zero-block check | Wrote `02_check_zero_block.py`; result rejected the "lost data" hypothesis | _member 1: rerun, compare with notes_ |
| 2026-11-17 | Claude Code | Task 3 preprocessing | Wrote `03_preprocess.py` and `docs/clustering_preprocessing_notes.md` with the choices member 1 approved | _member 1: rerun, check rule counts and skew table_ |
| 2026-11-17 | Claude Code | Task 3 feature selection | Wrote `04_feature_tests.py`, `05_select_features.py`, `coda.py`, `docs/clustering_feature_selection_notes.md`; member 1 approved the selection and weights | Preprocessing output unchanged after refactor (checked equal); each group's weighted variance = 1.0 |
| 2026-11-18 | Claude Code | Task 3 K scan + methods | Wrote `06_k_scan.py`, `07_gmm_regcovar.py`, `08_compare_methods.py`, `docs/clustering_methods_notes.md`; member 1 approved reg_covar 0.03 and the 4 methods | All three scripts rerun end to end (exit 0); v1 logs archived |
| 2026-11-18 | Claude Code | Task 3 correction | Found the fake web-users cluster, proposed keeping only `perangkat_ios`; member 1 approved; selection and scans rerun (28 features) | Weighted variance per group = 1.0; K=6 profiles checked against v1 K=7 segments |
| 2026-11-18 | Claude Code | Task 3 stability | Wrote `09_stability.py` and `docs/clustering_stability_notes.md`; member 1 approved K-Means K=6 and the bootstrap + subsample design | Smoke test, then full run (exit 0); pass rule fixed before the run |
| 2026-11-18 | Claude Code | Task 3 anomalies | Wrote `10_anomalies.py`, `fig_anomaly_evidence.py` and `docs/clustering_anomaly_notes.md`; member 1 chose bots only as -1 | Bot rule reproduced the saved 1,800 ids (assert); figures inspected; other groups checked on raw columns |
| 2026-11-18 | Claude Code | Task 3 profiles | Wrote `11_profiles.py` and `docs/clustering_profile_notes.md`; proposed segment names and marketing actions | Check rule fixed before the run; revenue shares and return rates recomputed in a separate script and matched; two actions failed a check and member 1 chose their replacements |
| 2026-11-21 | Claude Code | Task 3 cluster.csv | Wrote `12_cluster_csv.py` and `docs/clustering_submission_notes.md`; member 1 approved the phase 7 plan | Format checks in the script; separate check of id order and bot labels; two runs byte-identical |
| 2026-11-21 | Claude Code | Task 3 run_all | Wrote `run_all.py` (full and `--quick`), `kode/clustering/README.md`, `kode/clustering/requirements.txt`, `DATA_DIR` in `config.py`, `.gitattributes` for `cluster.csv`; member 1 chose quick-from-raw, own requirements, local commit before the clone test | Quick run in the project: all tables byte-identical, same `cluster.csv` MD5; full run in a clean clone with a new venv (see submission notes) |
