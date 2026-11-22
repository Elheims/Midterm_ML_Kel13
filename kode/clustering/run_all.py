"""Task 3 (clustering): rerun every stage from the lecturer's raw data, in order.

  python kode/clustering/run_all.py           full run: every table, figure and cluster.csv (about 65 minutes)
  python kode/clustering/run_all.py --quick   only the stages cluster.csv needs (about 3 minutes)

Run from any folder with the Task 3 environment (kode/clustering/requirements.txt, Python 3.11).
Raw data: env DATA_DIR = folder that holds clustering.csv.gz; default data/raw.

Each script runs in its own process, exactly as if started by hand, and its printed output goes to
kode/outputs/clustering/<name>.log. The run stops at the first stage that fails, so no later stage can
silently use an old file. The quick run still starts from the raw data: no saved table is reused.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.config import CLUSTER_CSV, DATA_RAW, OUTPUTS, ROOT  # noqa: E402

LOGS = OUTPUTS / "clustering"  # same place and names as the logs already in the repo

# (script, log name, exam part, needed for cluster.csv). Order matters: each stage reads files of earlier ones.
STAGES = [
    ("01_audit.py", "audit", "a", False),
    ("02_check_zero_block.py", "zero_block", "a", False),
    ("03_preprocess.py", "preprocess", "a", True),
    ("04_feature_tests.py", "fs_tests", "b", True),
    ("05_select_features.py", "select_features", "b", True),
    ("06_k_scan.py", "k_scan", "c, d", False),
    ("07_gmm_regcovar.py", "gmm_regcovar", "c, d", False),
    ("08_compare_methods.py", "compare_methods", "c, d", False),
    ("09_stability.py", "stability", "e", False),
    ("10_anomalies.py", "anomalies", "g", True),
    ("11_profiles.py", "profiles", "f", True),
    ("12_cluster_csv.py", "cluster_csv", "file", True),
    ("13_report_figures.py", "report_figures", "figures", False),
    ("fig_anomaly_evidence.py", "fig_anomaly", "figures", False),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="only the stages needed for cluster.csv")
    quick = ap.parse_args().quick

    raw = DATA_RAW / "clustering.csv.gz"
    if not raw.exists():
        sys.exit(f"clustering.csv.gz not found in {DATA_RAW}. Put the data in data/raw or set DATA_DIR.")

    stages = [s for s in STAGES if s[3] or not quick]
    LOGS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    print(f"Task 3 {'quick' if quick else 'full'} run: {len(stages)} stages, Python {sys.version.split()[0]}")

    t_all = time.time()
    for i, (script, name, part, _) in enumerate(stages, 1):
        log = LOGS / f"{name}.log"
        print(f"[{i:2d}/{len(stages)}] part {part:<7} {script:<26}", end=" ", flush=True)
        t = time.time()
        with open(log, "w", encoding="utf-8", newline="\n") as f:
            code = subprocess.run([sys.executable, str(HERE / script)], cwd=ROOT, env=env,
                                  stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"{time.time() - t:6.0f} s")
        if code != 0:
            tail = log.read_text(encoding="utf-8").splitlines()[-15:]
            print("\n".join(tail))
            sys.exit(f"stopped: {script} failed (exit {code}); full output in {log.relative_to(ROOT)}")

    md5 = hashlib.md5(CLUSTER_CSV.read_bytes()).hexdigest()
    print(f"done in {(time.time() - t_all) / 60:.1f} min; {CLUSTER_CSV.name} MD5 {md5}")


if __name__ == "__main__":
    main()
