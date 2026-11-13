"""Pustaka bantu Task 2 (klasifikasi fraud): pemuatan data, fitur, model, metrik.

Semua fungsi di sini dipakai oleh klasifikasi_fraud.ipynb. Prinsip utama:
  * fitur riwayat hanya memakai transaksi SEBELUM transaksi saat ini (tanpa informasi masa depan);
  * fitur berbasis label hanya memakai label yang sudah matang (umur >= LAG_DAYS);
  * flag_review_manual dan v15 tidak dipakai (alasan ada di bagian audit notebook).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SEED = 42
COST_REVIEW = 25_000          # biaya tinjau per transaksi yang ditandai (Rp)
LAG_DAYS = 28                 # label dianggap matang setelah 28 hari (lihat audit label)
T0 = pd.Timestamp("2025-01-01")
DAY = 86_400
BIG = 10**9                   # pengali kunci (entitas, waktu) untuk searchsorted

CAT_COLS = ["kategori_merchant", "kanal", "tipe_perangkat", "email_domain"]
LEAKY_COLS = ["flag_review_manual", "v15"]
V_COLS = [f"v{i:02d}" for i in range(1, 51)]
RAW_NUM = [
    "nominal", "jam", "hari_libur", "umur_akun_hari", "level_kyc", "umur_pengguna_tahun",
    "umur_perangkat_hari", "perangkat_baru", "jumlah_akun_per_perangkat", "ganti_password_7h",
    "gagal_login_24j", "jarak_lokasi_km", "negara_ip_beda", "kartu_tidak_hadir",
    "menit_sejak_trx_terakhir", "trx_1j", "trx_24j", "trx_7h", "nominal_24j",
    "rasio_nominal_rata2", "saldo_sebelum", "persen_saldo", "umur_merchant_hari",
    "refund_merchant_30h", "volume_merchant_30h",
] + [c for c in V_COLS if c not in LEAKY_COLS]


# --------------------------------------------------------------------------- data
def find_data_dir() -> Path:
    """Cari folder data: env DATA_DIR, lalu beberapa lokasi umum."""
    cands = []
    if os.environ.get("DATA_DIR"):
        cands.append(Path(os.environ["DATA_DIR"]))
    here = Path(__file__).resolve().parent
    cands += [here.parent / "data", here / "data", here.parent / "data_uts_ml",
              Path.home() / "Downloads" / "data_uts_ml"]
    for c in cands:
        if (c / "klasifikasi_train.csv.gz").exists():
            return c
    raise FileNotFoundError(
        "klasifikasi_train.csv.gz tidak ditemukan. Set env DATA_DIR ke folder data_uts_ml.")


def load_data(data_dir: Path | None = None) -> pd.DataFrame:
    """Gabungkan train + test (test tanpa label) dan urutkan menurut waktu."""
    data_dir = data_dir or find_data_dir()
    tr = pd.read_csv(data_dir / "klasifikasi_train.csv.gz", parse_dates=["waktu"])
    te = pd.read_csv(data_dir / "klasifikasi_test.csv.gz", parse_dates=["waktu"])
    tr["src"], te["src"] = "train", "test"
    te["is_fraud"] = np.nan
    al = pd.concat([tr, te], ignore_index=True)
    al = al.sort_values(["waktu", "id_transaksi"]).reset_index(drop=True)
    al["t_s"] = (al["waktu"] - T0).dt.total_seconds().round().astype("int64")
    for c in CAT_COLS:
        al[c] = al[c].astype("category")
    return al


# ------------------------------------------------------------------ history features
def _count_window(ent: np.ndarray, t: np.ndarray, window_s: int) -> np.ndarray:
    """Jumlah transaksi entitas yang sama pada [t-window, t) (tidak termasuk dirinya)."""
    order = np.lexsort((t, ent))
    key = ent[order] * BIG + t[order]
    hi = np.searchsorted(key, ent * BIG + t, side="left")
    lo = np.searchsorted(key, ent * BIG + t - window_s, side="left")
    return np.maximum(hi - lo, 0)


def _window_sum(ent: np.ndarray, t: np.ndarray, x: np.ndarray, window_s: int):
    """Jumlah nilai x dan banyaknya baris entitas yang sama pada [t-window, t) (tanpa dirinya)."""
    order = np.lexsort((t, ent))
    key = ent[order] * BIG + t[order]
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(np.asarray(x, float)[order]))]
    hi = np.searchsorted(key, ent * BIG + t, side="left")
    lo = np.searchsorted(key, ent * BIG + t - window_s, side="left")
    hi = np.maximum(hi, lo)
    return cs[hi] - cs[lo], (hi - lo).astype(float)


W_USER_DAYS = 90      # jendela riwayat pengguna (jarang bertransaksi)
W_MERCH_DAYS = 30     # jendela riwayat merchant
GAP_CAP_MENIT = 30 * 24 * 60


def build_base_features(al: pd.DataFrame) -> pd.DataFrame:
    """Fitur tanpa label. Semua fitur riwayat hanya memakai baris sebelumnya.

    Fitur riwayat memakai JENDELA WAKTU TETAP (bukan akumulasi sejak awal log). Fitur akumulatif
    (mis. jumlah transaksi merchant sejak 1 Jan) otomatis tumbuh mengikuti waktu sehingga menjadi
    proxy waktu dan bergeser pada data uji (terdeteksi lewat adversarial validation).
    """
    d = al[RAW_NUM + CAT_COLS].copy()
    t = al["t_s"].to_numpy()
    # selang antar-transaksi terkena sensor di awal log; potong agar stabil terhadap waktu
    d["menit_sejak_trx_terakhir"] = d["menit_sejak_trx_terakhir"].clip(upper=GAP_CAP_MENIT)

    # --- fitur turunan transaksi
    ln = np.log1p(al["nominal"]).to_numpy()
    d["log_nominal"] = ln
    d["nominal_per_saldo"] = al["nominal"] / (al["saldo_sebelum"] + 1.0)
    d["jam_sin"] = np.sin(2 * np.pi * al["jam"] / 24)
    d["jam_cos"] = np.cos(2 * np.pi * al["jam"] / 24)
    d["hari_minggu"] = al["waktu"].dt.dayofweek
    d["malam"] = (al["jam"] <= 5).astype(int)
    d["akun_baru"] = (al["umur_akun_hari"] < 7).astype(int)
    d["sinyal_akun"] = al["ganti_password_7h"] + al["gagal_login_24j"] + al["negara_ip_beda"]

    # --- riwayat pengguna (jendela 90 hari, hanya sebelum transaksi ini)
    u_code = al["id_pengguna"].astype("category").cat.codes.to_numpy().astype(np.int64)
    wu = W_USER_DAYS * DAY
    s_ln, n_u = _window_sum(u_code, t, ln, wu)
    d["u_trx_90h"] = n_u
    d["u_mean_lognom_90h"] = np.where(n_u > 0, s_ln / np.maximum(n_u, 1), np.nan)
    d["lognom_vs_user"] = ln - d["u_mean_lognom_90h"]
    d["u_trx_30h"] = _count_window(u_code, t, 30 * DAY)
    gu = al.groupby("id_pengguna", sort=False)
    for c, nm in (("kanal", "kanal_beda"), ("tipe_perangkat", "perangkat_beda")):
        prev = gu[c].shift(1)
        d[nm] = np.where(prev.isna(), np.nan, (prev.astype(object) != al[c].astype(object)).astype(float))
    m_code = al["id_merchant"].astype("category").cat.codes.to_numpy().astype(np.int64)
    um_code = u_code * 10_000 + m_code
    d["um_trx_90h"] = _count_window(um_code, t, wu)        # kunjungan pengguna ke merchant ini
    d["merchant_baru_bagi_user"] = (d["um_trx_90h"] == 0).astype(int)

    # --- riwayat merchant (jendela 30 hari, hanya sebelum transaksi ini)
    wm = W_MERCH_DAYS * DAY
    s_ln, n_m = _window_sum(m_code, t, ln, wm)
    d["m_trx_30h"] = n_m
    d["m_mean_lognom_30h"] = np.where(n_m > 0, s_ln / np.maximum(n_m, 1), np.nan)
    d["lognom_vs_merchant"] = ln - d["m_mean_lognom_30h"]
    flags = {
        "m_share_user_baru": (n_u == 0).astype(float),         # pengguna tanpa transaksi 90 hari terakhir
        "m_share_perangkat_baru": al["perangkat_baru"].to_numpy(float),
        "m_share_cnp": al["kartu_tidak_hadir"].to_numpy(float),
        "m_share_malam": d["malam"].to_numpy(float),
    }
    for nm, x in flags.items():
        sx, _ = _window_sum(m_code, t, x, wm)
        d[nm] = np.where(n_m > 0, sx / np.maximum(n_m, 1), np.nan)
    d["m_trx_24j"] = _count_window(m_code, t, DAY)
    d["m_trx_1j"] = _count_window(m_code, t, 3600)
    # jendela 30 hari belum penuh pada 30 hari pertama log -> tidak terdefinisi (NaN), bukan "sepi"
    incomplete = t < wm
    for c in ["m_trx_30h", "m_mean_lognom_30h", "lognom_vs_merchant", *flags]:
        d.loc[incomplete, c] = np.nan
    return d


# ------------------------------------------------------------ label-based (lagged) features
def _lagged_counts(codes, t, known, y, lag_s):
    """Untuk tiap baris: jumlah baris entitas sama dengan label diketahui & t_j <= t_i - lag,
    dan jumlah fraud di antaranya."""
    ck, tk, yk = codes[known], t[known], y[known]
    order = np.lexsort((tk, ck))
    key = ck[order] * BIG + tk[order]
    cum_f = np.r_[0.0, np.cumsum(yk[order])]
    hi = np.searchsorted(key, codes * BIG + t - lag_s, side="right")
    lo = np.searchsorted(key, codes * BIG, side="left")
    hi = np.maximum(hi, lo)
    return (hi - lo).astype(float), cum_f[hi] - cum_f[lo]


def build_lag_features(al: pd.DataFrame, known_cut: pd.Timestamp, lag_days: int = LAG_DAYS,
                       smooth: float = 100.0) -> pd.DataFrame:
    """Tingkat fraud historis merchant/pengguna yang HANYA memakai label matang:
    label transaksi j dipakai untuk baris i jika t_j <= t_i - lag dan waktu_j < known_cut
    (known_cut = batas data berlabel yang tersedia saat model dilatih)."""
    t = al["t_s"].to_numpy()
    known = ((al["src"] == "train") & (al["waktu"] < known_cut)).to_numpy()
    y = al["is_fraud"].fillna(0).to_numpy()
    p0 = y[known].mean()
    out = {}
    for pre, col in (("m", "id_merchant"), ("u", "id_pengguna")):
        codes = al[col].astype("category").cat.codes.to_numpy().astype(np.int64)
        n, f = _lagged_counts(codes, t, known, y, lag_days * DAY)
        out[f"{pre}_n_lag"] = n
        out[f"{pre}_fraud_lag"] = f
        out[f"{pre}_rate_lag"] = (f + smooth * p0) / (n + smooth)
    # tingkat per (kategori x kanal) -- dasar yang stabil untuk merchant yang jarang muncul
    ck = (al["kategori_merchant"].cat.codes.astype(np.int64) * 10 + al["kanal"].cat.codes.astype(np.int64)).to_numpy()
    n, f = _lagged_counts(ck, t, known, y, lag_days * DAY)
    out["kk_rate_lag"] = (f + smooth * p0) / (n + smooth)
    return pd.DataFrame(out, index=al.index)


# ------------------------------------------------------------------ validation folds
FOLDS = {"F1": ("2025-04-01", "2025-06-01"), "F2": ("2025-06-01", "2025-08-01")}


def make_fold(al: pd.DataFrame, T: str, end: str, lag_days: int = LAG_DAYS):
    """Skema validasi 'maju' dengan embargo label.

    Model dilatih pada transaksi sebelum T - lag (label yang pada saat T sudah matang),
    lalu diuji pada transaksi [T, end). Label di jendela embargo [T-lag, T) tidak dipakai
    sebagai label latih maupun sebagai fitur berbasis label, persis seperti kondisi data
    uji (data ditarik 31 Agt, uji mulai 1 Sep, label 28 hari terakhir belum lengkap).
    """
    T, end = pd.Timestamp(T), pd.Timestamp(end)
    cut = T - pd.Timedelta(days=lag_days)
    is_tr = (al["src"] == "train").to_numpy()
    tri = is_tr & (al["waktu"] < cut).to_numpy()
    vai = is_tr & ((al["waktu"] >= T) & (al["waktu"] < end)).to_numpy()
    return dict(T=T, end=end, cut=cut, tri=tri, vai=vai)


# -------------------------------------------------------------------------- metrics
def pr_auc(y, p) -> float:
    return float(average_precision_score(y, p))


def total_cost(y, nominal, flag) -> float:
    """cost = sum(nominal fraud yang lolos) + 25000 x jumlah transaksi ditandai."""
    y, nominal, flag = np.asarray(y), np.asarray(nominal, float), np.asarray(flag).astype(bool)
    return float(nominal[(y == 1) & ~flag].sum() + COST_REVIEW * flag.sum())


def oracle_cost(y, nominal, score) -> tuple[float, int]:
    """Biaya minimum jika kita boleh memilih ambang terbaik pada ranking score x nominal
    (batas atas optimistis, dipakai hanya untuk membandingkan metode secara adil)."""
    y, nominal = np.asarray(y), np.asarray(nominal, float)
    order = np.argsort(-(np.asarray(score) * nominal), kind="mergesort")
    fraud_nom = np.where(y[order] == 1, nominal[order], 0.0)
    k = np.arange(len(y) + 1)
    cost = (fraud_nom.sum() - np.r_[0.0, np.cumsum(fraud_nom)]) + COST_REVIEW * k
    i = int(np.argmin(cost))
    return float(cost[i]), i


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error dengan bin berisi jumlah sama (kuantil)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def logloss(y, p, eps: float = 1e-9) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


# ----------------------------------------------------------------------------- models
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                  max_bin=127, n_jobs=-1, verbose=-1)


def _time_weights(t_s: np.ndarray, half_life_days: float | None) -> np.ndarray | None:
    if not half_life_days:
        return None
    age_days = (t_s.max() - t_s) / DAY
    return 0.5 ** (age_days / half_life_days)


def fit_predict(Xtr, ytr, t_tr, X_list, method="plain", half_life=None, seed=SEED,
                model="lgb", params=None):
    """Latih satu model dan kembalikan prediksi untuk tiap X di X_list.

    method: plain | cw_sqrt | cw_full | under10 | over10   (penanganan imbalance)
    half_life: setengah-umur bobot waktu (hari) atau None
    model: lgb | xgb
    """
    import lightgbm as lgb
    import xgboost as xgb

    Xtr = Xtr.reset_index(drop=True)
    ytr = np.asarray(ytr, float)
    t_tr = np.asarray(t_tr)
    w = _time_weights(t_tr, half_life)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
    spw = 1.0
    if method == "cw_sqrt":
        spw = float(np.sqrt(len(neg) / max(len(pos), 1)))
    elif method == "cw_full":
        spw = float(len(neg) / max(len(pos), 1))
    if method == "under10":
        keep = np.sort(np.r_[pos, rng.choice(neg, size=int(0.10 * len(neg)), replace=False)])
    elif method == "over10":
        keep = np.sort(np.r_[neg, np.repeat(pos, 10)])
    else:
        keep = np.arange(len(ytr))
    Xk, yk = Xtr.iloc[keep], ytr[keep]
    wk = np.ones(len(keep)) if w is None else w[keep]
    if spw != 1.0:
        wk = wk * np.where(yk == 1, spw, 1.0)
    if method == "over10":      # duplikat positif: jitter kecil agar tidak identik persis
        pass

    if model == "lgb":
        p = {**LGB_PARAMS, **(params or {}), "random_state": seed}
        m = lgb.LGBMClassifier(**p).fit(Xk, yk, sample_weight=wk)
        return [m.predict_proba(X)[:, 1] for X in X_list], m
    if model == "xgb":
        p = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                 colsample_bytree=0.6, min_child_weight=5, reg_lambda=5.0, tree_method="hist",
                 enable_categorical=True, max_bin=127, n_jobs=-1, random_state=seed)
        p.update(params or {})
        m = xgb.XGBClassifier(**p).fit(Xk, yk, sample_weight=wk)
        return [m.predict_proba(X)[:, 1] for X in X_list], m
    raise ValueError(model)


def fit_logreg(Xtr, ytr, X_list, seed=SEED):
    """Baseline sederhana: regresi logistik dengan imputasi, standardisasi, dan one-hot."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cats = [c for c in CAT_COLS if c in Xtr.columns]
    nums = [c for c in Xtr.columns if c not in cats]
    skew = [c for c in nums if Xtr[c].min() >= 0 and Xtr[c].max() > 1000]  # variabel miring -> log
    def prep(X):
        X = X.copy()
        for c in skew:
            X[c] = np.log1p(X[c])
        for c in cats:
            X[c] = X[c].astype(str)
        return X
    pre = ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median", add_indicator=True)),
                        ("s", StandardScaler())]), nums),
        ("c", OneHotEncoder(handle_unknown="ignore"), cats)])
    clf = Pipeline([("pre", pre), ("lr", LogisticRegression(C=0.1, max_iter=200, random_state=seed))])
    clf.fit(prep(Xtr), np.asarray(ytr, int))
    return [clf.predict_proba(prep(X))[:, 1] for X in X_list], clf
