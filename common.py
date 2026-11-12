"""Shared helpers for CSE558 Assignment (JL for k-means and linear regression).

Everything here is deterministic given MASTER_SEED.  Import this module BEFORE
doing anything with numpy in the calling script: it pins BLAS to one thread so
that wall-clock timings are comparable.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

MASTER_SEED = 0
CAT_COLS = ["protocol_type", "service", "flag"]
LOCAL_GZ_CANDIDATES = [
    "kddcup_data_10_percent.gz",
    "/mnt/user-data/uploads/kddcup_data_10_percent.gz",
]

# Column names in file order (identical to sklearn's loader).
KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]


# ----------------------------------------------------------------------------
# seeding
# ----------------------------------------------------------------------------
def make_rng(*key):
    """Independent, reproducible generator for a named experiment.

    `key` is a tuple of ints, e.g. (question, part, m, repetition).  Distinct
    keys give statistically independent streams (SeedSequence spawn_key).
    """
    ss = np.random.SeedSequence(MASTER_SEED, spawn_key=tuple(int(k) for k in key))
    return np.random.default_rng(ss)


def seed_int(*key):
    """32-bit integer seed derived from the same scheme (for sklearn)."""
    ss = np.random.SeedSequence(MASTER_SEED, spawn_key=tuple(int(k) for k in key))
    return int(ss.generate_state(1)[0] % (2**31 - 1))


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def _load_raw():
    """Return (features DataFrame of bytes/numbers, target Series of bytes).

    Tries the assignment's own call first; if the machine has no network (and
    no sklearn cache) falls back to the locally supplied 10% gz file.
    """
    try:
        from sklearn.datasets import fetch_kddcup99
        kdd = fetch_kddcup99(subset=None, as_frame=True, download_if_missing=True)
        return kdd.data, kdd.target
    except Exception as exc:  # noqa: BLE001 - any download failure -> local file
        print(f"[common] fetch_kddcup99 failed ({type(exc).__name__}); using local gz")
    path = next((p for p in LOCAL_GZ_CANDIDATES if Path(p).exists()), None)
    if path is None:
        raise FileNotFoundError("kddcup_data_10_percent.gz not found")
    with gzip.open(path, "rt") as f:
        raw = pd.read_csv(f, header=None, names=KDD_COLUMNS + ["labels"])
    for c in CAT_COLS:
        raw[c] = raw[c].str.encode("ascii")
    return raw[KDD_COLUMNS], raw["labels"].str.encode("ascii")


def build_design_matrix(features):
    """Steps (i)-(iii) of the handout.  Returns (D float64, column names)."""
    X = features.copy()
    for c in CAT_COLS:
        X[c] = X[c].map(lambda b: b.decode() if isinstance(b, bytes) else b)
    numeric = [c for c in X.columns if c not in CAT_COLS]
    num = X[numeric].astype(float)                       # (i) other 38 -> float
    onehot = pd.get_dummies(X[CAT_COLS], dtype=float)    # (i) one-hot text cols
    M = pd.concat([num, onehot], axis=1)
    const = [c for c in M.columns if M[c].nunique() == 1]
    M = M.drop(columns=const)                            # (ii) drop constants
    lo, hi = M.min(), M.max()
    M = (M - lo) / (hi - lo)                             # (iii) min-max to [0,1]
    return M.to_numpy(dtype=np.float64), list(M.columns), const


def load_data():
    """Return D (n x d, float64), y (n, 0/1 float), info dict."""
    feats, target = _load_raw()
    D, cols, const = build_design_matrix(feats)
    y = (target != b"normal.").to_numpy(dtype=float)
    # guard: if a library version returned str labels, every row would be "attack"
    if not 0 < y.sum() < len(y):
        raise ValueError("labels are not bytes (b'normal.'); check sklearn version")
    info = dict(n=int(D.shape[0]), d=int(D.shape[1]), dropped_constant=const,
                n_attack=int(y.sum()), n_labels=int(target.nunique()))
    return D, y, info


def hardware_info():
    import sklearn
    cpu = "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return dict(python=platform.python_version(), numpy=np.__version__,
                pandas=pd.__version__, sklearn=sklearn.__version__,
                cpu=cpu, logical_cpus=os.cpu_count(),
                blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"))


class Timer:
    """Wall-clock timer (time.perf_counter)."""
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


# ----------------------------------------------------------------------------
# k-means helpers
# ----------------------------------------------------------------------------
def kmeans_cost(D, B, chunk=50_000):
    """cost(D,B) = sum_i min_{b in B} ||D_i - b||^2  (assign to nearest centre).

    Uses ||x||^2 - 2 x.b + ||b||^2 in float64, clipped at 0, chunked for memory.
    """
    B = np.asarray(B, dtype=np.float64)
    bb = (B * B).sum(1)
    total = 0.0
    for s in range(0, D.shape[0], chunk):
        X = D[s:s + chunk]
        d2 = (X * X).sum(1)[:, None] - 2.0 * X @ B.T + bb[None, :]
        total += np.maximum(d2.min(1), 0.0).sum()
    return float(total)


def cluster_means(X, labels, k):
    """Mean of the rows of X in each of the k clusters (rows of the result)."""
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, labels, X)
    counts = np.bincount(labels, minlength=k).astype(float)
    if (counts == 0).any():
        raise ValueError("empty cluster")
    return sums / counts[:, None]


def partition_cost(X, labels, k, chunk=50_000):
    """cost_X(C) = sum_j sum_{i in C_j} ||X_i - mu_j(X)||^2 for a partition."""
    mu = cluster_means(X, labels, k)
    total = 0.0
    for s in range(0, X.shape[0], chunk):
        R = X[s:s + chunk] - mu[labels[s:s + chunk]]
        total += float((R * R).sum())
    return total


# ----------------------------------------------------------------------------
# sketches
# ----------------------------------------------------------------------------
def gaussian_jl(rng, m, d):
    """A in R^{m x d}, i.i.d. N(0, 1/m)."""
    return rng.standard_normal((m, d)) / np.sqrt(m)


def countsketch(rng, m, D, y=None):
    """CountSketch of the rows of D (and y): returns (S@D, S@y or None).

    h(i) uniform in {0..m-1}, sigma(i) uniform in {-1,+1}; row i of D is added
    with sign sigma(i) to row h(i) of S@D.  S is never materialised.
    """
    n = D.shape[0]
    h = rng.integers(0, m, size=n)
    sigma = rng.choice(np.array([-1.0, 1.0]), size=n)
    SD = np.zeros((m, D.shape[1]))
    np.add.at(SD, h, sigma[:, None] * D)
    Sy = None
    if y is not None:
        Sy = np.zeros(m)
        np.add.at(Sy, h, sigma * y)
    return SD, Sy


def countsketch_vec(rng, m, v):
    """S@v for a vector v (same hashing scheme and RNG draw order)."""
    return countsketch(rng, m, v[:, None])[0][:, 0]


def lstsq_solve(A, b):
    """Least squares via numpy.linalg.lstsq (rcond=None -> eps*max(M,N))."""
    return np.linalg.lstsq(A, b, rcond=None)[0]


def loss(D, y, a):
    r = D @ a - y
    return float(r @ r)


def save_fig(fig, stem):
    """Save a figure as vector PDF (for the report) and PNG (for notebooks)."""
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=130)
