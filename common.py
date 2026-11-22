"""Shared helpers for the CSE558 JL assignment.

The experiment functions use MASTER_SEED for reproducible random streams. Import
this module before NumPy so it can limit BLAS to one thread for timing runs.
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


def make_rng(*key):
    """Return a reproducible generator for a named experiment.

    `key` is a tuple of ints, e.g. (question, part, m, repetition).  Distinct
    keys define separate streams through SeedSequence's spawn_key.
    """
    ss = np.random.SeedSequence(MASTER_SEED, spawn_key=tuple(int(k) for k in key))
    return np.random.default_rng(ss)


def seed_int(*key):
    """32-bit integer seed derived from the same scheme (for sklearn)."""
    ss = np.random.SeedSequence(MASTER_SEED, spawn_key=tuple(int(k) for k in key))
    return int(ss.generate_state(1)[0] % (2**31 - 1))


def _load_raw():
    """Return feature and target Series from sklearn or the local data file.

    Try sklearn's loader first. If it fails, read the local 10% gz file.
    """
    try:
        from sklearn.datasets import fetch_kddcup99
        kdd = fetch_kddcup99(subset=None, as_frame=True, download_if_missing=True)
        return kdd.data, kdd.target
    except Exception as exc:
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
    """Build the design matrix and return it with its column names."""
    X = features.copy()
    for c in CAT_COLS:
        X[c] = X[c].map(lambda b: b.decode() if isinstance(b, bytes) else b)
    numeric = [c for c in X.columns if c not in CAT_COLS]
    num = X[numeric].astype(float)
    onehot = pd.get_dummies(X[CAT_COLS], dtype=float)
    M = pd.concat([num, onehot], axis=1)
    const = [c for c in M.columns if M[c].nunique() == 1]
    M = M.drop(columns=const)
    lo, hi = M.min(), M.max()
    M = (M - lo) / (hi - lo)
    return M.to_numpy(dtype=np.float64), list(M.columns), const


def load_data():
    """Return the float64 design matrix, binary response, and metadata."""
    feats, target = _load_raw()
    D, cols, const = build_design_matrix(feats)
    y = (target != b"normal.").to_numpy(dtype=float)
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
    """Measure elapsed wall-clock time with time.perf_counter."""
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


def kmeans_cost(D, B, chunk=50_000):
    """Compute the sum of squared distances to the nearest centre.

    The calculation uses float64 chunks and clips small negative roundoff to 0.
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
    """Return one mean row for each of the k clusters."""
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, labels, X)
    counts = np.bincount(labels, minlength=k).astype(float)
    if (counts == 0).any():
        raise ValueError("empty cluster")
    return sums / counts[:, None]


def partition_cost(X, labels, k, chunk=50_000):
    """Return the sum of squared distances to each row's partition mean."""
    mu = cluster_means(X, labels, k)
    total = 0.0
    for s in range(0, X.shape[0], chunk):
        R = X[s:s + chunk] - mu[labels[s:s + chunk]]
        total += float((R * R).sum())
    return total


def gaussian_jl(rng, m, d):
    """A in R^{m x d}, i.i.d. N(0, 1/m)."""
    return rng.standard_normal((m, d)) / np.sqrt(m)


def countsketch(rng, m, D, y=None):
    """Apply CountSketch to D and optionally y.

    Hash each row to one of m buckets and add it with a random sign. The sketch
    matrix S is not materialized.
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
    """Apply CountSketch to vector v using the same random draw order."""
    return countsketch(rng, m, v[:, None])[0][:, 0]


def lstsq_solve(A, b):
    """Solve least squares with numpy.linalg.lstsq and rcond=None."""
    return np.linalg.lstsq(A, b, rcond=None)[0]


def loss(D, y, a):
    r = D @ a - y
    return float(r @ r)


def save_fig(fig, stem):
    """Save a figure as a PDF for the report and a PNG for the notebooks."""
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=130)
