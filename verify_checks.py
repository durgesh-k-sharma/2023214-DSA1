"""Independent verification of the building blocks (code-review stage).
Each check compares against an independent computation, not a re-implementation.
Run: python verify_checks.py"""
import common as C
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import lstsq as sp_lstsq

ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL "), name, info)

rng = np.random.default_rng(1)
X = rng.random((2000, 7)); B = rng.random((4, 7))
# 1 k-means cost vs brute force
check("kmeans_cost == cdist brute force", np.isclose(C.kmeans_cost(X, B, chunk=300), (cdist(X, B, "sqeuclidean").min(1)).sum()))
# 2 cluster_means / partition_cost vs loops
lab = rng.integers(0, 4, 2000); mu = np.array([X[lab == j].mean(0) for j in range(4)])
check("cluster_means == loop", np.allclose(C.cluster_means(X, lab, 4), mu))
check("partition_cost == loop", np.isclose(C.partition_cost(X, lab, 4, chunk=300), sum(((X[lab == j] - mu[j]) ** 2).sum() for j in range(4))))
# 3 countsketch == explicit dense S built from the same draws (h then sigma)
n, m, d = 500, 20, 6
Dm = rng.random((n, d)); yv = rng.random(n)
r1 = np.random.default_rng(5); SD, Sy = C.countsketch(r1, m, Dm, yv)
r2 = np.random.default_rng(5); h = r2.integers(0, m, n); sg = r2.choice(np.array([-1.0, 1.0]), n)
S = np.zeros((m, n)); S[h, np.arange(n)] = sg
check("countsketch == explicit dense S", np.allclose(SD, S @ Dm) and np.allclose(Sy, S @ yv))
check("each column of S has one +-1", (np.abs(S).sum(0) == 1).all())
v = rng.random(n); check("countsketch_vec == S@v", np.allclose(C.countsketch_vec(np.random.default_rng(5), m, v), S @ v))
# 4 unbiasedness / variance of CountSketch norm: E=1, Var=(2/m)(1-|v|_4^4/|v|_2^4)
vals = np.array([(lambda s: s @ s)(C.countsketch_vec(np.random.default_rng(i), m, v)) / (v @ v) for i in range(20000)])
th = np.sqrt(2 / m * (1 - (v ** 4).sum() / (v @ v) ** 2))
check("CountSketch E||Sv||^2=||v||^2", abs(vals.mean() - 1) < 4 * vals.std() / np.sqrt(len(vals)), f"mean={vals.mean():.4f}")
check("CountSketch std matches theory", abs(vals.std() - th) / th < 0.05, f"{vals.std():.4f} vs {th:.4f}")
# 5 Gaussian JL: E||Ax||^2 = ||x||^2
x = rng.random(50); A = C.gaussian_jl(np.random.default_rng(2), 30, 50)
est = np.mean([np.sum((C.gaussian_jl(np.random.default_rng(i), 30, 50) @ x) ** 2) for i in range(5000)]) / (x @ x)
check("Gaussian JL unbiased", abs(est - 1) < 0.02, f"{est:.4f}")
# 6 pinv mapping: A (A^+ a) = a for full-row-rank A
Ap = np.linalg.pinv(A); a = rng.random(30)
check("A @ A^+ a == a", np.allclose(A @ (Ap @ a), a))

# 7 real data
D, y, info = C.load_data()
print(info)
check("n,d", D.shape == (494021, 116))
check("scaled to [0,1]", D.min() == 0 and D.max() == 1 and np.allclose(D.min(0), 0) and np.allclose(D.max(0), 1))
check("no constant columns", (D.max(0) > D.min(0)).all())
feats, _ = C._load_raw(); Dm, cols, const = C.build_design_matrix(feats)
for p, k in (("protocol_type_", 3), ("service_", 66), ("flag_", 11)):
    idx = [i for i, c in enumerate(cols) if c.startswith(p)]
    check(f"one-hot group {p} ({len(idx)} cols) sums to 1 per row", len(idx) == k and np.allclose(Dm[:, idx].sum(1), 1))
check("only constant columns dropped", const == ["num_outbound_cmds", "is_host_login"])
check("y matches label counts", y.sum() == 396743 and info["n_labels"] == 23)
b = C.lstsq_solve(D, y)
# D is rank deficient (113 < 116): compare with an exact SVD minimum-norm solution
U, s_, Vt = np.linalg.svd(D, full_matrices=False); kk = (s_ > s_[0] * max(D.shape) * np.finfo(float).eps).sum()
bm = Vt[:kk].T @ ((U[:, :kk].T @ y) / s_[:kk])
check("numpy lstsq == SVD min-norm solution", np.allclose(b, bm, atol=1e-6) and np.isclose(C.loss(D, y, b), C.loss(D, y, bm), rtol=1e-12), f"loss={C.loss(D,y,b):.6f}, |b|={np.linalg.norm(b):.3f}")
bs = sp_lstsq(D, y, cond=1e-10, lapack_driver="gelsd")[0]
check("scipy gelsd (cond=1e-10) agrees on loss", np.isclose(C.loss(D, y, b), C.loss(D, y, bs), rtol=1e-9))
# normal-equation optimality: D^T r ~ 0
r = D @ b - y; check("normal equations D^T r ~ 0", np.abs(D.T @ r).max() < 1e-6, f"max={np.abs(D.T@r).max():.2e}")
sv = np.linalg.svd(D, compute_uv=False); tol = sv[0] * max(D.shape) * np.finfo(float).eps
check("rank(D)=113 (SVD, same tol)", (sv > tol).sum() == 113, f"smallest kept {sv[(sv>tol)][-1]:.3e}, largest dropped {sv[sv<=tol].max():.2e}")
# k-means cost from definition equals sklearn inertia
from sklearn.cluster import KMeans
sub = D[:60000]; km = KMeans(15, n_init=2, random_state=0).fit(sub)
check("kmeans_cost(D,B) == sklearn inertia", np.isclose(C.kmeans_cost(sub, km.cluster_centers_), km.inertia_, rtol=1e-8))
check("number of distinct rows of D is 145584 (pairs need D_i != D_l)", len(np.unique(D, axis=0)) == 145584)
# B+ = projection of B-hat onto the row space of A (explains the 60-80x cost in Q1(c))
for m_, r_ in ((5, 0), (25, 1)):
    A = C.gaussian_jl(C.make_rng(1, 2, m_, r_), m_, D.shape[1]); E = D @ A.T
    kmE = KMeans(15, n_init=5, random_state=C.seed_int(1, 2, m_, r_)).fit(E)
    Bh = C.cluster_means(D, kmE.labels_, 15); Bp = kmE.cluster_centers_ @ np.linalg.pinv(A).T
    P = np.linalg.pinv(A) @ A
    rel = np.linalg.norm(Bp - Bh @ P.T) / np.linalg.norm(Bp)
    kept = (np.linalg.norm(Bp, axis=1) ** 2 / np.linalg.norm(Bh, axis=1) ** 2).mean()
    check(f"B+ == B-hat projected by A^+A (m={m_})", rel < 1e-3 and np.allclose(P @ P, P), f"rel diff {rel:.2e}, kept norm fraction {kept:.3f} vs m/d {m_/D.shape[1]:.3f}")
print("ALL PASS" if ok else "SOME FAILED")
