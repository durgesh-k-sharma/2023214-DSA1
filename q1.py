"""Q1: JL for k-means clustering.  Run:  python q1.py   (about 3-4 minutes)."""
import json
from pathlib import Path

import common as C  # must come before numpy-heavy work (pins BLAS threads)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

OUT = Path("results"); OUT.mkdir(exist_ok=True)
K = 15
MS = [5, 10, 15, 20, 25]
REPS = 5
N_PAIRS = 10_000
N_DRAWS_E = 20


def run():
    D, y, info = C.load_data()
    n, d = D.shape
    res = dict(info=info, hardware=C.hardware_info(), n=n, d=d)
    print("n, d =", n, d)

    # ------------------------------------------------------------------ (a)
    km_seed = C.seed_int(1, 1)
    with C.Timer() as t:
        km = KMeans(n_clusters=K, n_init=5, random_state=km_seed).fit(D)
    cost_B = C.kmeans_cost(D, km.cluster_centers_)
    labels_D = km.labels_.copy()
    res["a"] = dict(cost_B=cost_B, inertia=float(km.inertia_), time_s=t.elapsed,
                    n_iter=int(km.n_iter_), cluster_sizes=np.bincount(labels_D, minlength=K).tolist(),
                    cost_partition_CD=C.partition_cost(D, labels_D, K))
    print("(a)", res["a"])

    # ---------------------------------------------------------------- (b,c,d)
    runs = []
    for m in MS:
        for r in range(REPS):
            rng = C.make_rng(1, 2, m, r)
            with C.Timer() as t_total:
                with C.Timer() as t_A:
                    A = C.gaussian_jl(rng, m, d)
                with C.Timer() as t_E:
                    E = D @ A.T
                with C.Timer() as t_km:
                    kmE = KMeans(n_clusters=K, n_init=5,
                                 random_state=C.seed_int(1, 2, m, r)).fit(E)
            Bhat = C.cluster_means(D, kmE.labels_, K)             # (b)
            cost_hat = C.kmeans_cost(D, Bhat)
            Apinv = np.linalg.pinv(A)                              # (c), d x m
            Bplus = kmE.cluster_centers_ @ Apinv.T                 # rows A^+ a
            cost_plus = C.kmeans_cost(D, Bplus)
            runs.append(dict(m=m, rep=r, cost_hat=cost_hat, ratio_hat=cost_hat / cost_B,
                             cost_plus=cost_plus, ratio_plus=cost_plus / cost_B,
                             time_total=t_total.elapsed, time_A=t_A.elapsed,
                             time_E=t_E.elapsed, time_km=t_km.elapsed,
                             n_iter=int(kmE.n_iter_)))
            print(f"m={m:2d} rep={r}  ratio_hat={cost_hat / cost_B:.4f}  "
                  f"ratio_plus={cost_plus / cost_B:.4f}  t={t_total.elapsed:.2f}s")
    res["runs"] = runs

    summ = {}
    for m in MS:
        rr = [x for x in runs if x["m"] == m]
        def st(key):
            v = np.array([x[key] for x in rr])
            return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()),
                        std=float(v.std(ddof=1)))
        summ[m] = dict(ratio_hat=st("ratio_hat"), ratio_plus=st("ratio_plus"),
                       cost_hat=st("cost_hat"), cost_plus=st("cost_plus"),
                       time_total=st("time_total"), time_km=st("time_km"),
                       time_A=st("time_A"), time_E=st("time_E"))
    res["summary"] = {str(k): v for k, v in summ.items()}

    # ------------------------------------------------------------------ (e)
    # 10^4 random pairs (i, l), i != l, D_i != D_l ; same pairs for every m.
    rng = C.make_rng(1, 3)
    I = np.empty(0, dtype=np.int64); L = np.empty(0, dtype=np.int64)
    while I.size < N_PAIRS:
        i = rng.integers(0, n, size=2 * N_PAIRS)
        l = rng.integers(0, n, size=2 * N_PAIRS)
        ok = (i != l) & ~np.all(D[i] == D[l], axis=1)
        I = np.concatenate([I, i[ok]]); L = np.concatenate([L, l[ok]])
    I, L = I[:N_PAIRS], L[:N_PAIRS]
    dist_D = ((D[I] - D[L]) ** 2).sum(1)
    assert (dist_D > 0).all()
    pair_ratios, cost_ratios = {}, {}
    cost_D_CD = C.partition_cost(D, labels_D, K)
    for m in MS:
        A = C.gaussian_jl(C.make_rng(1, 4, m), m, d)
        E = D @ A.T
        pair_ratios[m] = (((E[I] - E[L]) ** 2).sum(1) / dist_D)
        cr = []
        for j in range(N_DRAWS_E):
            A = C.gaussian_jl(C.make_rng(1, 5, m, j), m, d)
            cr.append(C.partition_cost(D @ A.T, labels_D, K) / cost_D_CD)
        cost_ratios[m] = np.array(cr)
        print(f"(e) m={m}: pair ratio mean={pair_ratios[m].mean():.3f} sd={pair_ratios[m].std():.3f}"
              f" | cost ratio mean={cost_ratios[m].mean():.4f} sd={cost_ratios[m].std(ddof=1):.4f}")
    res["e"] = {str(m): dict(
        pair=dict(mean=float(pair_ratios[m].mean()), std=float(pair_ratios[m].std(ddof=1)),
                  q1=float(np.percentile(pair_ratios[m], 25)), median=float(np.median(pair_ratios[m])),
                  q3=float(np.percentile(pair_ratios[m], 75)), min=float(pair_ratios[m].min()),
                  max=float(pair_ratios[m].max()), theory_std=float(np.sqrt(2.0 / m))),
        cost=dict(mean=float(cost_ratios[m].mean()), std=float(cost_ratios[m].std(ddof=1)),
                  min=float(cost_ratios[m].min()), max=float(cost_ratios[m].max()),
                  values=cost_ratios[m].tolist()))
        for m in MS}
    res["e_meta"] = dict(n_pairs=N_PAIRS, n_draws=N_DRAWS_E, cost_D_CD=cost_D_CD)

    json.dump(res, open(OUT / "q1.json", "w"), indent=1)
    make_figures(res, pair_ratios, cost_ratios)
    make_tables(res)
    return res


def make_figures(res, pair_ratios, cost_ratios):
    S = res["summary"]
    # (b)/(c): bar graph of mean ratio with min-max error bars
    x = np.arange(len(MS)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for off, key, lab in [(-w / 2, "ratio_hat", r"$\hat B$ (cluster means in $\mathbb{R}^d$)"),
                          (w / 2, "ratio_plus", r"$B^{+}$ (pseudo-inverse)")]:
        mean = np.array([S[str(m)][key]["mean"] for m in MS])
        lo = mean - np.array([S[str(m)][key]["min"] for m in MS])
        hi = np.array([S[str(m)][key]["max"] for m in MS]) - mean
        ax.bar(x + off, mean, w, yerr=[lo, hi], capsize=3, label=lab)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(MS); ax.set_xlabel("$m$")
    ax.set_ylabel("cost ratio to $\\mathrm{cost}(D,B)$"); ax.set_yscale("log")
    ax.set_title("Q1(b,c): cost ratio, mean with min/max over 5 runs")
    ax.legend(fontsize=8); fig.tight_layout(); C.save_fig(fig, OUT / "q1_ratio"); plt.close(fig)

    # zoom on B-hat only (linear)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    mean = np.array([S[str(m)]["ratio_hat"]["mean"] for m in MS])
    lo = mean - np.array([S[str(m)]["ratio_hat"]["min"] for m in MS])
    hi = np.array([S[str(m)]["ratio_hat"]["max"] for m in MS]) - mean
    ax.bar(x, mean, 0.55, yerr=[lo, hi], capsize=3, color="C0")
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_ylim(min(0.97, (mean - lo).min() - 0.01), (mean + hi).max() + 0.02)
    ax.set_xticks(x); ax.set_xticklabels(MS); ax.set_xlabel("$m$")
    ax.set_ylabel(r"cost$(D,\hat B)$ / cost$(D,B)$")
    ax.set_title(r"Q1(b): ratio for $\hat B$ (axis does not start at 0)")
    fig.tight_layout(); C.save_fig(fig, OUT / "q1_ratio_hat_zoom"); plt.close(fig)

    # (d) times
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    tm = np.array([S[str(m)]["time_total"]["mean"] for m in MS])
    ax.plot(MS, tm, "o-", label=r"draw $A$ + compute $E$ + $k$-means on $E$ (mean of 5)")
    ax.axhline(res["a"]["time_s"], color="r", ls="--", label=r"$k$-means on $D$ (a)")
    ax.set_xlabel("$m$"); ax.set_ylabel("wall-clock time (s)"); ax.set_ylim(bottom=0)
    ax.set_title("Q1(d): running time"); ax.legend(fontsize=8)
    fig.tight_layout(); C.save_fig(fig, OUT / "q1_time"); plt.close(fig)

    # (e) box plots, both in one figure
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    pos1 = np.arange(len(MS)) * 3.0; pos2 = pos1 + 1.0
    b1 = ax.boxplot([pair_ratios[m] for m in MS], positions=pos1, widths=0.8, patch_artist=True,
                    flierprops=dict(marker=".", markersize=2, alpha=0.3))
    b2 = ax.boxplot([cost_ratios[m] for m in MS], positions=pos2, widths=0.8, patch_artist=True,
                    flierprops=dict(marker="o", markersize=3))
    for b, c in ((b1, "C0"), (b2, "C1")):
        for p in b["boxes"]:
            p.set_facecolor(c); p.set_alpha(0.6)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(pos1 + 0.5); ax.set_xticklabels(MS); ax.set_xlabel("$m$"); ax.set_yscale("log")
    ax.set_ylabel("ratio")
    ax.legend([b1["boxes"][0], b2["boxes"][0]],
              [r"(i) $\|E_i-E_l\|^2/\|D_i-D_l\|^2$, $10^4$ pairs (one $A$)",
               r"(ii) cost$_E(\mathcal{C}_D)$/cost$_D(\mathcal{C}_D)$, 20 draws of $A$"], fontsize=8)
    ax.set_title("Q1(e): distortion of pairwise distances vs. of the clustering cost")
    fig.tight_layout(); C.save_fig(fig, OUT / "q1_boxplots"); plt.close(fig)


def make_tables(res):
    S = res["summary"]
    rows = []
    for m in MS:
        s = S[str(m)]
        rows.append(f"{m} & {s['ratio_hat']['mean']:.4f} & {s['ratio_hat']['min']:.4f} & "
                    f"{s['ratio_hat']['max']:.4f} & {s['ratio_plus']['mean']:.3f} & "
                    f"{s['ratio_plus']['min']:.3f} & {s['ratio_plus']['max']:.3f} \\\\")
    (OUT / "q1_table_bc.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for r in res["runs"]:
        rows.append(f"{r['m']} & {r['rep'] + 1} & {r['cost_hat']:.1f} & {r['ratio_hat']:.4f} & "
                    f"{r['cost_plus']:.1f} & {r['ratio_plus']:.3f} \\\\")
    (OUT / "q1_table_runs.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for m in MS:
        s = S[str(m)]
        rows.append(f"{m} & {s['time_A']['mean']:.3f} & {s['time_E']['mean']:.3f} & "
                    f"{s['time_km']['mean']:.3f} & {s['time_total']['mean']:.3f} & "
                    f"{res['a']['time_s'] / s['time_total']['mean']:.1f} \\\\")
    (OUT / "q1_table_time.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for m in MS:
        e = res["e"][str(m)]
        rows.append(f"{m} & {e['pair']['mean']:.3f} & {e['pair']['std']:.3f} & "
                    f"{e['pair']['theory_std']:.3f} & {e['pair']['q1']:.3f} & {e['pair']['q3']:.3f} & "
                    f"{e['cost']['mean']:.4f} & {e['cost']['std']:.4f} & "
                    f"{e['cost']['min']:.4f} & {e['cost']['max']:.4f} \\\\")
    (OUT / "q1_table_e.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    run()
