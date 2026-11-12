"""Q2: JL (CountSketch) for linear regression.  Run:  python q2.py  (about 2-3 minutes)."""
import json
from pathlib import Path

import common as C  # must come before numpy-heavy work (pins BLAS threads)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results"); OUT.mkdir(exist_ok=True)
MS = [50, 100, 200, 500, 1000, 2000, 5000]
REPS = 5
MS_D = [50, 500, 5000]
N_DRAWS_D = 100
SUBSET = 50_000
M_E = 500


def run():
    D, y, info = C.load_data()
    n, d = D.shape
    res = dict(info=info, hardware=C.hardware_info(), n=n, d=d)
    rank = int(np.linalg.matrix_rank(D))
    res["rank"] = rank
    print("n, d, rank =", n, d, rank)

    # ------------------------------------------------------------------ (a)
    with C.Timer() as t:
        b = C.lstsq_solve(D, y)
    loss_b = C.loss(D, y, b)
    res["a"] = dict(loss_b=loss_b, time_s=t.elapsed, norm_b=float(np.linalg.norm(b)),
                    loss_zero_model=float(y @ y))
    print("(a)", res["a"])

    # ------------------------------------------------------------------ (b,c)
    runs = []
    for m in MS:
        for r in range(REPS):
            rng = C.make_rng(2, 2, m, r)
            with C.Timer() as t_all:
                with C.Timer() as t_sk:
                    SD, Sy = C.countsketch(rng, m, D, y)
                with C.Timer() as t_ls:
                    at = C.lstsq_solve(SD, Sy)
            loss_at = C.loss(D, y, at)
            sk_loss = float(((SD @ at - Sy) ** 2).sum())
            runs.append(dict(m=m, rep=r, loss=loss_at, ratio=loss_at / loss_b,
                             sketched_loss=sk_loss, time_total=t_all.elapsed,
                             time_sketch=t_sk.elapsed, time_solve=t_ls.elapsed))
            print(f"m={m:5d} rep={r} ratio={loss_at / loss_b:12.4f} sketched={sk_loss:12.4f} "
                  f"t={t_all.elapsed:.3f}s (sketch {t_sk.elapsed:.3f}, solve {t_ls.elapsed:.3f})")
    res["runs"] = runs
    summ = {}
    for m in MS:
        rr = [x for x in runs if x["m"] == m]
        def st(key):
            v = np.array([x[key] for x in rr])
            return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()),
                        std=float(v.std(ddof=1)))
        summ[str(m)] = {k: st(k) for k in
                        ["ratio", "loss", "sketched_loss", "time_total", "time_sketch", "time_solve"]}
    res["summary"] = summ

    # ------------------------------------------------------------------ (d)
    v = D @ b - y
    v2 = float(v @ v)
    v4 = float((v ** 4).sum())
    dres, samples = {}, {}
    for m in MS_D:
        vals = []
        for j in range(N_DRAWS_D):
            Sv = C.countsketch_vec(C.make_rng(2, 4, m, j), m, v)
            vals.append(float(Sv @ Sv) / v2)
        vals = np.array(vals)
        samples[m] = vals
        dres[str(m)] = dict(mean=float(vals.mean()), std=float(vals.std(ddof=1)),
                            min=float(vals.min()), max=float(vals.max()),
                            theory_std=float(np.sqrt(2.0 / m * (1.0 - v4 / v2 ** 2))))
        print("(d)", m, dres[str(m)])
    res["d"] = dres
    res["d_meta"] = dict(v_norm2=v2, v_l4_4=v4, v4_over_v2sq=v4 / v2 ** 2, n_draws=N_DRAWS_D)

    # ------------------------------------------------------------------ (e)
    rng = C.make_rng(2, 6)
    idx = rng.choice(n, size=SUBSET, replace=False)
    Dp, yp = D[idx], y[idx]
    bp = C.lstsq_solve(Dp, yp)
    loss_bp = C.loss(Dp, yp, bp)
    e = dict(loss_bprime=loss_bp, rank_subset=int(np.linalg.matrix_rank(Dp)))
    for name in ("countsketch", "dense"):
        tf, ts, rt = [], [], []
        for r in range(5):
            rng = C.make_rng(2, 7, 0 if name == "countsketch" else 1, r)
            with C.Timer() as t_form:
                if name == "countsketch":
                    SDp, Syp = C.countsketch(rng, M_E, Dp, yp)
                else:
                    S = rng.standard_normal((M_E, SUBSET)) / np.sqrt(M_E)
                    SDp, Syp = S @ Dp, S @ yp
            with C.Timer() as t_sol:
                at = C.lstsq_solve(SDp, Syp)
            tf.append(t_form.elapsed); ts.append(t_sol.elapsed)
            rt.append(C.loss(Dp, yp, at) / loss_bp)
            print(f"(e) {name} rep={r} form={t_form.elapsed:.3f}s solve={t_sol.elapsed:.4f}s ratio={rt[-1]:.5f}")
        e[name] = dict(time_form_mean=float(np.mean(tf)), time_form_std=float(np.std(tf, ddof=1)),
                       time_solve_mean=float(np.mean(ts)),
                       ratio_mean=float(np.mean(rt)), ratio_std=float(np.std(rt, ddof=1)),
                       ratio_min=float(np.min(rt)), ratio_max=float(np.max(rt)),
                       times_form=tf, ratios=rt)
    res["e"] = e

    json.dump(res, open(OUT / "q2.json", "w"), indent=1)
    make_figures(res, samples)
    make_tables(res)
    return res


def make_figures(res, samples):
    S = res["summary"]; rank = res["rank"]
    mean = np.array([S[str(m)]["ratio"]["mean"] for m in MS])
    lo = mean - np.array([S[str(m)]["ratio"]["min"] for m in MS])
    hi = np.array([S[str(m)]["ratio"]["max"] for m in MS]) - mean
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.errorbar(MS, mean, yerr=[lo, hi], fmt="o-", capsize=3, label="mean (bars: min / max of 5)")
    ax.axvline(rank, color="gray", ls=":", label=f"rank$(D)$ = {rank}")
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$m$"); ax.set_ylabel(r"Loss$(D,y,\tilde a)$ / Loss$(D,y,b)$")
    ax.set_title("Q2(b): loss ratio of the sketched solution"); ax.legend(fontsize=8)
    fig.tight_layout(); C.save_fig(fig, OUT / "q2_ratio"); plt.close(fig)

    sk = np.array([S[str(m)]["sketched_loss"]["mean"] for m in MS])
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(MS, np.maximum(sk, 1e-12), "o-", label=r"mean sketched loss $\|SD\tilde a-Sy\|^2$")
    ax.axhline(res["a"]["loss_b"], color="r", ls="--", label=r"Loss$(D,y,b)$ (full)")
    ax.axvline(rank, color="gray", ls=":", label=f"rank$(D)$ = {rank}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$m$"); ax.set_ylabel("loss")
    ax.set_title("Q2(b): sketched loss"); ax.legend(fontsize=8)
    fig.tight_layout(); C.save_fig(fig, OUT / "q2_sketched_loss"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    tm = np.array([S[str(m)]["time_total"]["mean"] for m in MS])
    ax.plot(MS, tm, "o-", label="sketch + solve (mean of 5)")
    ax.axhline(res["a"]["time_s"], color="r", ls="--", label="full lstsq (a)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("$m$"); ax.set_ylabel("time (s)")
    ax.set_title("Q2(c): running time"); ax.legend(fontsize=8)
    fig.tight_layout(); C.save_fig(fig, OUT / "q2_time"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, m in zip(axes, MS_D):
        ax.hist(samples[m], bins=20, color="C0", edgecolor="w")
        ax.axvline(1.0, color="k", ls="--", lw=0.8)
        ax.set_title(f"$m={m}$"); ax.set_xlabel(r"$\|Sv\|^2/\|v\|^2$")
    axes[0].set_ylabel("count (of 100)")
    fig.tight_layout(); C.save_fig(fig, OUT / "q2_hist"); plt.close(fig)


def make_tables(res):
    S = res["summary"]
    rows = []
    for m in MS:
        s = S[str(m)]
        rows.append(f"{m} & {s['loss']['mean']:.2f} & {s['ratio']['mean']:.4f} & "
                    f"{s['ratio']['min']:.4f} & {s['ratio']['max']:.4f} & "
                    f"{s['sketched_loss']['mean']:.3f} \\\\")
    (OUT / "q2_table_b.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for r in res["runs"]:
        rows.append(f"{r['m']} & {r['rep'] + 1} & {r['loss']:.2f} & {r['ratio']:.4f} & "
                    f"{r['sketched_loss']:.3f} \\\\")
    (OUT / "q2_table_runs.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for m in MS:
        s = S[str(m)]
        rows.append(f"{m} & {s['time_sketch']['mean']:.3f} & {s['time_solve']['mean']:.3f} & "
                    f"{s['time_total']['mean']:.3f} & {res['a']['time_s'] / s['time_total']['mean']:.1f} \\\\")
    (OUT / "q2_table_time.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for m in MS_D:
        s = res["d"][str(m)]
        rows.append(f"{m} & {s['mean']:.4f} & {s['std']:.4f} & {s['theory_std']:.4f} & "
                    f"{s['min']:.3f} & {s['max']:.3f} \\\\")
    (OUT / "q2_table_d.tex").write_text("\n".join(rows) + "\n")
    e = res["e"]
    rows = []
    for name, lab in (("countsketch", "CountSketch"), ("dense", "Dense Gaussian")):
        s = e[name]
        rows.append(f"{lab} & {s['time_form_mean']:.3f} & {s['time_solve_mean']:.4f} & "
                    f"{s['ratio_mean']:.5f} & {s['ratio_min']:.5f} & {s['ratio_max']:.5f} \\\\")
    (OUT / "q2_table_e.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    run()
