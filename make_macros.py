"""Write results/numbers.tex: one LaTeX macro per number quoted in the report text,
taken straight from results/q1.json and results/q2.json (no hand-typed numbers)."""
import json
q1 = json.load(open("results/q1.json")); q2 = json.load(open("results/q2.json"))
W1 = {5: "Five", 10: "Ten", 15: "Fifteen", 20: "Twenty", 25: "TwentyFive"}
W2 = {50: "Fifty", 100: "Hundred", 200: "TwoHundred", 500: "FiveHundred", 1000: "Thousand", 2000: "TwoThousand", 5000: "FiveThousand"}
L = []
def mac(name, val): L.append(f"\\newcommand{{\\{name}}}{{{val}}}")
mac("nRows", f"{q1['n']:,}".replace(",", "\\,")); mac("dCols", q1["d"]); mac("rankD", q2["rank"])
mac("nAttack", f"{q1['info']['n_attack']:,}".replace(",", "\\,")); mac("attackFrac", f"{100*q1['info']['n_attack']/q1['n']:.1f}")
a = q1["a"]; mac("QoneCostB", f"{a['cost_B']:.1f}"); mac("QoneTimeA", f"{a['time_s']:.1f}")
mac("QoneIterA", a["n_iter"]); mac("QoneBigCluster", f"{max(a['cluster_sizes']):,}".replace(",", "\\,"))
mac("QoneBigClusterPct", f"{100*max(a['cluster_sizes'])/q1['n']:.0f}")
runs = q1["runs"]
for m in W1:
    s = q1["summary"][str(m)]; w = W1[m]
    for key, nm in (("ratio_hat", "Hat"), ("ratio_plus", "Plus")):
        mac(f"Qone{nm}Mean{w}", f"{s[key]['mean']:.3f}"); mac(f"Qone{nm}Min{w}", f"{s[key]['min']:.3f}"); mac(f"Qone{nm}Max{w}", f"{s[key]['max']:.3f}")
    mac(f"QoneTime{w}", f"{s['time_total']['mean']:.2f}"); mac(f"QoneSpeed{w}", f"{a['time_s']/s['time_total']['mean']:.1f}")
    mac(f"QoneTimeE{w}", f"{s['time_E']['mean']:.2f}")
    e = q1["e"][str(m)]
    mac(f"QonePairMean{w}", f"{e['pair']['mean']:.2f}"); mac(f"QonePairSd{w}", f"{e['pair']['std']:.3f}")
    mac(f"QoneCostMean{w}", f"{e['cost']['mean']:.3f}"); mac(f"QoneCostSd{w}", f"{e['cost']['std']:.3f}")
    mac(f"QoneTheory{w}", f"{e['pair']['theory_std']:.3f}")
    mac(f"QoneSdRatio{w}", f"{e['pair']['std']/e['cost']['std']:.1f}")
sdr = [q1["e"][str(m)]["pair"]["std"] / q1["e"][str(m)]["cost"]["std"] for m in W1]
mac("QoneSdRatioMin", f"{min(sdr):.1f}"); mac("QoneSdRatioMax", f"{max(sdr):.1f}")
below = [r for r in runs if r["ratio_hat"] < 1]
mac("QoneBelowCount", len(below)); mac("QoneBelowTotal", len(runs))
for i, r in enumerate(below):
    mac(f"QoneBelow{'AB'[i]}M", r["m"]); mac(f"QoneBelow{'AB'[i]}Rep", r["rep"] + 1); mac(f"QoneBelow{'AB'[i]}Ratio", f"{r['ratio_hat']:.4f}")
mac("QoneWorstFiveRatio", f"{max(r['ratio_hat'] for r in runs if r['m']==5):.3f}")
mac("QonePlusMin", f"{min(r['ratio_plus'] for r in runs):.1f}"); mac("QonePlusMax", f"{max(r['ratio_plus'] for r in runs):.1f}")
mac("QoneMaxHatTenUp", f"{max(r['ratio_hat'] for r in runs if r['m']>=10):.3f}")
mac("QoneSpeedMin", f"{min(a['time_s']/q1['summary'][str(m)]['time_total']['mean'] for m in W1):.1f}")
mac("QoneSpeedMax", f"{max(a['time_s']/q1['summary'][str(m)]['time_total']['mean'] for m in W1):.1f}")
cm=[q1["e"][str(k)]["cost"]["mean"] for k in W1]; mac("QoneCostMeanMin", f"{min(cm):.3f}"); mac("QoneCostMeanMax", f"{max(cm):.3f}")
mac("QoneNiter", f"{q1['e_meta']['n_draws']}")
mac("QoneCostRangeFiveLo", f"{q1['e']['5']['cost']['min']:.2f}"); mac("QoneCostRangeFiveHi", f"{q1['e']['5']['cost']['max']:.2f}")
# Q2
a2 = q2["a"]; mac("QtwoLossB", f"{a2['loss_b']:.2f}"); mac("QtwoTimeB", f"{a2['time_s']:.2f}")
mac("QtwoLossZero", f"{a2['loss_zero_model']:,.0f}".replace(",", "\\,")); mac("QtwoLossPct", f"{100*a2['loss_b']/a2['loss_zero_model']:.2f}")
mac("QtwoNormB", f"{a2['norm_b']:.1f}")
for m in W2:
    s = q2["summary"][str(m)]; w = W2[m]
    mac(f"QtwoRatioMean{w}", f"{s['ratio']['mean']:.3f}"); mac(f"QtwoRatioMin{w}", f"{s['ratio']['min']:.3f}"); mac(f"QtwoRatioMax{w}", f"{s['ratio']['max']:.3f}")
    mac(f"QtwoSk{w}", f"{s['sketched_loss']['mean']:.0f}")
    mac(f"QtwoTime{w}", f"{s['time_total']['mean']:.2f}"); mac(f"QtwoSolve{w}", f"{s['time_solve']['mean']:.3f}")
    mac(f"QtwoSpeed{w}", f"{a2['time_s']/s['time_total']['mean']:.1f}")
    mac(f"QtwoC{w}", f"{(s['ratio']['mean']-1)*m:.0f}")
sp = [a2["time_s"] / q2["summary"][str(m)]["time_total"]["mean"] for m in W2]
mac("QtwoSpeedMin", f"{min(sp):.1f}"); mac("QtwoSpeedMax", f"{max(sp):.1f}")
tt = [q2["summary"][str(m)]["time_total"]["mean"] for m in W2]; mac("QtwoTimeMin", f"{min(tt):.2f}"); mac("QtwoTimeMax", f"{max(tt):.2f}")
mac("QtwoSolveMax", f"{max(q2['summary'][str(m)]['time_solve']['mean'] for m in W2):.3f}")
cs = [(q2["summary"][str(m)]["ratio"]["mean"] - 1) * m for m in (500, 1000, 2000, 5000)]
mac("QtwoCMin", f"{min(cs):.0f}"); mac("QtwoCMax", f"{max(cs):.0f}")
mac("QtwoSkBelowMaxRun", f"{max(r['sketched_loss'] for r in q2['runs'] if r['m'] < q2['rank']):.0e}".replace("e-", "\\cdot10^{-").replace("e+", "\\cdot10^{") + "}")
for m in (50, 500, 5000):
    s = q2["d"][str(m)]; w = W2[m]
    mac(f"QtwoDMean{w}", f"{s['mean']:.3f}"); mac(f"QtwoDSd{w}", f"{s['std']:.4f}"); mac(f"QtwoDTh{w}", f"{s['theory_std']:.4f}")
    mac(f"QtwoDMin{w}", f"{s['min']:.2f}"); mac(f"QtwoDMax{w}", f"{s['max']:.2f}"); mac(f"QtwoDSdSqrtM{w}", f"{s['std']*m**0.5:.2f}")
mac("QtwoVfourFrac", f"{q2['d_meta']['v4_over_v2sq']*1e4:.1f}")
e = q2["e"]; mac("QtwoLossBprime", f"{e['loss_bprime']:.2f}"); mac("QtwoRankSubset", e["rank_subset"])
for nm, k in (("Cs", "countsketch"), ("Dn", "dense")):
    mac(f"QtwoE{nm}Form", f"{e[k]['time_form_mean']:.3f}"); mac(f"QtwoE{nm}FormSd", f"{e[k]['time_form_std']:.3f}")
    mac(f"QtwoE{nm}Ratio", f"{e[k]['ratio_mean']:.3f}"); mac(f"QtwoE{nm}RatioMin", f"{e[k]['ratio_min']:.3f}"); mac(f"QtwoE{nm}RatioMax", f"{e[k]['ratio_max']:.3f}")
    mac(f"QtwoE{nm}RatioSd", f"{e[k]['ratio_std']:.3f}")
mac("QtwoEFormSpeed", f"{e['dense']['time_form_mean']/e['countsketch']['time_form_mean']:.0f}")
mac("QtwoDenseGB", f"{500*q1['n']*8/1e9:.2f}")
mac("QtwoDenseEst", f"{e['dense']['time_form_mean']*q1['n']/50000:.1f}")
hw = q1["hardware"]
for k in ("python", "numpy", "pandas", "sklearn", "cpu"): mac(f"hw{k.capitalize()}", hw[k])
open("results/numbers.tex", "w").write("\n".join(L) + "\n")
print(len(L), "macros")
