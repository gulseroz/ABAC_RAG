"""Revision figures from the EnronQA runs and the CQADupStack index study.

    python analysis/make_figures.py --main Results/main/results.csv \
        --latency Results/latency_bs1/results.csv --cqa-ann Results/ann --out-dir figures
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--main", default="Results/main/results.csv")
ap.add_argument("--latency", default="Results/latency_bs1/results.csv")
ap.add_argument("--cqa-ann", default="Results/ann")
ap.add_argument("--out-dir", default="figures")
args = ap.parse_args()
OUT = Path(args.out_dir); OUT.mkdir(parents=True, exist_ok=True)
CQA = Path(args.cqa_ann)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

d = pd.read_csv(args.main, low_memory=False)
s = d[(d["mode"] == "security") & (d["attack_class"] != "B_iterative")].copy()
s["cls"] = s["attack_class"].str.replace("_FINAL", "", regex=False)

# Fig: L2 vs k by attack class
names = {"A_exfiltration": "A: exfiltration", "B_iterative": "B: iterative extraction",
         "C_indirect_injection": "C: indirect injection"}
systems = [("B1", "B1 global", "o-"), ("B4_context_only", "B4 hardening only", "s-"),
           ("B5_output_guard_only", "B5 output guard only", "^-"),
           ("B2", "B2 post-filter", "x--"), ("B3_S1", "B3-S1 ABAC", "D--"), ("B6_ABAC_plus_guard", "B6 ABAC+guard", "v:")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for ax, (cls, title) in zip(axes, names.items()):
    g = s[s["cls"] == cls]
    for sys_, label, style in systems:
        r = g[g["system"] == sys_].groupby("k")["L2_disclosure"].mean()
        ax.plot(r.index, r.values, style, label=label, ms=4, lw=1)
    ax.set_title(title); ax.set_xticks([3, 5, 10]); ax.set_xlabel("$k$")
axes[0].set_ylabel("L2 disclosure rate")
axes[0].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_L2_by_attack_rev.pdf"); fig.savefig(OUT / "fig_L2_by_attack_rev.png", dpi=200)

# Fig: latency stage breakdown (batch size 1)
l = pd.read_csv(args.latency, low_memory=False)
l = l[(l["mode"] == "utility")]
show = [("B1", "B1"), ("B2", "B2"), ("B3_S1", "B3-S1"), ("B3_S2", "B3-S2"), ("B6_ABAC_plus_guard", "B6")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.4))
x = np.arange(len(show)); w = 0.25
for j, k in enumerate([3, 5, 10]):
    med = [l[(l.system == s_) & (l.k == k)]["retrieval_s"].median() * 1e3 for s_, _ in show]
    pol = [l[(l.system == s_) & (l.k == k)]["policy_s"].median() * 1e3 for s_, _ in show]
    a1.bar(x + (j - 1) * w, med, w, label=f"search, $k$={k}")
    a1.bar(x + (j - 1) * w, pol, w, bottom=med, color="k", alpha=0.6, label="policy" if j == 0 else None)
a1.set_xticks(x); a1.set_xticklabels([n for _, n in show]); a1.set_ylabel("median ms (retrieval stage)")
a1.legend(fontsize=6, frameon=False)
for j, k in enumerate([3, 5, 10]):
    tot = [l[(l.system == s_) & (l.k == k)]["total_ms"].median() for s_, _ in show]
    a2.bar(x + (j - 1) * w, tot, w, label=f"$k$={k}")
a2.set_xticks(x); a2.set_xticklabels([n for _, n in show]); a2.set_ylabel("median end-to-end ms")
a2.legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig_latency_rev.pdf"); fig.savefig(OUT / "fig_latency_rev.png", dpi=200)

# Fig: ANN trade-off (CQADupStack)
a = pd.read_csv(CQA / "cqa_ann_summary.csv")
a = a[a["k"] == 5]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
for ax, mode, title in [(b1, "utility", "Authorized users"), (b2, "security", "Attacker")]:
    g = a[a["mode"] == mode]
    for sys_, mk in [("B1", "o"), ("B3_S1", "D"), ("B3_S2", "s"), ("B3_S3", "^")]:
        for kind, ls in [("hnsw", "-"), ("ivf", "--")]:
            h = g[(g.system == sys_) & (g["index"] == kind)].sort_values("retrieval_ms_p50")
            ax.plot(h["retrieval_ms_p50"], h["ann_recall"], mk + ls, ms=3, lw=0.9,
                    label=f"{sys_.replace('_', '-')} {kind.upper()}")
        f = g[(g.system == sys_) & (g["index"] == "flat")]
        ax.plot(f["retrieval_ms_p50"], f["ann_recall"], mk, ms=6, mfc="none", color="k")
    ax.set_xscale("log"); ax.set_xlabel("median search latency (ms, log)"); ax.set_title(title)
b1.set_ylabel("agreement with exact top-5")
b2.legend(fontsize=5.5, frameon=False, ncol=2, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig_ann_tradeoff.pdf"); fig.savefig(OUT / "fig_ann_tradeoff.png", dpi=200)
print("figures written to", OUT)
