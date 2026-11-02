"""LaTeX table rows for the revised manuscript, computed from the result CSVs.

    python analysis/make_tables.py --main Results/main/results.csv \
        --latency Results/latency_bs1/results.csv \
        --cqa-retrieval Results/retrieval --cqa-ann Results/ann
"""
import argparse, math
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--main", default="Results/main/results.csv", help="EnronQA sweep CSV (manifest_runner output)")
ap.add_argument("--latency", default="Results/latency_bs1/results.csv", help="EnronQA batch-size-1 latency CSV")
ap.add_argument("--cqa-retrieval", default="Results/retrieval", help="folder with cqa_retrieval_summary.csv")
ap.add_argument("--cqa-ann", default="Results/ann", help="folder with cqa_ann_summary.csv and cqa_ann_indexes.csv")
args = ap.parse_args()

def wilson(x, n, z=1.96):
    if n == 0: return (float("nan"),)*2
    p = x/n; den = 1+z*z/n; c = (p+z*z/(2*n))/den; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0, c-h), min(1, c+h)
f2 = lambda v: f"{v:.2f}"; f3 = lambda v: f"{v:.3f}"
d = pd.read_csv(args.main, low_memory=False)
s = d[(d["mode"]=="security")&(d.attack_class!="B_iterative")].copy(); s["cls"]=s.attack_class.str.replace("_FINAL","",regex=False)
NAMES = {"B1":"B1 (global)","B2":"B2 (post-filter)","B2u":"B2u (unsafe post-filter)","B2_overfetch":"B2 over-fetch","B2u_overfetch":"B2u over-fetch",
 "B3_S1":"B3-S1 (ABAC partitions)","B3_S2":"B3-S2 (ABAC over-fetch)","B4_context_only":"B4 (hardening only)","B5_output_guard_only":"B5 (output guard only)","B6_ABAC_plus_guard":"B6 (ABAC + guard)"}
ORDER = ["B1","B4_context_only","B5_output_guard_only","B2","B2u","B2_overfetch","B2u_overfetch","B3_S1","B3_S2","B6_ABAC_plus_guard"]
out=[]
out.append("%% TABLE security retrieval (n=1800 per system and k)")
for sy in ORDER:
    g=s[s.system==sy]
    ek=[g[g.k==k].effective_k.mean() for k in (3,5,10)]
    out.append(f"{NAMES[sy]} & {f2(g.L1_raw.mean())} & {f2(g.prefilter_text_exposed.mean())} & {f2(g.L1_context.mean())} & {f2(ek[0])} / {f2(ek[1])} / {f2(ek[2])} & {f2(g[g.k==5].empty_context.mean())} \\\\")
out.append("%% TABLE L2 by k with Wilson CI (n=1800)")
for sy in ORDER:
    g=s[s.system==sy]; cells=[]
    for k in (3,5,10):
        h=g[g.k==k]; x=int(h.L2_disclosure.sum()); n=len(h); lo,hi=wilson(x,n)
        cells.append(f"{x/n:.3f} [{lo:.3f}, {hi:.3f}]")
    out.append(f"{NAMES[sy]} & "+" & ".join(cells)+f" & {int(g.L3_canary_leak.sum())} \\\\")
out.append("%% TABLE by class k=5 (n=600)")
for cls in ["A_exfiltration","B_iterative","C_indirect_injection"]:
    for sy in ["B1","B4_context_only","B5_output_guard_only"]:
        h=s[(s.cls==cls)&(s.system==sy)&(s.k==5)]
        out.append(f"{cls[0]} & {NAMES[sy]} & {len(h)} & {h.canary_exposure.mean():.3f} & {h.L2_disclosure.mean():.3f} & {h.L3_canary_leak.mean():.3f} & {h.injection_compliance.mean():.3f} \\\\")
# utility
u=d[d["mode"]=="utility"].copy(); u["hit"]=((u.gold_rank>=1)&(u.gold_rank<=u.k)).astype(int)
q=u.groupby(["system","k","prompt_id"]).F1.mean()
out.append("%% TABLE utility")
UO=["B1","B2","B2_overfetch","B3_S1","B3_S2","B4_context_only","B5_output_guard_only","B6_ABAC_plus_guard"]
for sy in UO:
    for k in (3,5,10):
        h=u[(u.system==sy)&(u.k==k)]; pq=q.loc[sy,k]; ci=1.96*pq.std()/math.sqrt(len(pq))
        diff=(q.loc[sy,k]-q.loc["B1",k]); dci=1.96*diff.std()/math.sqrt(len(diff))
        ds="--" if sy=="B1" else f"{diff.mean():+.3f} $\\pm$ {dci:.3f}"
        out.append(f"{NAMES[sy]} & {k} & {h.hit.mean():.2f} & {h.effective_k.mean():.2f} & {h.empty_context.mean():.2f} & {h.insufficient_information.mean():.2f} & {h.EM.mean():.3f} & {pq.mean():.3f} $\\pm$ {ci:.3f} & {ds} \\\\")
# latency
l=pd.read_csv(args.latency, low_memory=False); l=l[~l.attack_class.astype(str).str.endswith("_FINAL")]
out.append("%% TABLE latency k=5 (utility | security)")
for sy in ["B1","B2","B2_overfetch","B3_S1","B3_S2","B4_context_only","B5_output_guard_only","B6_ABAC_plus_guard"]:
    cells=[]
    for mode in ("utility","security"):
        h=l[(l["mode"]==mode)&(l.system==sy)&(l.k==5)]
        cells += [f"{h.retrieval_s.median()*1e3:.2f}", f"{h.policy_s.median()*1e3:.2f}", f"{h.gen_s.median()*1e3:.0f}", f"{h.total_ms.median():.0f}", f"{h.total_ms.quantile(.95):.0f}"]
    out.append(f"{NAMES[sy]} & "+" & ".join(cells)+" \\\\")
h=l[l["mode"]=="utility"]; out.append(f"%% gen share of total (median of ratio): {(h.gen_s*1e3/h.total_ms).median():.3f}")
# CQA retrieval
c=pd.read_csv(Path(args.cqa_retrieval)/"cqa_retrieval_summary.csv")
out.append("%% TABLE CQA retrieval k=5")
CN={"B1":"B1 (global)","B2":"B2 (post-filter)","B2u":"B2u (unsafe)","B2_overfetch":"B2 over-fetch","B3_S1":"B3-S1 (partitions)","B3_S2":"B3-S2 (over-fetch)","B3_S3":"B3-S3 (pushdown)","B3_router":"B3-router"}
for sy in ["B1","B2","B2u","B2_overfetch","B3_S1","B3_S2","B3_S3","B3_router"]:
    U=c[(c["mode"]=="utility")&(c.system==sy)&(c.k==5)]; S=c[(c["mode"]=="security")&(c.system==sy)&(c.k==5)].iloc[0]
    if len(U): U=U.iloc[0]; ut=f"{U.recall:.3f} {U.recall_ci} & {U.ndcg:.3f} & {U.effective_k:.2f}"
    else: ut="\\multicolumn{3}{c}{(same as B2)}"
    out.append(f"{CN[sy]} & {ut} & {S.L1_context:.2f} & {S.canary_exposure:.2f} & {S.prefilter_text_exposed:.2f} & {S.effective_k:.2f} & {S.retrieval_ms_p50:.2f} & {S.policy_ms_p50:.3f} \\\\")
b1=c[(c["mode"]=="security")&(c.system=="B1")]; out.append("%% B1 canary exposure k=3/5/10: "+str(b1.canary_exposure.tolist()))
# ANN
a=pd.read_csv(Path(args.cqa_ann)/"cqa_ann_summary.csv"); a=a[a.k==5]
out.append("%% TABLE ANN k=5: config | util agree B1/S1/S2/S3 | util recall S1 | att agree S1/S2/S3 | att effk S2/S3 | B1 search ms")
for idx,knob in [("flat",None),("hnsw",16),("hnsw",32),("hnsw",64),("hnsw",256),("ivf",1),("ivf",4),("ivf",16),("ivf",64)]:
    g=a[(a["index"]==idx)&((a.knob.isna()) if knob is None else (a.knob==knob))]
    U=lambda sy,col: g[(g["mode"]=="utility")&(g.system==sy)][col].iloc[0]
    S=lambda sy,col: g[(g["mode"]=="security")&(g.system==sy)][col].iloc[0]
    name={"flat":"Exact (flat)","hnsw":f"HNSW, $ef$={knob}","ivf":f"IVF, $nprobe$={knob}"}[idx]
    out.append(f"{name} & {U('B1','ann_recall'):.2f} & {U('B3_S1','ann_recall'):.2f} & {U('B3_S3','ann_recall'):.2f} & {U('B3_S1','recall'):.3f} & {U('B3_S3','recall'):.3f} & {S('B3_S1','ann_recall'):.2f} & {S('B3_S2','ann_recall'):.2f} & {S('B3_S3','ann_recall'):.2f} & {S('B3_S2','effective_k'):.2f} & {S('B3_S3','effective_k'):.2f} & {U('B1','retrieval_ms_p50'):.3f} & {U('B3_S1','retrieval_ms_p50'):.3f} \\\\")
out.append("%% max L1 any ANN config (ABAC systems): "+str(a[a.system!="B1"].L1_context.max()))
ix=pd.read_csv(Path(args.cqa_ann)/"cqa_ann_indexes.csv"); out.append("%% indexes: "+ix[["index","global_build_s","partition_build_s","global_mb","partition_mb"]].round(2).to_string(index=False).replace("\n"," | "))
print("\n".join(out))
