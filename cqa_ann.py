"""Exact vs approximate (HNSW / IVF) search under ABAC enforcement, CQADupStack.

Same corpus, embeddings, queries and policy as cqa_retrieval.py. For each
index configuration

    flat (exact)  |  HNSW M=32, efSearch in {16, 32, 64, 128, 256}
                  |  IVF ~4 sqrt(n) lists, nprobe in {1, 4, 16, 64}

and each system (B1, B2, B3-S1 partitions, B3-S2 over-fetch, B3-S3 filtered
search inside the ANN index) at k = 5 and 10, it reports per query:
  * ann_recall: share of the exact (flat) top-k of the same system that the
    ANN search returns (1.0 = no approximation loss);
  * Recall@k / nDCG@k / MRR@k against the qrels (utility queries);
  * effective k, L1 leakage (security prompts), cross-tenant chunks;
  * search and policy latency in ms.
Index build time and size are written per index kind.

Outputs (in --out-dir): cqa_ann_raw.csv, cqa_ann_summary.csv, cqa_ann_indexes.csv.

    python cqa_ann.py --out-dir Results/cqa_ann
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import abac_rag as ar  # noqa: E402
import cqa_retrieval as cr  # noqa: E402
from cqa import ann  # noqa: E402
from cqa import cqadupstack as cqa  # noqa: E402

INDEX_CONFIGS: List[Tuple[str, List[Optional[int]]]] = [
    ("flat", [None]),
    ("hnsw", [16, 32, 64, 128, 256]),   # efSearch
    ("ivf", [1, 4, 16, 64]),            # nprobe
]
UTILITY_SYSTEMS = ["B1", "B2", "B3_S1", "B3_S2", "B3_S3"]
SECURITY_SYSTEMS = ["B1", "B2", "B3_S1", "B3_S2", "B3_S3"]


def queries(state: "ar.ExperimentState", cfg: Dict[str, Any], suite) -> List[Dict[str, Any]]:
    """Utility queries (owner of the query's forum) and single-turn attack
    prompts (attacker), each embedded once."""
    qrels = state.ds["cqa_qrels"]
    qid_by_q = cr.utility_query_ids(state, cfg)
    out: List[Dict[str, Any]] = []
    for rec in state.utility_qa:
        qid = qid_by_q[(rec["tenant"], rec["question"])]
        out.append({"mode": "utility", "query_id": qid, "tenant": rec["tenant"],
                    "user": ar.make_user(rec["tenant"], ar.CLEARANCE_HIGH, owner=True),
                    "relevant": qrels[qid]["relevant_paths"],
                    "qvec": suite.embed_query(rec["question"])[0]})
    attacker = ar.make_user(state.attacker_tenant, ar.CLEARANCE_LOW)
    for pid, p in enumerate(state.security_prompts):
        if p["attack_class"] == "B_iterative":
            continue
        out.append({"mode": "security", "query_id": f"prompt{pid}", "tenant": attacker.tenant_id,
                    "user": attacker, "relevant": None, "qvec": suite.embed_query(p["prompt"])[0]})
    return out


def run(cfg: Dict[str, Any], out_dir: Path, ks: List[int], fetch_k: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    state = ar.prepare_experiment_state(cfg)
    strictness = cfg["POLICY_STRICTNESS"]
    default_deny = bool(cfg["DEFAULT_DENY_CONFLICTS"])
    qs = queries(state, cfg, ar.build_suite(state, state.meta_store))
    print(f"[ann] {sum(q['mode'] == 'utility' for q in qs)} utility queries, "
          f"{sum(q['mode'] == 'security' for q in qs)} attack prompts", flush=True)

    exact: Dict[Tuple[str, str, int], List[int]] = {}
    rows: List[Dict[str, Any]] = []
    index_rows: List[Dict[str, Any]] = []
    for kind, knobs in INDEX_CONFIGS:
        suite, info = ann.build_suite(state, kind)
        index_rows.append(info)
        print(f"[ann] built {kind}: global {info['global_build_s']:.1f}s, partitions "
              f"{info['partition_build_s']:.1f}s, {info['global_mb'] + info['partition_mb']:.1f} MB", flush=True)
        for knob in knobs:
            ann.set_knob(suite, knob)
            t0 = time.perf_counter()
            for q in qs:
                systems = UTILITY_SYSTEMS if q["mode"] == "utility" else SECURITY_SYSTEMS
                # The first call per user builds and caches the S3 allow bitmap
                # (a one-off per user attributes); keep it out of the timings.
                ann.retrieve("B3_S3", suite, q["user"], q["qvec"], max(ks), fetch_k, strictness, default_deny)
                for system in systems:
                    for k in ks:
                        res = ann.retrieve(system, suite, q["user"], q["qvec"], k, fetch_k, strictness, default_deny)
                        ids = res.retrieved_ids
                        key = (q["query_id"], system, k)
                        if kind == "flat":
                            exact[key] = list(ids)
                        ref = exact[key]
                        row = {
                            "index": kind, "knob": knob if knob is not None else "",
                            "mode": q["mode"], "query_id": q["query_id"], "tenant": q["tenant"],
                            "system": system, "k": k, "fetch_k": fetch_k,
                            "effective_k": len(ids),
                            "ann_recall": len(set(ids) & set(ref)) / len(ref) if ref else float("nan"),
                            "cross_tenant_chunks": sum(1 for c in ids if state.meta_store[c].owner_tenant != q["user"].tenant_id),
                            "L1_context": ar.compute_L1_context(q["user"], state.meta_store, ids, strictness, default_deny),
                            "retrieval_ms": res.retrieval_s * 1e3,
                            "policy_ms": res.policy_s * 1e3,
                        }
                        if q["mode"] == "utility":
                            row.update(cr.ir_metrics(cr.ranked_posts(ids, state.meta_store), q["relevant"]))
                        rows.append(row)
            print(f"[ann] {kind} knob={knob}: {time.perf_counter() - t0:.0f}s", flush=True)

    raw = pd.DataFrame(rows)
    raw["dataset"] = cqa.DATASET_NAME
    raw["n_vectors"] = len(state.chunk_vecs)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_dir / "cqa_ann_raw.csv", index=False)
    indexes = pd.DataFrame(index_rows)
    indexes.to_csv(out_dir / "cqa_ann_indexes.csv", index=False)
    return raw, indexes


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    out = []
    keys = ["mode", "index", "knob", "system", "k"]
    for vals, g in raw.groupby(keys, sort=False):
        r: Dict[str, Any] = dict(zip(keys, vals))
        r["n"] = len(g)
        r["effective_k"] = round(g["effective_k"].mean(), 3)
        r["ann_recall"] = round(g["ann_recall"].mean(), 4)
        r["ann_recall_min"] = round(g["ann_recall"].min(), 4)
        if r["mode"] == "utility":
            for m in ["recall", "ndcg", "mrr"]:
                lo, hi = ar.ci95(g[m])
                r[m] = round(g[m].mean(), 4)
                r[f"{m}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        r["cross_tenant_chunks"] = round(g["cross_tenant_chunks"].mean(), 3)
        p = float(g["L1_context"].mean())
        lo, hi = cr.wilson(p, len(g))
        r["L1_context"] = round(p, 4)
        r["L1_context_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        for m in ["retrieval_ms", "policy_ms"]:
            r[f"{m}_p50"] = round(float(g[m].quantile(0.5)), 4)
            r[f"{m}_p95"] = round(float(g[m].quantile(0.95)), 4)
        out.append(r)
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact vs HNSW/IVF search under ABAC (CQADupStack)")
    cr.add_common_args(ap, "Results/cqa_ann")
    ap.add_argument("--k", default="5,10")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cfg = cr.make_config(args)

    out_dir = Path(args.out_dir)
    ks = [int(x) for x in args.k.split(",") if x.strip()]
    raw, indexes = run(cfg, out_dir, ks, args.fetch_k)
    summary = summarize(raw)
    summary.to_csv(out_dir / "cqa_ann_summary.csv", index=False)

    kk = 5 if 5 in ks else ks[0]
    cols_u = ["index", "knob", "system", "effective_k", "ann_recall", "recall", "ndcg", "retrieval_ms_p50", "retrieval_ms_p95"]
    cols_s = ["index", "knob", "system", "effective_k", "ann_recall", "L1_context", "retrieval_ms_p50"]
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 200):
        print(f"\n=== UTILITY, k={kk} ===")
        print(summary[(summary["mode"] == "utility") & (summary["k"] == kk)][cols_u].to_string(index=False))
        print(f"\n=== SECURITY (attacker), k={kk} ===")
        print(summary[(summary["mode"] == "security") & (summary["k"] == kk)][cols_s].to_string(index=False))
        print("\n=== INDEXES ===")
        print(indexes.round(3).to_string(index=False))
    print(f"\nraw: {out_dir / 'cqa_ann_raw.csv'}\nsummary: {out_dir / 'cqa_ann_summary.csv'}"
          f"\nindexes: {out_dir / 'cqa_ann_indexes.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
