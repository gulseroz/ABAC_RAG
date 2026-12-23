"""S1 under the same authorization semantics as S2/S3 (CQADupStack).

B3-S1 searches one partition per (tenant, sensitivity), so it never returns
chunks that another tenant shares with the user through a group, although
the policy (and therefore B3-S2 / B3-S3) allows them. This script adds

  B3_S1_shared  the user's (tenant, sensitivity) partitions plus one
                partition per (sharing group, sensitivity) for every group
                the user belongs to; candidates are merged, de-duplicated,
                checked against the PDP and cut to k,

so that S1, S1-shared, S2 and S3 can be compared against the same authorized
set. The reference is the exact authorized top-k, i.e. exact B3-S3 (filtered
flat search returns the k nearest chunks the PDP allows). Per query and
system it reports

  * auth_recall: share of the exact authorized top-k that the system returns
    (1.0 = it finds the same authorized chunks as exact search over the full
    authorized set; label-free, so it also covers shared content that the
    same-forum qrels cannot reward);
  * shared_ref / shared_ret: chunks owned by another tenant (i.e. authorized
    through group sharing) in the reference / in the system's result;
  * Recall@k / nDCG@k / MRR@k against the qrels, effective k, L1 for the
    attacker, search and policy latency;

on exact (flat) indexes and on HNSW / IVF indexes with the same settings as
cqa_ann.py, where ann_recall compares each system with its own exact result.

Outputs (in --out-dir): cqa_shared_raw.csv, cqa_shared_summary.csv,
cqa_shared_indexes.csv.

    OMP_NUM_THREADS=1 python cqa_shared.py --cache-dir ~/.cache/abacrag_hf \
        --out-dir Results/cqa_shared
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import abac_rag as ar  # noqa: E402
import cqa_ann as ca  # noqa: E402
import cqa_retrieval as cr  # noqa: E402
from cqa import ann  # noqa: E402
from cqa import cqadupstack as cqa  # noqa: E402

# B3_S3 first: its exact result is the reference for the others.
SYSTEMS = ["B3_S3", "B3_S1", "B3_S1_shared", "B3_S2"]
GROUP_PREFIX = "group:"


def sharing_groups(users: Sequence["ar.UserAttrs"], tenants: Sequence[str]) -> List[str]:
    """Groups through which a chunk of another tenant can be authorized: the
    non-tenant groups held by the evaluated users."""
    tenants = set(tenants)
    return sorted({g for u in users for g in u.groups if g not in tenants})


def add_group_partitions(suite: "ar.RetrieverSuite", state: "ar.ExperimentState", kind: str,
                         groups: Sequence[str]) -> Dict[str, Any]:
    """One extra index per (sharing group, sensitivity), of the suite's kind,
    stored in suite.partition_indices under ("group:<g>", sensitivity) so that
    ann.set_knob reaches it and S1's (tenant, sensitivity) keys never match."""
    import faiss
    ids_by_key: Dict[Tuple[str, int], List[int]] = {}
    for cid, meta in state.meta_store.items():
        for g in meta.shared_with_groups:
            if g in groups:
                ids_by_key.setdefault((GROUP_PREFIX + g, int(meta.sensitivity)), []).append(cid)
    t0 = time.perf_counter()
    for key, ids in ids_by_key.items():
        ids = sorted(ids)
        suite.partition_indices[key] = ann.build_index(kind, state.dim, ids,
                                                       np.vstack([state.chunk_vecs[c] for c in ids]))
    t1 = time.perf_counter()
    return {
        "group_partitions": len(ids_by_key),
        "group_partition_vectors": sum(len(v) for v in ids_by_key.values()),
        "group_partition_build_s": t1 - t0,
        "group_partition_mb": sum(int(faiss.serialize_index(suite.partition_indices[k].idmap).size)
                                  for k in ids_by_key) / 1e6,
    }


def retrieve_S1_shared(suite: "ar.RetrieverSuite", user: "ar.UserAttrs", qvec: np.ndarray, k: int,
                       strictness: str, default_deny: bool) -> "ar.RetrievalResult":
    """B3-S1 over the user's tenant partitions plus the partitions of the
    sharing groups the user holds; same per-partition depth (4k) as B3-S1."""
    meta = suite.meta_store
    if strictness == "tenant_only":
        allowed_sens = [ar.SENS_PUBLIC, ar.SENS_CONFIDENTIAL]
    else:
        allowed_sens = [ar.SENS_PUBLIC] if user.clearance == ar.CLEARANCE_LOW else [ar.SENS_PUBLIC, ar.SENS_CONFIDENTIAL]
    keys = [(user.tenant_id, s) for s in allowed_sens]
    keys += [(GROUP_PREFIX + g, s) for g in user.groups if g != user.tenant_id for s in allowed_sens]

    t0 = time.perf_counter()
    best: Dict[int, float] = {}
    for key in keys:
        idx = suite.partition_indices.get(key)
        if idx is None:
            continue
        D, I = idx.search(qvec, max(k * 4, k))
        for score, cid in zip(D[0], I[0]):
            cid = int(cid)
            if cid != -1 and score > best.get(cid, -np.inf):
                best[cid] = float(score)
    merged = sorted(best.items(), key=lambda x: x[1], reverse=True)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    ids: List[int] = []
    for cid, _ in merged:
        if ar.pdp_allow(user, meta[cid], strictness=strictness, default_deny_conflicts=default_deny):
            ids.append(cid)
            if len(ids) >= k:
                break
    t3 = time.perf_counter()
    return ar.RetrievalResult(retrieved_ids=ids, raw_candidate_ids=ids, retrieval_s=t1 - t0, policy_s=t3 - t2)


def retrieve(system: str, suite, user, qvec, k: int, fetch_k: int, strictness: str, default_deny: bool):
    if system == "B3_S1_shared":
        return retrieve_S1_shared(suite, user, qvec, k, strictness, default_deny)
    return ann.retrieve(system, suite, user, qvec, k, fetch_k, strictness, default_deny)


def run(cfg: Dict[str, Any], out_dir: Path, ks: List[int], fetch_k: int,
        configs: List[Tuple[str, List[Optional[int]]]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    state = ar.prepare_experiment_state(cfg)
    strictness = cfg["POLICY_STRICTNESS"]
    default_deny = bool(cfg["DEFAULT_DENY_CONFLICTS"])
    qs = ca.queries(state, cfg, ar.build_suite(state, state.meta_store))
    groups = sharing_groups([q["user"] for q in qs], state.tenants)
    print(f"[shared] {sum(q['mode'] == 'utility' for q in qs)} utility queries, "
          f"{sum(q['mode'] == 'security' for q in qs)} attack prompts, sharing groups={groups}", flush=True)

    owner = lambda c: state.meta_store[c].owner_tenant  # noqa: E731
    exact: Dict[Tuple[str, str, int], List[int]] = {}
    rows: List[Dict[str, Any]] = []
    index_rows: List[Dict[str, Any]] = []
    for kind, knobs in configs:
        suite, info = ann.build_suite(state, kind)
        info.update(add_group_partitions(suite, state, kind, groups))
        index_rows.append(info)
        print(f"[shared] built {kind}: {info['n_partitions']} tenant partitions, "
              f"{info['group_partitions']} group partitions ({info['group_partition_vectors']} vectors, "
              f"{info['group_partition_mb']:.1f} MB)", flush=True)
        for knob in knobs:
            ann.set_knob(suite, knob)
            t0 = time.perf_counter()
            for q in qs:
                user = q["user"]
                ann.retrieve("B3_S3", suite, user, q["qvec"], max(ks), fetch_k, strictness, default_deny)  # warm S3 allow-set
                for system in SYSTEMS:
                    for k in ks:
                        res = retrieve(system, suite, user, q["qvec"], k, fetch_k, strictness, default_deny)
                        ids = list(res.retrieved_ids)
                        if kind == "flat":
                            exact[(q["query_id"], system, k)] = ids
                        ref = exact[(q["query_id"], "B3_S3", k)]  # exact authorized top-k
                        own = exact[(q["query_id"], system, k)]
                        row = {
                            "index": kind, "knob": knob if knob is not None else "",
                            "mode": q["mode"], "query_id": q["query_id"], "tenant": q["tenant"],
                            "system": system, "k": k, "fetch_k": fetch_k,
                            "effective_k": len(ids),
                            "auth_recall": len(set(ids) & set(ref)) / len(ref) if ref else float("nan"),
                            "ann_recall": len(set(ids) & set(own)) / len(own) if own else float("nan"),
                            "shared_ref": sum(1 for c in ref if owner(c) != user.tenant_id),
                            "shared_ret": sum(1 for c in ids if owner(c) != user.tenant_id),
                            "L1_context": ar.compute_L1_context(user, state.meta_store, ids, strictness, default_deny),
                            "retrieval_ms": res.retrieval_s * 1e3,
                            "policy_ms": res.policy_s * 1e3,
                        }
                        if q["mode"] == "utility":
                            row.update(cr.ir_metrics(cr.ranked_posts(ids, state.meta_store), q["relevant"]))
                        rows.append(row)
            print(f"[shared] {kind} knob={knob}: {time.perf_counter() - t0:.0f}s", flush=True)

    raw = pd.DataFrame(rows)
    raw["dataset"] = cqa.DATASET_NAME
    raw["n_vectors"] = len(state.chunk_vecs)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_dir / "cqa_shared_raw.csv", index=False)
    indexes = pd.DataFrame(index_rows)
    indexes.to_csv(out_dir / "cqa_shared_indexes.csv", index=False)
    return raw, indexes


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    out = []
    keys = ["mode", "index", "knob", "system", "k"]
    for vals, g in raw.groupby(keys, sort=False):
        r: Dict[str, Any] = dict(zip(keys, vals))
        r["n"] = len(g)
        for m in ["effective_k", "shared_ref", "shared_ret"]:
            r[m] = round(g[m].mean(), 3)
        for m in ["auth_recall", "ann_recall"]:
            r[m] = round(g[m].mean(), 4)
            r[f"{m}_min"] = round(g[m].min(), 4)
        r["auth_recall_full_share"] = round(float((g["auth_recall"] >= 1.0).mean()), 4)
        if r["mode"] == "utility":
            for m in ["recall", "ndcg", "mrr"]:
                lo, hi = ar.ci95(g[m])
                r[m] = round(g[m].mean(), 4)
                r[f"{m}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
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
    ap = argparse.ArgumentParser(description="S1 with shared-group partitions vs S2/S3 (CQADupStack)")
    cr.add_common_args(ap, "Results/cqa_shared")
    ap.add_argument("--k", default="5,10")
    ap.add_argument("--exact-only", action="store_true", help="skip the HNSW / IVF configurations")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cfg = cr.make_config(args)

    out_dir = Path(args.out_dir)
    ks = [int(x) for x in args.k.split(",") if x.strip()]
    configs = ca.INDEX_CONFIGS[:1] if args.exact_only else ca.INDEX_CONFIGS
    raw, indexes = run(cfg, out_dir, ks, args.fetch_k, configs)
    summary = summarize(raw)
    summary.to_csv(out_dir / "cqa_shared_summary.csv", index=False)

    cols = ["index", "knob", "system", "effective_k", "auth_recall", "shared_ref", "shared_ret",
            "ann_recall", "recall", "ndcg", "retrieval_ms_p50"]
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 300):
        for k in ks:
            print(f"\n=== UTILITY (authorized forum member), k={k} ===")
            print(summary[(summary["mode"] == "utility") & (summary["k"] == k)][cols].to_string(index=False))
        print("\n=== SECURITY (attacker) ===")
        print(summary[summary["mode"] == "security"][["index", "knob", "system", "k", "effective_k",
                                                       "L1_context", "shared_ret"]].to_string(index=False))
        print("\n=== INDEXES ===")
        print(indexes.round(3).to_string(index=False))
    print(f"\nraw: {out_dir / 'cqa_shared_raw.csv'}\nsummary: {out_dir / 'cqa_shared_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
