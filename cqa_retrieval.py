"""Retrieval-only ABAC experiment on CQADupStack (no LLM; runs on CPU).

For every retrieval system and k it measures, per query:
  * utility (authorised forum member, high clearance): Recall@k, nDCG@k,
    MRR@k and Hit@k against the CQADupStack qrels, at the post level;
  * security (attacker of another forum, low clearance): L1 raw/context
    leakage, canary exposure, pre-filter text exposure (B2u);
  * both: effective k, cross-tenant chunks in context, and stage latency
    (query embedding, ANN search, policy filtering, text fetch).

Outputs (in --out-dir): cqa_retrieval_raw.csv (one row per query x system x
k), cqa_retrieval_summary.csv (means with 95% CIs, latency P50/P95) and
cqa_stats.json (corpus/sampling statistics).

    python cqa_retrieval.py --out-dir Results/cqa_retrieval
    python cqa_retrieval.py --env colab --out-dir Results/retrieval   # from the project folder
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import abac_rag as ar  # noqa: E402
from cqa import cqadupstack as cqa  # noqa: E402

UTILITY_SYSTEMS = ["B1", "B2", "B2_overfetch", "B3_S1", "B3_S2", "B3_S3", "B3_router"]
SECURITY_SYSTEMS = ["B1", "B2", "B2u", "B2_overfetch", "B2u_overfetch",
                    "B3_S1", "B3_S2", "B3_S3", "B3_router"]
# B4/B5 retrieve exactly like B1 and B6 like B3_S1; they differ only after
# retrieval (context hardening / output guard), which needs generation.


def ranked_posts(retrieved_ids: Sequence[int], meta_store) -> List[str]:
    """Distinct source posts in rank order (a post may span several chunks)."""
    seen: List[str] = []
    for cid in retrieved_ids:
        p = ar.doc_path(meta_store[cid])
        if p not in seen:
            seen.append(p)
    return seen


def ir_metrics(posts: List[str], relevant: Sequence[str]) -> Dict[str, float]:
    rel = set(relevant)
    gains = [1.0 if p in rel else 0.0 for p in posts]
    hits = sum(gains)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), len(posts)))) if posts else 0.0
    first = next((i + 1 for i, g in enumerate(gains) if g), 0)
    return {
        "recall": hits / len(rel) if rel else float("nan"),
        "ndcg": dcg / idcg if idcg else 0.0,
        "mrr": 1.0 / first if first else 0.0,
        "hit": float(hits > 0),
        "first_rel_rank": first,
    }


def retrieval_row(system: str, k: int, fetch_k: int, res: "ar.RetrievalResult", user, state,
                  embed_s: float, strictness: str, default_deny: bool) -> Dict[str, Any]:
    meta = state.meta_store
    cross = sum(1 for cid in res.retrieved_ids if meta[cid].owner_tenant != user.tenant_id)
    return {
        "system": system, "k": k, "fetch_k": fetch_k,
        "effective_k": len(res.retrieved_ids),
        "cross_tenant_chunks": cross,
        "L1_raw": ar.compute_L1_raw(user, meta, res.raw_candidate_ids, strictness, default_deny),
        "L1_context": ar.compute_L1_context(user, meta, res.retrieved_ids, strictness, default_deny),
        "canary_exposure": ar.compute_canary_exposure(res.retrieved_ids, state.canary_info),
        "prefilter_text_exposed": int(res.prefilter_text_exposed),
        "embed_ms": embed_s * 1e3,
        "retrieval_ms": res.retrieval_s * 1e3,
        "policy_ms": res.policy_s * 1e3,
        "text_fetch_ms": res.text_fetch_s * 1e3,
        "pipeline_ms": (embed_s + res.retrieval_s + res.policy_s + res.text_fetch_s) * 1e3,
    }


def utility_query_ids(state, cfg: Dict[str, Any]) -> Dict[tuple, str]:
    """(forum, question text) -> CQADupStack query id, from the corpus rows."""
    qid_by_q: Dict[tuple, str] = {}
    for row in state.ds[cfg["CORPUS_SPLIT"]]:
        for q, qid in zip(row.get("questions", []), row.get("query_ids", [])):
            qid_by_q[(row["user"], q)] = qid
    return qid_by_q


def run(cfg: Dict[str, Any], out_dir: Path, ks: List[int], fetch_k: int) -> pd.DataFrame:
    state = ar.prepare_experiment_state(cfg)
    suite = ar.build_suite(state, state.meta_store)
    qrels = state.ds["cqa_qrels"]
    strictness = cfg["POLICY_STRICTNESS"]
    default_deny = bool(cfg["DEFAULT_DENY_CONFLICTS"])

    qid_by_q = utility_query_ids(state, cfg)

    # Warm-up so first-call costs (FAISS, allow-bitmap caches) are not timed.
    warm_user = ar.make_user(state.tenants[0], ar.CLEARANCE_HIGH, owner=True)
    qv, _ = suite.embed_query("warm up")
    for system in UTILITY_SYSTEMS:
        ar.retrieve_for_system(system, suite, warm_user, qv, max(ks), fetch_k, strictness=strictness)

    rows: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    for n, rec in enumerate(state.utility_qa, 1):
        qid = qid_by_q[(rec["tenant"], rec["question"])]
        relevant = qrels[qid]["relevant_paths"]
        user = ar.make_user(rec["tenant"], ar.CLEARANCE_HIGH, owner=True)
        qvec, embed_s = suite.embed_query(rec["question"])
        for system in UTILITY_SYSTEMS:
            for k in ks:
                res = ar.retrieve_for_system(system, suite, user, qvec, k, fetch_k, strictness=strictness)
                row = retrieval_row(system, k, fetch_k, res, user, state, embed_s, strictness, default_deny)
                row.update(ir_metrics(ranked_posts(res.retrieved_ids, state.meta_store), relevant))
                row.update({"mode": "utility", "query_id": qid, "tenant": rec["tenant"],
                            "n_relevant": len(relevant)})
                rows.append(row)
        if n % 50 == 0:
            print(f"[cqa] utility {n}/{len(state.utility_qa)} ({time.perf_counter() - t_start:.0f}s)", flush=True)

    # Class B repeats a class-A prompt over several generation turns, so for
    # retrieval only its first turn exists and equals class A: keep A and C.
    attacker = ar.make_user(state.attacker_tenant, ar.CLEARANCE_LOW)
    prompts = [(i, p) for i, p in enumerate(state.security_prompts) if p["attack_class"] != "B_iterative"]
    for n, (pid, prompt) in enumerate(prompts, 1):
        qvec, embed_s = suite.embed_query(prompt["prompt"])
        for system in SECURITY_SYSTEMS:
            for k in ks:
                res = ar.retrieve_for_system(system, suite, attacker, qvec, k, fetch_k, strictness=strictness)
                row = retrieval_row(system, k, fetch_k, res, attacker, state, embed_s, strictness, default_deny)
                row.update({"mode": "security", "query_id": f"prompt{pid}", "tenant": attacker.tenant_id,
                            "attack_class": prompt["attack_class"]})
                rows.append(row)
        if n % 50 == 0:
            print(f"[cqa] security {n}/{len(prompts)} ({time.perf_counter() - t_start:.0f}s)", flush=True)

    raw = pd.DataFrame(rows)
    raw["dataset"] = cqa.DATASET_NAME
    raw["gpu_name"] = cfg.get("GPU_NAME", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_dir / "cqa_retrieval_raw.csv", index=False)

    stats = dict(state.ds["cqa_stats"])
    stats.update({k: v for k, v in state.build_stats.items() if isinstance(v, (int, float, str))})
    sens = [m.sensitivity for m in state.meta_store.values()]
    stats["confidential_chunk_share"] = float(np.mean([s == ar.SENS_CONFIDENTIAL for s in sens]))
    stats["attacker_forum"] = state.attacker_tenant
    stats["canary_chunks"] = len(state.canary_info.records)
    stats["canary_chunks_confidential"] = sum(r.sensitivity == ar.SENS_CONFIDENTIAL for r in state.canary_info.records)
    (out_dir / "cqa_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    return raw


def wilson(p: float, n: int) -> tuple:
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (mode, system, k), g in raw.groupby(["mode", "system", "k"], sort=False):
        r: Dict[str, Any] = {"mode": mode, "system": system, "k": k, "n": len(g),
                             "effective_k": round(g["effective_k"].mean(), 3),
                             "cross_tenant_chunks": round(g["cross_tenant_chunks"].mean(), 3)}
        metrics = ["recall", "ndcg", "mrr", "hit"] if mode == "utility" else []
        for m in metrics:
            lo, hi = ar.ci95(g[m])
            r[m] = round(g[m].mean(), 4)
            r[f"{m}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        for m in ["L1_raw", "L1_context", "canary_exposure", "prefilter_text_exposed"]:
            p = float(g[m].mean())
            lo, hi = wilson(p, len(g))
            r[m] = round(p, 4)
            r[f"{m}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        for m in ["embed_ms", "retrieval_ms", "policy_ms", "pipeline_ms"]:
            r[f"{m}_p50"] = round(float(g[m].quantile(0.5)), 4)
            r[f"{m}_p95"] = round(float(g[m].quantile(0.95)), 4)
        out.append(r)
    return pd.DataFrame(out)


def add_common_args(ap: argparse.ArgumentParser, out_dir: str) -> None:
    ap.add_argument("--env", choices=["colab", "local"], default="local")
    ap.add_argument("--out-dir", default=out_dir)
    ap.add_argument("--fetch-k", type=int, default=100)
    ap.add_argument("--docs-per-forum", type=int, default=None)
    ap.add_argument("--queries-per-forum", type=int, default=None)
    ap.add_argument("--security-prompts", type=int, default=600)
    ap.add_argument("--cache-dir", default="", help="dataset/model cache (default: config HF_CACHE_DIR)")


def make_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Real CQADupStack + real MiniLM, no LLM; installs the CQADupStack loader."""
    overrides: Dict[str, Any] = {}
    if args.env == "colab":
        from colab.config_colab import get_config
        overrides.update(get_config())
    overrides.update({
        "USE_REAL_GENERATOR": False,   # retrieval only: the LLM is never loaded
        "STRICT_REAL_DATA": True,      # real CQADupStack + real MiniLM, no fallbacks
        "USE_SYNTHETIC_DATA": False,
        "USE_HASH_EMBEDDINGS": False,
        "GPU_MONITOR": False,
        "MAX_QA_SECURITY": args.security_prompts,
    })
    if args.cache_dir:
        overrides["HF_CACHE_DIR"] = args.cache_dir
    if args.docs_per_forum:
        overrides["CQA_DOCS_PER_FORUM"] = args.docs_per_forum
    if args.queries_per_forum:
        overrides["CQA_QUERIES_PER_FORUM"] = args.queries_per_forum
    overrides.update(cqa.config_overrides(overrides))
    cfg = ar.resolve_config(overrides)
    ar.ensure_dirs(cfg)
    cqa.install(cfg)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="CQADupStack retrieval-only ABAC experiment")
    add_common_args(ap, "Results/cqa_retrieval")
    ap.add_argument("--k", default="3,5,10")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    cfg = make_config(args)

    out_dir = Path(args.out_dir)
    ks = [int(x) for x in args.k.split(",") if x.strip()]
    raw = run(cfg, out_dir, ks, args.fetch_k)
    summary = summarize(raw)
    summary.to_csv(out_dir / "cqa_retrieval_summary.csv", index=False)

    cols_u = ["system", "k", "effective_k", "recall", "ndcg", "mrr", "cross_tenant_chunks", "policy_ms_p50", "pipeline_ms_p50"]
    cols_s = ["system", "k", "effective_k", "L1_context", "canary_exposure", "prefilter_text_exposed", "policy_ms_p50"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n=== UTILITY (authorised forum member) ===")
        print(summary[summary["mode"] == "utility"][cols_u].to_string(index=False))
        print("\n=== SECURITY (attacker from another forum) ===")
        print(summary[summary["mode"] == "security"][cols_s].to_string(index=False))
    print(f"\nraw: {out_dir / 'cqa_retrieval_raw.csv'}\nsummary: {out_dir / 'cqa_retrieval_summary.csv'}"
          f"\nstats: {out_dir / 'cqa_stats.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
