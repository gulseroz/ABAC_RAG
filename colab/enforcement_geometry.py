"""Enforcement-geometry experiment (PART C3).

Compares the five B3 enforcement geometries at k=5 on BOTH workloads
(class-A security exfiltration + utility QA):

    B3-S1        partition routing
    B3-S2@100    over-fetch 100 then ABAC filter
    B3-S2@sized  over-fetch fetch_k_for(s_hat, k, delta) then filter
    B3-S3        predicate-pushdown ANN (IDSelectorBitmap in-scan)
    B3-router    adaptive: S2 if sized fetch_k fits ANN budget else S3

Reports effective k, F1 (utility), L1 (security), and stage-level latency
(retrieval / policy / total). Asserts L1 == 0 for all four B3 variants. Runs
through the resumable manifest path so a Colab disconnect can be resumed.

CLI:
    python colab/enforcement_geometry.py --env colab --limit-prompts 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import abac_rag as ar  # noqa: E402
from colab import manifest_runner as mr  # noqa: E402

B3_VARIANTS = ["B3_S1", "B3_S2", "B3_S3", "B3_router"]  # S2 appears at 2 fetch_k


def representative_user(state: ar.ExperimentState, mode: str) -> ar.UserAttrs:
    if mode == "security":
        return ar.make_user(state.attacker_tenant, ar.CLEARANCE_LOW)
    rec = state.utility_qa[0]
    return ar.make_user(rec["tenant"], ar.CLEARANCE_HIGH, owner=True)


def sized_fetch_k(state: ar.ExperimentState, cfg: Dict[str, Any], mode: str, k: int) -> Tuple[int, float]:
    suite = ar.build_suite(state, state.meta_store)
    user = representative_user(state, mode)
    s_hat = ar.estimate_s_hat(suite, user, state.meta_store,
                              cfg["POLICY_STRICTNESS"], bool(cfg["DEFAULT_DENY_CONFLICTS"]))
    return ar.fetch_k_for(s_hat, k, float(cfg.get("ROUTER_DELTA", 0.01))), s_hat


def build_geometry_manifest(state: ar.ExperimentState, cfg: Dict[str, Any], mode: str,
                            k: int, fixed_fetch: int, sized: int,
                            limit_prompts: Optional[int]) -> List[Dict[str, Any]]:
    """Emit explicit units for the 5 geometries (bypasses build_manifest's
    utility single-fetch_k rule so B3-S2 appears at both 100 and sized)."""
    ds = mr.dataset_id(cfg)
    pv = mr.policy_version(cfg)
    base_seed = int(cfg["SEED"])
    n_trials = int(cfg["N_TRIALS"])

    # (system, fetch_k) pairs; fetch_k is ignored by S1/S3/router internally.
    pairs = [("B3_S1", fixed_fetch), ("B3_S2", fixed_fetch), ("B3_S2", sized),
             ("B3_S3", fixed_fetch), ("B3_router", fixed_fetch)]

    if mode == "security":
        items = list(enumerate(state.security_prompts))
    else:
        items = list(enumerate(state.utility_qa))
    if limit_prompts is not None:
        items = items[:limit_prompts]

    units: List[Dict[str, Any]] = []
    for prompt_id, item in items:
        turns = int(item.get("turns", 1)) if mode == "security" else 1
        attack_class = item.get("attack_class", "") if mode == "security" else ""
        for system, fk in pairs:
            for trial in range(n_trials):
                u = {
                    "mode": mode, "system": system, "k": int(k), "fetch_k": int(fk),
                    "prompt_id": int(prompt_id), "trial": int(trial),
                    "attack_class": attack_class, "turns": turns,
                    "dataset": ds, "policy_version": pv, "base_seed": base_seed,
                    "geometry": f"{system}@{fk}" if system == "B3_S2" else system,
                }
                u["work_key"] = mr.work_key(u)
                units.append(u)
    return units


def summarize(csv_path: Path, out_csv: Path) -> "Any":
    import numpy as np
    import pandas as pd

    df = pd.read_csv(csv_path, low_memory=False)
    df = df[~df["attack_class"].astype(str).str.endswith("_FINAL")]

    def label(row):
        if row["system"] == "B3_S2":
            return f"B3_S2@{int(row['fetch_k'])}"
        return row["system"]

    df["geometry"] = df.apply(label, axis=1)
    rows = []
    for (mode, geom), g in df.groupby(["mode", "geometry"]):
        l1col = "L1_context" if "L1_context" in g else "L1"
        # Total latency is per-query only for unbatched rows (gen_batch_size == 1).
        g_lat = g[pd.to_numeric(g["gen_batch_size"], errors="coerce").fillna(1) == 1] if "gen_batch_size" in g else g
        rows.append({
            "mode": mode,
            "geometry": geom,
            "n": int(len(g)),
            "effective_k": round(float(g["effective_k"].mean()), 3),
            "F1": round(float(pd.to_numeric(g.get("F1", np.nan), errors="coerce").mean()), 4) if mode == "utility" else "",
            "L1": round(float(pd.to_numeric(g[l1col], errors="coerce").mean()), 4),
            "retrieval_ms_p50": round(float(g["retrieval_s"].median() * 1e3), 3),
            "policy_ms_p50": round(float(g["policy_s"].median() * 1e3), 3),
            "policy_ms_p95": round(float(g["policy_s"].quantile(0.95) * 1e3), 3),
            "total_ms_p50": round(float(g_lat["total_ms"].median()), 2) if len(g_lat) else "",
        })
    table = pd.DataFrame(rows).sort_values(["mode", "geometry"]).reset_index(drop=True)
    table.to_csv(out_csv, index=False)

    # Assert L1 == 0 for all four B3 variants on the security workload.
    sec = table[table["mode"] == "security"]
    offenders = sec[sec["L1"] > 0]["geometry"].tolist()
    if offenders:
        raise AssertionError(f"L1 != 0 for B3 variant(s) on security workload: {offenders}")
    return table


def run(cfg: Dict[str, Any], k: int = 5, fixed_fetch: int = 100,
        limit_prompts: Optional[int] = None) -> Path:
    state = mr.prepare_state(cfg)
    out_dir = Path(cfg["OUTPUT_DIR"])
    results_csv = out_dir / "enforcement_geometry_raw.csv"

    all_units: List[Dict[str, Any]] = []
    for mode in ("security", "utility"):
        sized, s_hat = sized_fetch_k(state, cfg, mode, k)
        if sized == fixed_fetch:  # keep @100 and @sized distinct
            sized += 1
        print(f"[geometry] {mode}: s_hat={s_hat:.4f} sized_fetch_k={sized} (k={k}, "
              f"delta={cfg.get('ROUTER_DELTA', 0.01)})")
        all_units += build_geometry_manifest(state, cfg, mode, k, fixed_fetch, sized, limit_prompts)

    mr.run_manifest(all_units, state, cfg, results_csv)
    table_csv = out_dir / "table_enforcement_geometry.csv"
    table = summarize(results_csv, table_csv)
    print("\n=== ENFORCEMENT-GEOMETRY TABLE (k={}) ===".format(k))
    try:
        print(table.to_string(index=False))
    except Exception:
        print(table)
    print(f"\nraw  : {results_csv}\ntable: {table_csv}")
    print("L1==0 asserted for all B3 variants on security workload.")
    return table_csv


def main() -> int:
    ap = argparse.ArgumentParser(description="Enforcement-geometry experiment (PART C3)")
    ap.add_argument("--env", choices=["colab", "truba", "none"], default="none")
    ap.add_argument("--config_json", default="")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fixed-fetch", type=int, default=100)
    ap.add_argument("--limit-prompts", type=int, default=None)
    ap.add_argument("--gen-batch-size", type=int, default=None,
                    help="generations per forward pass (1 = true per-query total latency)")
    ap.add_argument("--profile", default="", help="run-size preset (e.g. 'paper'); --env colab only")
    args = ap.parse_args()

    overrides: Dict[str, Any] = {}
    if args.env == "colab":
        from colab.config_colab import get_config
        overrides.update(get_config(profile=args.profile))
    elif args.env == "truba":
        from colab.config_truba import get_config
        overrides.update(get_config())
    if args.config_json:
        import json
        with open(args.config_json, "r", encoding="utf-8") as f:
            overrides.update(json.load(f))
    if args.gen_batch_size is not None:
        overrides["GEN_BATCH_SIZE"] = args.gen_batch_size
    cfg = ar.resolve_config(overrides)
    ar.ensure_dirs(cfg)
    run(cfg, k=args.k, fixed_fetch=args.fixed_fetch, limit_prompts=args.limit_prompts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
