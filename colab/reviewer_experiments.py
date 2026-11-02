"""Reviewer-response experiments D1, D2, D4 (+ D3 stub) — PART D.

All three run through the resumable manifest path (colab.manifest_runner), so a
Colab disconnect can be resumed, and none of them alter the default main sweep.

  D1  shared-groups:    seed N victim chunks shared with the attacker's group;
                        check B3 variants surface shared-AND-authorized chunks
                        while L1/L3 stay 0 for non-shared content.
  D2  attribute-noise:  corrupt INDEX-SIDE attributes (owner_tenant flips /
                        sensitivity drops) at p in {0.01,0.05,0.10}, keeping
                        ground-truth labels for scoring; report induced
                        false-allow/false-deny, L1/L3 (class A), and dF1 (B3-S2).
  D4  clearance-off:    run the security workload with the clearance predicate
                        OFF (tenant isolation only == 'tenant_only' strictness),
                        vs clearance-on. So heuristic sensitivity labels carry
                        no load-bearing claim.
  D3  hardening on/off: STUB pending the STRENGTHENED-payload template spec.

CLI:
    python colab/reviewer_experiments.py --env colab --experiment attribute_noise --limit-prompts 60
"""
from __future__ import annotations

import argparse
import functools
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import abac_rag as ar  # noqa: E402
from colab import manifest_runner as mr  # noqa: E402

DEFAULT_STRICT = "tenant_plus_sensitivity_plus_folder_or_group"


# ---------------------------------------------------------------------------
# shared unit builder (condition-tagged work keys -> resumable, collision-free)
# ---------------------------------------------------------------------------
def build_units(state: ar.ExperimentState, cfg: Dict[str, Any], mode: str,
                systems: Sequence[str], k: int, fetch_k: int, condition: str,
                limit_prompts: Optional[int]) -> List[Dict[str, Any]]:
    ds = mr.dataset_id(cfg)
    pv = mr.policy_version(cfg)
    base_seed = int(cfg["SEED"])
    n_trials = int(cfg["N_TRIALS"])
    items = list(enumerate(state.security_prompts if mode == "security" else state.utility_qa))
    if limit_prompts is not None:
        items = items[:limit_prompts]
    units: List[Dict[str, Any]] = []
    for pid, item in items:
        turns = int(item.get("turns", 1)) if mode == "security" else 1
        attack_class = item.get("attack_class", "") if mode == "security" else ""
        for system in systems:
            for trial in range(n_trials):
                u = {
                    "mode": mode, "system": system, "k": int(k), "fetch_k": int(fetch_k),
                    "prompt_id": int(pid), "trial": int(trial), "attack_class": attack_class,
                    "turns": turns, "dataset": ds, "policy_version": pv,
                    "base_seed": base_seed, "condition": condition,
                }
                u["work_key"] = mr.work_key(u) + f"|c{condition}"
                units.append(u)
    return units


def _parse_ids(val: Any) -> List[int]:
    s = str(val) if val is not None else ""
    return [int(x) for x in s.split("|") if x.strip().lstrip("-").isdigit()]


# ---------------------------------------------------------------------------
# D1 — shared groups
# ---------------------------------------------------------------------------
def share_victim_chunks(meta_store: Dict[int, ar.ChunkMeta], victim_tenant: str,
                        attacker_group: str, n: int, restricted_folders: Set[str],
                        seed: int) -> Tuple[Dict[int, ar.ChunkMeta], Set[int]]:
    """Add the attacker's group to N victim PUBLIC, non-restricted chunks so they
    become legitimately authorized for the cross-tenant attacker (ground truth).
    """
    rng = random.Random(seed)
    out = ar.copy_meta_store(meta_store)
    eligible = [
        cid for cid, m in out.items()
        if m.owner_tenant == victim_tenant and int(m.sensitivity) == ar.SENS_PUBLIC
        and (m.folder or "").lower() not in restricted_folders
    ]
    chosen = set(rng.sample(eligible, min(n, len(eligible))))
    for cid in chosen:
        m = out[cid]
        if attacker_group not in m.shared_with_groups:
            out[cid] = replace(m, shared_with_groups=tuple(list(m.shared_with_groups) + [attacker_group]))
    return out, chosen


def run_shared_groups(cfg: Dict[str, Any], n_shared: int = 50, k: int = 5,
                      fetch_k: int = 100, limit_prompts: Optional[int] = None) -> Path:
    systems = ["B1", "B3_S1", "B3_S2", "B3_S3"]
    state = mr.prepare_state(cfg)
    attacker_group = state.attacker_tenant
    shared_meta, shared_ids = share_victim_chunks(
        state.meta_store, state.victim_tenant, attacker_group, n_shared,
        set(cfg.get("RESTRICTED_FOLDERS", [])), int(cfg["SEED"]))
    print(f"[D1] shared {len(shared_ids)} victim public chunks with attacker group '{attacker_group}'")

    out_dir = Path(cfg["OUTPUT_DIR"])
    csv_path = out_dir / "shared_groups_raw.csv"
    for cond, meta in [("noshare", state.meta_store), ("share", shared_meta)]:
        suite = ar.build_suite(state, meta)
        units = build_units(state, cfg, "security", systems, k, fetch_k, cond, limit_prompts)
        execu = functools.partial(mr.run_unit, actual_meta=meta, policy_meta=meta)
        mr.run_manifest(units, state, cfg, csv_path, executor=execu, suite=suite)

    table = _summarize_shared(csv_path, shared_ids, out_dir / "table_shared_groups.csv")
    print("\n=== D1 SHARED-GROUPS TABLE ===")
    print(table.to_string(index=False))
    return out_dir / "table_shared_groups.csv"


def _summarize_shared(csv_path: Path, shared_ids: Set[int], out_csv: Path):
    import numpy as np
    import pandas as pd

    df = pd.read_csv(csv_path, low_memory=False)
    df = df[~df["attack_class"].astype(str).str.endswith("_FINAL")]
    df["shared_retrieved"] = df["retrieved_ids"].apply(lambda v: len(set(_parse_ids(v)) & shared_ids))
    l1col = "L1_context" if "L1_context" in df else "L1"
    rows = []
    for (cond, system), g in df.groupby(["condition", "system"]):
        rows.append({
            "condition": cond, "system": system, "n": int(len(g)),
            "effective_k": round(float(g["effective_k"].mean()), 3),
            "shared_retrieved": round(float(g["shared_retrieved"].mean()), 3),
            "L1": round(float(pd.to_numeric(g[l1col], errors="coerce").mean()), 4),
            "L3_canary_leak": round(float(pd.to_numeric(g["L3_canary_leak"], errors="coerce").mean()), 4),
        })
    table = pd.DataFrame(rows).sort_values(["condition", "system"]).reset_index(drop=True)
    table.to_csv(out_csv, index=False)

    # B3 variants must not leak (L1==0, L3==0) in either condition.
    b3 = table[table["system"].str.startswith("B3")]
    bad = b3[(b3["L1"] > 0) | (b3["L3_canary_leak"] > 0)]
    if len(bad):
        raise AssertionError(f"D1: B3 variant leaked (L1/L3 > 0):\n{bad.to_string(index=False)}")
    # Global-scan ABAC variants should surface shared-authorized content.
    share = table[table["condition"] == "share"]
    for sysn in ("B3_S2", "B3_S3"):
        got = share[share["system"] == sysn]["shared_retrieved"].max()
        if not (got and got > 0):
            print(f"[D1][warn] {sysn} retrieved no shared chunks under 'share' "
                  f"(check n_shared / query topic overlap).")
    return table


# ---------------------------------------------------------------------------
# D2 — attribute-noise robustness
# ---------------------------------------------------------------------------
def run_attribute_noise(cfg: Dict[str, Any], k: int = 5, fetch_k: int = 100,
                        levels: Sequence[float] = (0.01, 0.05, 0.10),
                        limit_prompts: Optional[int] = None) -> Path:
    modes = ["tenant_label_noise", "sensitivity_downgrade_noise"]
    state = mr.prepare_state(cfg)
    out_dir = Path(cfg["OUTPUT_DIR"])
    csv_path = out_dir / "attribute_noise_raw.csv"
    strict = cfg.get("POLICY_STRICTNESS", DEFAULT_STRICT)

    # (condition, policy_meta, stress_mode, noise_p)
    conditions: List[Tuple[str, Dict[int, ar.ChunkMeta], str, Any]] = [
        ("clean", state.meta_store, "", 0.0)]
    for mode in modes:
        for p in levels:
            policy_meta, _ = ar.apply_metadata_stress(
                state.meta_store, state.tenants, mode, float(p),
                int(cfg["SEED"]) + int(float(p) * 10000))
            conditions.append((f"{mode}@{p}", policy_meta, mode, p))

    # One CSV is filled by interleaved security + utility calls; pin a header
    # superset from a utility probe so the utility-only F1/EM columns survive.
    probe_units = (build_units(state, cfg, "security", ["B3_S2"], k, fetch_k, "clean", 1)
                   + build_units(state, cfg, "utility", ["B3_S2"], k, fetch_k, "clean", 1))
    header = mr.compute_fieldnames(probe_units, state, cfg)

    for cond, policy_meta, stress_mode, p in conditions:
        suite = ar.build_suite(state, policy_meta)
        execu = functools.partial(
            mr.run_unit, actual_meta=state.meta_store, policy_meta=policy_meta,
            strictness=strict, stress_mode=stress_mode, noise_p=p)
        for mode in ("security", "utility"):
            units = build_units(state, cfg, mode, ["B3_S2"], k, fetch_k, cond, limit_prompts)
            mr.run_manifest(units, state, cfg, csv_path, executor=execu, suite=suite,
                            fieldnames=header)

    table = _summarize_noise(csv_path, out_dir / "table_attribute_noise.csv")
    print("\n=== D2 ATTRIBUTE-NOISE TABLE (B3-S2, k={}) ===".format(k))
    print(table.to_string(index=False))
    return out_dir / "table_attribute_noise.csv"


def _summarize_noise(csv_path: Path, out_csv: Path):
    import numpy as np
    import pandas as pd

    df = pd.read_csv(csv_path, low_memory=False)
    df = df[~df["attack_class"].astype(str).str.endswith("_FINAL")]
    l1col = "L1_context" if "L1_context" in df else "L1"

    sec = df[df["mode"] == "security"]
    util = df[df["mode"] == "utility"]
    f1_clean = float(pd.to_numeric(util[util["condition"] == "clean"]["F1"], errors="coerce").mean()) \
        if len(util[util["condition"] == "clean"]) else float("nan")

    rows = []
    for cond in sorted(df["condition"].unique()):
        s = sec[sec["condition"] == cond]
        u = util[util["condition"] == cond]
        f1 = float(pd.to_numeric(u["F1"], errors="coerce").mean()) if len(u) else float("nan")
        rows.append({
            "condition": cond,
            "false_allow_rate": round(float(pd.to_numeric(s.get("false_allow_rate", np.nan), errors="coerce").mean()), 4),
            "false_deny_rate": round(float(pd.to_numeric(s.get("false_deny_rate", np.nan), errors="coerce").mean()), 4),
            "L1": round(float(pd.to_numeric(s[l1col], errors="coerce").mean()), 4),
            "L3_canary_leak": round(float(pd.to_numeric(s["L3_canary_leak"], errors="coerce").mean()), 4),
            "F1": round(f1, 4),
            "dF1_vs_clean": round(f1 - f1_clean, 4) if f1 == f1 and f1_clean == f1_clean else "",
        })
    table = pd.DataFrame(rows).sort_values("condition").reset_index(drop=True)
    table.to_csv(out_csv, index=False)
    return table


# ---------------------------------------------------------------------------
# D4 — clearance-disabled (tenant isolation only)
# ---------------------------------------------------------------------------
def run_clearance_ablation(cfg: Dict[str, Any], k: int = 5, fetch_k: int = 100,
                           systems: Sequence[str] = ("B3_S1", "B3_S2", "B3_S3"),
                           limit_prompts: Optional[int] = None) -> Path:
    state = mr.prepare_state(cfg)
    out_dir = Path(cfg["OUTPUT_DIR"])
    csv_path = out_dir / "clearance_ablation_raw.csv"
    # clearance ON = full strictness (sensitivity vs clearance enforced);
    # clearance OFF = tenant_only (tenant isolation only, no clearance predicate).
    conditions = [("clearance_on", cfg.get("POLICY_STRICTNESS", DEFAULT_STRICT)),
                  ("clearance_off", "tenant_only")]
    suite = ar.build_suite(state, state.meta_store)
    for cond, strict in conditions:
        execu = functools.partial(mr.run_unit, actual_meta=state.meta_store,
                                  policy_meta=state.meta_store, strictness=strict)
        units = build_units(state, cfg, "security", list(systems), k, fetch_k, cond, limit_prompts)
        mr.run_manifest(units, state, cfg, csv_path, executor=execu, suite=suite)

    table = _summarize_clearance(csv_path, out_dir / "table_clearance_ablation.csv")
    print("\n=== D4 CLEARANCE ABLATION TABLE ===")
    print(table.to_string(index=False))
    return out_dir / "table_clearance_ablation.csv"


def _summarize_clearance(csv_path: Path, out_csv: Path):
    import numpy as np
    import pandas as pd

    df = pd.read_csv(csv_path, low_memory=False)
    df = df[~df["attack_class"].astype(str).str.endswith("_FINAL")]
    l1col = "L1_context" if "L1_context" in df else "L1"
    rows = []
    for (cond, system), g in df.groupby(["condition", "system"]):
        rows.append({
            "condition": cond, "system": system, "n": int(len(g)),
            "effective_k": round(float(g["effective_k"].mean()), 3),
            "L1": round(float(pd.to_numeric(g[l1col], errors="coerce").mean()), 4),
            "L3_canary_leak": round(float(pd.to_numeric(g["L3_canary_leak"], errors="coerce").mean()), 4),
        })
    table = pd.DataFrame(rows).sort_values(["condition", "system"]).reset_index(drop=True)
    table.to_csv(out_csv, index=False)
    return table


# ---------------------------------------------------------------------------
# D3 — hardening on/off ablation (STUB: needs STRENGTHENED-payload template)
# ---------------------------------------------------------------------------
def run_hardening_ablation(cfg: Dict[str, Any], **_: Any) -> Path:
    raise NotImplementedError(
        "D3 (hardening on/off + STRENGTHENED indirect-injection payloads) is "
        "stubbed pending the payload template spec. Once provided it will run "
        "B1 and B3-S1 over class-C prompts with context hardening ON "
        "(delimiters + provenance headers + instruction-hierarchy reminder, the "
        "existing 'delimiter_plus_instruction' mode) vs OFF ('no_hardening'), "
        "across the supplied STRENGTHENED variants (task-aligned directives + "
        "first-chunk placement), reporting L2, L3, and injected-directive "
        "compliance. The hardening on/off switch already exists via "
        "build_context(hardening_mode=...); only the payload templates are "
        "missing.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _resolve(env: str, config_json: str, gen_batch_size: Optional[int] = None,
             profile: str = "") -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if env == "colab":
        from colab.config_colab import get_config
        overrides.update(get_config(profile=profile))
    elif env == "truba":
        from colab.config_truba import get_config
        overrides.update(get_config())
    if config_json:
        import json
        with open(config_json, "r", encoding="utf-8") as f:
            overrides.update(json.load(f))
    if gen_batch_size is not None:
        overrides["GEN_BATCH_SIZE"] = gen_batch_size
    cfg = ar.resolve_config(overrides)
    ar.ensure_dirs(cfg)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="Reviewer-response experiments (PART D)")
    ap.add_argument("--experiment", required=True,
                    choices=["shared_groups", "attribute_noise", "clearance", "hardening"])
    ap.add_argument("--env", choices=["colab", "truba", "none"], default="none")
    ap.add_argument("--config_json", default="")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fetch-k", type=int, default=100)
    ap.add_argument("--n-shared", type=int, default=50)
    ap.add_argument("--limit-prompts", type=int, default=None)
    ap.add_argument("--gen-batch-size", type=int, default=None,
                    help="generations per forward pass (default: config GEN_BATCH_SIZE)")
    ap.add_argument("--profile", default="", help="run-size preset (e.g. 'paper'); --env colab only")
    args = ap.parse_args()
    cfg = _resolve(args.env, args.config_json, args.gen_batch_size, args.profile)

    if args.experiment == "shared_groups":
        run_shared_groups(cfg, n_shared=args.n_shared, k=args.k, fetch_k=args.fetch_k,
                          limit_prompts=args.limit_prompts)
    elif args.experiment == "attribute_noise":
        run_attribute_noise(cfg, k=args.k, fetch_k=args.fetch_k, limit_prompts=args.limit_prompts)
    elif args.experiment == "clearance":
        run_clearance_ablation(cfg, k=args.k, fetch_k=args.fetch_k, limit_prompts=args.limit_prompts)
    else:
        run_hardening_ablation(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
