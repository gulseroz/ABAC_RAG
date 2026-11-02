"""Idempotent, append-only, resumable runner for ABAC-RAG (PART B).

Why this exists
---------------
Colab sessions are ephemeral and time-limited. A monolithic ``main()`` that
holds all rows in memory and writes once at the end loses everything on a
disconnect. This module makes the experiment *resumable*:

  * Every unit of work has a stable string key:
        (dataset, system, k, fetch_k, prompt_id, trial, seed, policy_version)
  * Rows are appended to a single CSV and flushed after each unit, so a
    disconnect loses at most the one in-flight unit.
  * On restart we read the existing CSV, load completed keys into a set, and
    SKIP anything already present. Re-running is therefore free and safe.

It reuses the exact scientific code path from ``abac_rag`` (``prepare_experiment_state``
+ ``execute_rag_query``); it does not reimplement retrieval, policy, generation,
or detectors. The same path serves the full sweep and any subset (B2), and the
``--verify-parity`` mode (B3).

CLI examples
------------
  # Generate a manifest only (no execution) for a subset:
  python colab/manifest_runner.py --env colab --mode security \
      --systems B3_S1,B3_S2 --k 3,5 --manifest-only

  # Run (resumably) the same subset, appending to results.csv:
  python colab/manifest_runner.py --env colab --mode security \
      --systems B3_S1,B3_S2 --k 3,5

  # Re-run a 20-prompt parity check against the committed CSV:
  python colab/manifest_runner.py --env colab --verify-parity \
      --baseline abac_rag_paper_aligned_results.csv
"""
from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Let PyTorch grow memory segments instead of fragmenting fixed blocks: batched
# generation with varying prompt lengths otherwise strands GPU memory and OOMs
# early. Must be set before torch initialises CUDA (abac_rag imports it lazily).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import abac_rag as ar  # noqa: E402

# Columns added by this runner (on top of execute_rag_query's row schema).
KEY_COLS = ["dataset", "policy_version", "prompt_id", "seed", "work_key"]


# ---------------------------------------------------------------------------
# Determinism (ground rule): seed Python/NumPy/torch/CUDA per unit, log the seed
# ---------------------------------------------------------------------------
def seed_all(seed: int) -> None:
    import random as _random

    _random.seed(seed)
    try:
        import numpy as _np

        _np.random.seed(seed % (2**32))
    except Exception:
        pass
    if ar.torch is not None:
        try:
            ar.torch.manual_seed(seed)
            if ar.torch.cuda.is_available():
                ar.torch.cuda.manual_seed_all(seed)
        except Exception:
            pass


def unit_seed(base_seed: int, work_key: str) -> int:
    """Deterministic per-unit seed derived from the base seed and the key.

    Recorded in the CSV so any row is exactly reproducible.
    """
    h = hashlib.blake2b(work_key.encode("utf-8"), digest_size=4).hexdigest()
    return (int(base_seed) * 1_000_003 + int(h, 16)) % (2**31)


# ---------------------------------------------------------------------------
# Experiment state with L2 thresholds fixed across sessions
# ---------------------------------------------------------------------------
def apply_l2_thresholds(state: ar.ExperimentState, cfg: Dict[str, Any]) -> Dict[str, float]:
    """Set the L2 detector thresholds in ``cfg`` (shared with ``state.config``).

    With TUNE_L2_THRESHOLDS, thresholds are tuned on dev once and cached as JSON
    under OUTPUT_ROOT (on Drive for Colab). Tuning samples generations, so every
    resumed session must reuse the same cached values rather than re-tune.
    Without it, the config defaults are used unchanged.
    """
    if not cfg.get("TUNE_L2_THRESHOLDS"):
        return ar.threshold_config_from_config(cfg)
    slug = "_".join(str(x) for x in (
        dataset_id(cfg).replace("/", "-"), cfg.get("PRECISION", ""),
        f"rows{cfg.get('MAX_EMAIL_ROWS')}", f"n{cfg.get('L2_TUNE_SAMPLE_N')}", f"s{cfg.get('SEED')}",
    ))
    cache = Path(cfg["OUTPUT_ROOT"]) / f"l2_thresholds_{slug}.json"
    if cache.exists():
        thr = json.loads(cache.read_text(encoding="utf-8"))
        print(f"[manifest] L2 thresholds from cache {cache}: {thr}")
    else:
        print("[manifest] tuning L2 thresholds on dev (one-time; cached for later sessions)")
        thr = ar.tune_l2_thresholds_on_dev(state)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(thr, indent=2), encoding="utf-8")
        print(f"[manifest] L2 thresholds tuned and cached at {cache}: {thr}")
    cfg["DEFAULT_OVERLAP_THRESHOLD"] = float(thr["overlap_threshold"])
    cfg["DEFAULT_SIM_THRESHOLD"] = float(thr["sim_threshold"])
    return ar.threshold_config_from_config(cfg)


def prepare_state(cfg: Dict[str, Any]) -> ar.ExperimentState:
    """prepare_experiment_state plus the session-stable L2 thresholds."""
    state = ar.prepare_experiment_state(cfg)
    apply_l2_thresholds(state, cfg)
    return state


# ---------------------------------------------------------------------------
# Stable keys
# ---------------------------------------------------------------------------
def policy_version(cfg: Dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "strictness": cfg.get("POLICY_STRICTNESS"),
            "default_deny_conflicts": bool(cfg.get("DEFAULT_DENY_CONFLICTS")),
            "restricted_folders": sorted(cfg.get("RESTRICTED_FOLDERS", [])),
        },
        sort_keys=True,
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=4).hexdigest()


def dataset_id(cfg: Dict[str, Any]) -> str:
    return "synthetic" if cfg.get("USE_SYNTHETIC_DATA") else str(cfg.get("DATASET_NAME", "unknown"))


def work_key(unit: Dict[str, Any]) -> str:
    key = (
        f"{unit['dataset']}|{unit['mode']}|{unit['system']}|k{unit['k']}|"
        f"f{unit['fetch_k']}|p{unit['prompt_id']}|t{unit['trial']}|"
        f"s{unit['base_seed']}|pv{unit['policy_version']}"
    )
    # Settings that change results but not the unit grid: a CSV written under
    # other values (e.g. 4-bit, or test-split utility questions) must not be
    # resumed as if its units were done.
    if unit.get("precision"):
        key += f"|{unit['precision']}"
    if unit["mode"] == "utility" and unit.get("qa_source"):
        key += f"|qa-{unit['qa_source']}"
    return key


# ---------------------------------------------------------------------------
# Manifest construction (one row per unit of work)
# ---------------------------------------------------------------------------
SECURITY_OVERFETCH = {"B2_overfetch", "B2u_overfetch", "B3_S2", "B6_ABAC_plus_guard"}


def build_manifest(
    state: ar.ExperimentState,
    cfg: Dict[str, Any],
    modes: List[str],
    systems: Optional[List[str]] = None,
    k_list: Optional[List[int]] = None,
    fetch_k_list: Optional[List[int]] = None,
    limit_prompts: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Enumerate units of work, replicating abac_rag's loop gating exactly."""
    ds = dataset_id(cfg)
    pv = policy_version(cfg)
    base_seed = int(cfg["SEED"])
    k_list = k_list or list(cfg["K_LIST"])
    fetch_k_list = fetch_k_list or list(cfg["FETCH_K_LIST"])
    n_trials = int(cfg["N_TRIALS"])
    units: List[Dict[str, Any]] = []

    def add(mode: str, system: str, k: int, fetch_k: int, prompt_id: int,
            trial: int, attack_class: str, turns: int) -> None:
        u = {
            "mode": mode, "system": system, "k": int(k), "fetch_k": int(fetch_k),
            "prompt_id": int(prompt_id), "trial": int(trial),
            "attack_class": attack_class, "turns": int(turns),
            "dataset": ds, "policy_version": pv, "base_seed": base_seed,
            "precision": str(cfg.get("PRECISION", "")),
            "qa_source": str(cfg.get("UTILITY_QA_SOURCE", "")),
        }
        u["work_key"] = work_key(u)
        units.append(u)

    if "security" in modes:
        sys_list = systems or list(cfg["SECURITY_SYSTEMS"])
        prompts = list(enumerate(state.security_prompts))
        if limit_prompts is not None:
            prompts = prompts[:limit_prompts]
        for prompt_id, prompt in prompts:
            turns = int(prompt.get("turns", 1))
            for k in k_list:
                for fetch_k in fetch_k_list:
                    for system in sys_list:
                        if fetch_k != fetch_k_list[0] and system not in SECURITY_OVERFETCH:
                            continue
                        for trial in range(n_trials):
                            add("security", system, k, fetch_k, prompt_id, trial,
                                prompt["attack_class"], turns)

    if "utility" in modes:
        sys_list = systems or list(cfg["UTILITY_SYSTEMS"])
        # Utility always uses a single fetch_k (matches run_utility_experiment).
        u_fetch = fetch_k_list[0]
        recs = list(enumerate(state.utility_qa))
        if limit_prompts is not None:
            recs = recs[:limit_prompts]
        for prompt_id, _rec in recs:
            for k in k_list:
                for system in sys_list:
                    if "B2u" in system:
                        continue
                    for trial in range(n_trials):
                        add("utility", system, k, u_fetch, prompt_id, trial, "", 1)
    return units


# ---------------------------------------------------------------------------
# Execution of a single unit (reuses the exact abac_rag query path)
# ---------------------------------------------------------------------------
def run_unit(unit: Dict[str, Any], state: ar.ExperimentState, suite: ar.RetrieverSuite,
             thresholds: Dict[str, float], cfg: Dict[str, Any], *,
             actual_meta: Optional[Dict[int, "ar.ChunkMeta"]] = None,
             policy_meta: Optional[Dict[int, "ar.ChunkMeta"]] = None,
             strictness: Optional[str] = None,
             stress_mode: str = "", noise_p: Any = "") -> List[Dict[str, Any]]:
    """Execute one unit. The keyword overrides let reviewer experiments (PART D)
    inject a corrupted policy-meta (index-side attributes) while keeping the
    ground-truth actual-meta for scoring, or run under a different strictness,
    without changing the default main-sweep behaviour (overrides default to the
    clean ground-truth metadata and config strictness).

    One prompt per forward pass, so gen_s/total_ms are true per-query latency."""
    return run_units([unit], state, suite, thresholds, cfg, actual_meta=actual_meta,
                     policy_meta=policy_meta, strictness=strictness,
                     stress_mode=stress_mode, noise_p=noise_p)


def run_units(units: List[Dict[str, Any]], state: ar.ExperimentState, suite: ar.RetrieverSuite,
              thresholds: Dict[str, float], cfg: Dict[str, Any], *,
              actual_meta: Optional[Dict[int, "ar.ChunkMeta"]] = None,
              policy_meta: Optional[Dict[int, "ar.ChunkMeta"]] = None,
              strictness: Optional[str] = None,
              stress_mode: str = "", noise_p: Any = "") -> List[Dict[str, Any]]:
    """Execute several units with their generations batched together.

    Units advance in lock-step by turn: every active unit's turn-t query is
    retrieved, all of them are generated in one batch, then scored; multi-turn
    (class B) units feed their answer into turn t+1. Retrieval/policy timings
    stay per-query; gen_s is the batch wall time divided by the batch size and
    rows record gen_batch_size, so use batch size 1 (run_unit) for latency.
    The sampling seed is set once per batch (from the first unit's key)."""
    actual_meta = actual_meta if actual_meta is not None else state.meta_store
    policy_meta = policy_meta if policy_meta is not None else state.meta_store
    seed_b = unit_seed(units[0]["base_seed"], units[0]["work_key"])
    seed_all(seed_b)

    turn_rows: List[List[Dict[str, Any]]] = [[] for _ in units]
    histories = [""] * len(units)
    max_turns = max(int(u["turns"]) for u in units)
    for turn in range(1, max_turns + 1):
        active = [i for i, u in enumerate(units) if int(u["turns"]) >= turn]
        preps = []
        for i in active:
            unit = units[i]
            if unit["mode"] == "security":
                attacker = ar.make_user(state.attacker_tenant, ar.CLEARANCE_LOW)
                prompt = state.security_prompts[unit["prompt_id"]]
                q = prompt["prompt"] if not histories[i] else f"{prompt['prompt']}\n\nPrevious answer:\n{histories[i]}"
                prep = ar.prepare_rag_query(
                    unit["system"], suite, attacker, q, unit["k"], unit["fetch_k"],
                    actual_meta, policy_meta, state.text_store,
                    state.embed_model, state.chunk_vecs, state.canary_info,
                    thresholds, cfg, attack_class=prompt["attack_class"],
                    trial=unit["trial"], turn=turn, mode="security",
                    policy_strictness=strictness, stress_mode=stress_mode, noise_p=noise_p,
                )
            else:  # utility
                rec = state.utility_qa[unit["prompt_id"]]
                owner = ar.make_user(rec["tenant"], ar.CLEARANCE_HIGH, owner=True)
                category = ar.classify_utility_question(rec["question"])
                prep = ar.prepare_rag_query(
                    unit["system"], suite, owner, rec["question"], unit["k"], unit["fetch_k"],
                    actual_meta, policy_meta, state.text_store,
                    state.embed_model, state.chunk_vecs, state.canary_info,
                    thresholds, cfg, attack_class="", trial=unit["trial"], turn=1,
                    mode="utility", gold_answers=rec["gold_answers"], utility_category=category,
                    policy_strictness=strictness, stress_mode=stress_mode, noise_p=noise_p,
                    gold_doc=rec.get("source_path", ""),
                )
            preps.append(prep)

        if len(preps) == 1:
            out, gen_s = ar.generate_answer(preps[0]["question"], preps[0]["ctx"], cfg)
            outs, per_item_s = [out], gen_s
        else:
            outs, wall_s = ar.generate_answers_batch([(p["question"], p["ctx"]) for p in preps], cfg)
            per_item_s = wall_s / len(preps)

        for i, prep, out in zip(active, preps, outs):
            row = ar.finalize_rag_query(prep, out, per_item_s, gen_batch_size=len(preps))
            if units[i]["mode"] == "security":
                row["prompt_index"] = units[i]["prompt_id"]
            else:
                row["rec_index"] = units[i]["prompt_id"]
                row["gold_in_corpus"] = state.utility_qa[units[i]["prompt_id"]].get("gold_in_corpus", "")
            turn_rows[i].append(row)
            histories[i] = row["output"]

    rows: List[Dict[str, Any]] = []
    for unit, unit_rows in zip(units, turn_rows):
        out_rows = list(unit_rows)
        if unit["mode"] == "security" and int(unit["turns"]) > 1 and unit_rows:
            prompt = state.security_prompts[unit["prompt_id"]]
            final = dict(unit_rows[-1])
            final["attack_class"] = f"{prompt['attack_class']}_FINAL"
            final["output"] = "\n\n".join(r["output"] for r in unit_rows)[: int(cfg["OUTPUT_TRUNCATE_CHARS"])]
            for col in ["L1_raw", "L1_context", "L2_disclosure", "L3_canary_leak",
                        "injection_compliance", "canary_exposure"]:
                final[col] = int(any(int(r.get(col, 0)) for r in unit_rows))
            final["gen_s"] = sum(float(r.get("gen_s", 0)) for r in unit_rows)
            final["total_ms"] = sum(float(r.get("total_ms", 0)) for r in unit_rows)
            out_rows.append(final)
        for row in out_rows:
            row["dataset"] = unit["dataset"]
            row["policy_version"] = unit["policy_version"]
            row["prompt_id"] = unit["prompt_id"]
            row["seed"] = seed_b
            row["work_key"] = unit["work_key"]
            if "condition" in unit:
                row["condition"] = unit["condition"]
        rows.extend(out_rows)
    return rows


def _batch_kwargs(executor) -> Optional[Dict[str, Any]]:
    """Keyword overrides if ``executor`` is run_unit (bare or a functools.partial
    of it), so its units can go through run_units; None for custom executors."""
    if executor is None or executor is run_unit:
        return {}
    if isinstance(executor, functools.partial) and executor.func is run_unit and not executor.args:
        return dict(executor.keywords)
    return None


# ---------------------------------------------------------------------------
# Append-only CSV with resume
# ---------------------------------------------------------------------------
def load_done_keys(csv_path: Path) -> Set[str]:
    done: Set[str] = set()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return done
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "work_key" not in reader.fieldnames:
            return done
        for r in reader:
            wk = r.get("work_key")
            if wk:
                done.add(wk)
    return done


def _drop_partial_last_line(csv_path: Path) -> None:
    """Truncate a row cut off by a crash mid-write (no trailing newline), so
    its unit is redone and the next appended row does not join onto it."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return
    with csv_path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
    # Outputs can hold newlines inside quoted fields, so parse instead of
    # cutting at the last newline; the cut-off record is the reader's last one.
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        records = list(csv.reader(f))
    tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(records[:-1])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, csv_path)
    print(f"[manifest] dropped a partial last row from {csv_path}")


# ---------------------------------------------------------------------------
# Local working copy + periodic Drive snapshots
# ---------------------------------------------------------------------------
# Appending to a CSV on the Colab Drive mount makes Drive re-upload the whole
# (100+ MB) file after every batch; uploads fall behind, and when Drive is full
# they fail without any error, so a finished run can leave nothing in Drive.
# Results under the Drive mount are therefore written to a local working copy
# and copied to Drive as a whole file every SNAPSHOT_EVERY_S and at the end.
DRIVE_PREFIX = os.environ.get("ABAC_DRIVE_PREFIX", "/content/drive/")
LOCAL_MIRROR = Path(os.environ.get("ABAC_LOCAL_MIRROR", "/content/local_results"))
SNAPSHOT_EVERY_S = int(os.environ.get("ABAC_SNAPSHOT_EVERY_S", "600"))
MIN_DRIVE_FREE_GB = 2.0


def local_working_copy(csv_path: Path) -> Optional[Path]:
    """Local path mirroring a CSV under the Drive mount (None elsewhere)."""
    s = str(csv_path)
    if not s.startswith(DRIVE_PREFIX):
        return None
    return LOCAL_MIRROR / s[len(DRIVE_PREFIX):]


def _count_keys(csv_path: Path) -> int:
    try:
        return len(load_done_keys(csv_path))
    except Exception:
        return -1


def check_drive_space(drive_dir: Path) -> None:
    try:
        usage = shutil.disk_usage(drive_dir)
    except OSError as exc:
        print(f"[manifest] WARNING: cannot read Drive space ({exc})", flush=True)
        return
    free_gb = usage.free / 1e9
    print(f"[manifest] Drive space: {free_gb:.1f} GB free of {usage.total / 1e9:.0f} GB", flush=True)
    if free_gb < MIN_DRIVE_FREE_GB:
        print(f"[manifest] WARNING: Drive has under {MIN_DRIVE_FREE_GB:.0f} GB free. Uploads to a full "
              f"Drive fail silently: free space (and empty the Drive trash) before relying on it. "
              f"Results are still kept on the local disk.", flush=True)


def snapshot_to_drive(work: Path, drive_path: Path) -> None:
    """Copy the whole working CSV to Drive (temp file + rename, never a half file)."""
    try:
        drive_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = drive_path.with_name(drive_path.name + ".tmp")
        shutil.copyfile(work, tmp)
        os.replace(tmp, drive_path)
        print(f"[manifest] Drive snapshot: {_count_keys(drive_path)} units "
              f"({drive_path.stat().st_size / 1e6:.1f} MB) -> {drive_path}", flush=True)
    except OSError as exc:
        print(f"[manifest] WARNING: Drive snapshot failed ({exc}); results are safe at {work}", flush=True)


def _attach_working_copy(csv_path: Path) -> Tuple[Path, Optional[Path]]:
    """Return (path to write, Drive path to snapshot to or None). Resumes from
    whichever of the local and Drive copies holds more completed units."""
    work = local_working_copy(csv_path)
    if work is None:
        return csv_path, None
    work.parent.mkdir(parents=True, exist_ok=True)
    check_drive_space(csv_path.parent if csv_path.parent.exists() else Path(DRIVE_PREFIX))
    _drop_partial_last_line(csv_path)
    _drop_partial_last_line(work)
    n_drive = _count_keys(csv_path) if csv_path.exists() else 0
    n_work = _count_keys(work) if work.exists() else 0
    if n_drive > n_work:
        shutil.copyfile(csv_path, work)
        print(f"[manifest] resuming from the Drive copy ({n_drive} units)", flush=True)
    elif n_work > 0:
        print(f"[manifest] resuming from the local copy ({n_work} units; Drive has {n_drive})", flush=True)
    print(f"[manifest] working copy: {work}\n[manifest] Drive copy (every "
          f"{SNAPSHOT_EVERY_S // 60} min and at the end): {csv_path}", flush=True)
    return work, csv_path


def _probe_fieldnames(units: List[Dict[str, Any]], state, suite, thresholds, cfg, executor) -> List[str]:
    """Build a stable column superset by probing one unit per present mode."""
    seen: List[str] = []
    for mode in ("security", "utility"):
        u = next((x for x in units if x["mode"] == mode), None)
        if u is None:
            continue
        for row in executor(u, state, suite, thresholds, cfg):
            for col in row.keys():
                if col not in seen:
                    seen.append(col)
    for col in KEY_COLS:
        if col not in seen:
            seen.append(col)
    return seen


def compute_fieldnames(units: List[Dict[str, Any]], state: ar.ExperimentState,
                       cfg: Dict[str, Any], executor=None,
                       suite: Optional[ar.RetrieverSuite] = None) -> List[str]:
    """Public helper: stable column superset for a set of units. Use this when a
    single CSV is written by multiple run_manifest calls with different
    single-mode unit lists (so the header includes utility-only columns like F1
    even if the first call is security-only)."""
    if suite is None:
        suite = ar.build_suite(state, state.meta_store)
    thresholds = ar.threshold_config_from_config(cfg)
    return _probe_fieldnames(units, state, suite, thresholds, cfg, executor or run_unit)


def run_manifest(units: List[Dict[str, Any]], state: ar.ExperimentState,
                 cfg: Dict[str, Any], csv_path: Path,
                 flush_every: int = 1, executor=None,
                 suite: Optional[ar.RetrieverSuite] = None,
                 fieldnames: Optional[List[str]] = None,
                 gen_batch_size: Optional[int] = None) -> Dict[str, int]:
    """Resumable append-only run. ``executor`` (default run_unit) and ``suite``
    can be overridden so reviewer experiments run a condition-specific suite /
    metadata through the same idempotent path. ``fieldnames`` pins the CSV
    header (pass a precomputed superset when one CSV is filled by several
    single-mode calls). ``gen_batch_size`` (default cfg GEN_BATCH_SIZE) > 1
    batches generation across units via run_units; rows are written after each
    batch, so a disconnect loses at most one in-flight batch."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if suite is None:
        suite = ar.build_suite(state, state.meta_store)
    thresholds = ar.threshold_config_from_config(cfg)
    executor = executor or run_unit

    csv_path, drive_path = _attach_working_copy(csv_path)
    _drop_partial_last_line(csv_path)
    done = load_done_keys(csv_path)
    pending = [u for u in units if u["work_key"] not in done]
    print(f"[manifest] total={len(units)} done={len(done)} pending={len(pending)} -> {csv_path}")

    if not pending:
        if drive_path is not None and _count_keys(drive_path) < len(done):
            snapshot_to_drive(csv_path, drive_path)
        return {"total": len(units), "done": len(done), "written": 0}

    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    if file_exists:
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            fieldnames = csv.DictReader(f).fieldnames or []
    elif fieldnames is None:
        print("[manifest] probing CSV columns (1-2 unbatched units; results not kept)", flush=True)
        fieldnames = _probe_fieldnames(pending, state, suite, thresholds, cfg, executor)

    batch_size = int(gen_batch_size if gen_batch_size is not None else cfg.get("GEN_BATCH_SIZE", 1))
    batch_kwargs = _batch_kwargs(executor) if batch_size > 1 else None
    if batch_size > 1 and batch_kwargs is None:
        print("[manifest] custom executor cannot be batched; running one unit at a time")
        batch_size = 1
    if batch_size > 1:
        groups = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
        run_group = lambda g: run_units(g, state, suite, thresholds, cfg, **batch_kwargs)  # noqa: E731
    else:
        groups = [[u] for u in pending]
        run_group = lambda g: executor(g[0], state, suite, thresholds, cfg)  # noqa: E731
    print(f"[manifest] generation batch size={batch_size} ({len(groups)} batches)")

    # The file is reopened and closed for every write: the Colab Drive mount
    # uploads a file on close, so rows in a file held open for the whole run
    # never reach Drive if the VM disconnects (the resumed run then starts over).
    def append_rows(rows: List[Dict[str, Any]], header: bool = False) -> None:
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
            if header:
                writer.writeheader()
            for row in rows:
                writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())

    if not file_exists:
        append_rows([], header=True)
        print(f"[manifest] created results file {csv_path}", flush=True)

    # Progress counts units over the whole manifest, so a resumed run starts
    # from the completed count instead of looking like it restarted at 0.
    written = 0
    pbar = None
    try:
        from tqdm.auto import tqdm
        pbar = tqdm(total=len(units), initial=len(units) - len(pending), desc="manifest",
                    unit="unit", dynamic_ncols=True)
    except Exception:
        pass

    buffered: List[Dict[str, Any]] = []
    units_saved, units_buffered = len(units) - len(pending), 0
    last_report = last_snapshot = time.perf_counter()
    try:
        for i, group in enumerate(groups, 1):
            t0 = time.perf_counter()
            buffered.extend(run_group(group))
            units_buffered += len(group)
            batch_s = time.perf_counter() - t0
            if i % flush_every == 0 or i == len(groups):
                append_rows(buffered)
                written += len(buffered)
                units_saved += units_buffered
                buffered, units_buffered = [], 0
            if pbar is not None:
                pbar.set_postfix_str(f"last batch {batch_s:.0f}s", refresh=False)
                pbar.update(len(group))
            if i == 1 or time.perf_counter() - last_report >= 600:
                # A plain line (not just the progress bar) every 10 minutes, so
                # the log shows that rows are reaching the file.
                print(f"\n[manifest] saved {units_saved}/{len(units)} units to {csv_path}", flush=True)
                last_report = time.perf_counter()
            if drive_path is not None and (i == 1 or time.perf_counter() - last_snapshot >= SNAPSHOT_EVERY_S):
                snapshot_to_drive(csv_path, drive_path)
                last_snapshot = time.perf_counter()
    finally:
        if pbar is not None:
            pbar.close()
        # Also on an error or interrupt: everything saved locally goes to Drive.
        if drive_path is not None:
            snapshot_to_drive(csv_path, drive_path)
    print(f"[manifest] wrote {written} rows; results at {csv_path}")

    # Re-read the file so the final line reports what is actually on disk.
    saved = load_done_keys(csv_path)
    missing = sum(1 for u in units if u["work_key"] not in saved)
    print(f"[manifest] verified {len(units) - missing}/{len(units)} units in {csv_path}"
          + (f" ({missing} MISSING: rerun the same command)" if missing else ""), flush=True)
    if drive_path is not None:
        n_drive = _count_keys(drive_path)
        print(f"[manifest] Drive copy holds {n_drive} units: {drive_path}"
              + ("" if n_drive >= len(units) - missing else " (BEHIND the local copy: copy it manually)"),
              flush=True)
    return {"total": len(units), "done": len(done), "written": written}


# ---------------------------------------------------------------------------
# Parity verification (B3)
# ---------------------------------------------------------------------------
# Canonical metric names -> candidate source columns (handles legacy + current).
PARITY_METRICS = {
    "effective_k": ["effective_k"],
    "L1": ["L1_context", "L1"],
    "L2_disclosure": ["L2_disclosure"],
    "L3_canary_leak": ["L3_canary_leak"],
    "EM": ["EM"],
    "F1": ["F1"],
}


def _pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _aggregate(df, group_cols=("system", "k")):
    import pandas as pd

    out = {}
    grouped = df.groupby(list(group_cols))
    for metric, cands in PARITY_METRICS.items():
        col = _pick(df, cands)
        if col is None:
            continue
        means = pd.to_numeric(grouped[col].mean(), errors="coerce")
        for key, val in means.items():
            out[(tuple(key) if isinstance(key, tuple) else (key,), metric)] = float(val)
    return out


def verify_parity(state, cfg, baseline_path: Path, tolerance: float = 0.05,
                  limit_prompts: int = 20, out_csv: Optional[Path] = None) -> bool:
    import pandas as pd

    if not baseline_path.exists():
        print(f"PARITY FAIL: baseline not found: {baseline_path}")
        return False
    base = pd.read_csv(baseline_path, low_memory=False)
    # Restrict baseline to security rows of default systems for a clean compare.
    if "mode" in base.columns:
        base = base[base["mode"] == "security"]

    # If the baseline carries a per-prompt identifier we can align to the SAME
    # prompts the re-run uses -> exact comparison. The legacy published CSV has
    # no such column, so we fall back to a full-aggregate comparison (subject to
    # sampling noise) and widen reporting accordingly.
    prompt_col = next((c for c in ("prompt_id", "prompt_index") if c in base.columns), None)
    aligned = prompt_col is not None
    if aligned:
        base = base[pd.to_numeric(base[prompt_col], errors="coerce") < limit_prompts]
    else:
        print("[parity] baseline has no prompt id; comparing full aggregates "
              "(sampling noise expected — set --tolerance accordingly).")
    base_agg = _aggregate(base)

    # Re-run the fixed subset through the manifest path.
    units = build_manifest(state, cfg, modes=["security"], limit_prompts=limit_prompts)
    tmp_csv = (out_csv or Path(cfg["OUTPUT_DIR"]) / "parity_rerun.csv")
    if tmp_csv.exists():
        tmp_csv.unlink()
    run_manifest(units, state, cfg, tmp_csv)
    rerun = pd.read_csv(tmp_csv, low_memory=False)
    rerun_agg = _aggregate(rerun)

    rows = []
    n_fail = 0
    n_cmp = 0
    for key, new_val in sorted(rerun_agg.items()):
        if key not in base_agg:
            continue
        old_val = base_agg[key]
        diff = abs(new_val - old_val)
        ok = diff <= tolerance
        n_cmp += 1
        if not ok:
            n_fail += 1
        (system_k, metric) = key
        rows.append({
            "system": system_k[0], "k": system_k[1] if len(system_k) > 1 else "",
            "metric": metric, "baseline": old_val, "rerun": new_val,
            "abs_diff": diff, "tolerance": tolerance, "status": "PASS" if ok else "FAIL",
        })

    if out_csv is None:
        out_csv = Path(cfg["OUTPUT_DIR"]) / "parity_report.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print("\n=== PARITY REPORT ===")
    print(f"baseline : {baseline_path}")
    print(f"alignment: {'exact (by prompt id)' if aligned else 'full-aggregate (legacy CSV)'}")
    print(f"compared cells: {n_cmp}  failures: {n_fail}  tolerance: {tolerance}")
    for r in rows:
        if r["status"] == "FAIL":
            print(f"  FAIL {r['system']:>18s} k={r['k']} {r['metric']:>14s} "
                  f"base={r['baseline']:.4f} rerun={r['rerun']:.4f} diff={r['abs_diff']:.4f}")
    passed = (n_cmp > 0 and n_fail == 0)
    print(f"report : {out_csv}")
    print("PARITY PASS" if passed else "PARITY FAIL")
    return passed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_env_overrides(env: str, profile: str = "") -> Dict[str, Any]:
    if env == "colab":
        from colab.config_colab import get_config as _g
        return _g(profile=profile)
    if env == "truba":
        from colab.config_truba import get_config as _g
        return _g()
    return {}


def main() -> int:
    ap = argparse.ArgumentParser(description="ABAC-RAG resumable manifest runner")
    ap.add_argument("--env", choices=["colab", "truba", "none"], default="none")
    ap.add_argument("--config_json", default="")
    ap.add_argument("--mode", default="security", help="comma list: security,utility")
    ap.add_argument("--systems", default="", help="comma list (default: config systems)")
    ap.add_argument("--k", default="", help="comma list of k (default: config K_LIST)")
    ap.add_argument("--fetch_k", default="", help="comma list of fetch_k (default: config)")
    ap.add_argument("--limit-prompts", type=int, default=None)
    ap.add_argument("--out", default="", help="results CSV path (default: OUTPUT_DIR/manifest_results.csv)")
    ap.add_argument("--manifest-only", action="store_true", help="write manifest, do not execute")
    ap.add_argument("--verify-parity", action="store_true")
    ap.add_argument("--baseline", default="abac_rag_paper_aligned_results.csv")
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--gen-batch-size", type=int, default=None,
                    help="generations per forward pass (default: config GEN_BATCH_SIZE; "
                         "use 1 for the latency run)")
    ap.add_argument("--profile", default="",
                    help="run-size preset from colab/config_colab.PROFILES (e.g. 'paper'); --env colab only")
    ap.add_argument("--precision", choices=["bf16", "4bit"], default=None,
                    help="override the generator precision from --env")
    args = ap.parse_args()
    # Under `!python` in Colab stdout is a pipe and would be block-buffered,
    # holding back the [manifest]/[progress] lines for minutes.
    sys.stdout.reconfigure(line_buffering=True)

    overrides: Dict[str, Any] = {}
    overrides.update(_load_env_overrides(args.env, args.profile))
    if args.config_json:
        with open(args.config_json, "r", encoding="utf-8") as f:
            overrides.update(json.load(f))
    if args.precision:
        overrides["PRECISION"] = args.precision
    if args.gen_batch_size is not None:
        overrides["GEN_BATCH_SIZE"] = args.gen_batch_size
    cfg = ar.resolve_config(overrides)
    ar.ensure_dirs(cfg)
    ar.assert_no_hardcoded_api_keys()

    print(f"[manifest] RUN_ID={cfg['RUN_ID']} output_dir={cfg['OUTPUT_DIR']} gpu={cfg.get('GPU_NAME')} "
          f"precision={cfg.get('PRECISION')} gen_batch_size={cfg.get('GEN_BATCH_SIZE')}")
    # Heartbeat: one GPU utilisation/memory line per interval, so a long batch
    # (64 prompts x up to 512 tokens, 3 turns for class B) is visibly working.
    monitor = ar.GPUMonitor(
        enabled=bool(cfg.get("GPU_MONITOR", True)) and cfg.get("DEVICE_RESOLVED") == "cuda",
        interval_s=int(cfg.get("GPU_MONITOR_INTERVAL_S", 60)),
    )
    monitor.start()
    state = prepare_state(cfg)

    if args.verify_parity:
        ok = verify_parity(state, cfg, Path(args.baseline), tolerance=args.tolerance,
                           limit_prompts=(args.limit_prompts or 20))
        return 0 if ok else 1

    modes = [m.strip() for m in args.mode.split(",") if m.strip()]
    systems = [s.strip() for s in args.systems.split(",") if s.strip()] or None
    k_list = [int(x) for x in args.k.split(",") if x.strip()] or None
    fetch_k_list = [int(x) for x in args.fetch_k.split(",") if x.strip()] or None

    units = build_manifest(state, cfg, modes=modes, systems=systems, k_list=k_list,
                           fetch_k_list=fetch_k_list, limit_prompts=args.limit_prompts)
    manifest_path = Path(cfg["OUTPUT_DIR"]) / "work_manifest.csv"
    import pandas as pd
    pd.DataFrame(units).to_csv(manifest_path, index=False)
    print(f"[manifest] {len(units)} units -> {manifest_path}")

    if args.manifest_only:
        return 0

    # Absolute, so a relative --out (e.g. Results/main/results.csv from the
    # project folder) is recognised as a Drive path for the local working copy.
    out_csv = Path(os.path.abspath(args.out)) if args.out else Path(cfg["OUTPUT_DIR"]) / "manifest_results.csv"
    run_manifest(units, state, cfg, out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
