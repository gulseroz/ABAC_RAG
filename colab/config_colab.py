"""Colab Pro+ configuration overrides for the ABAC-RAG experiment runner.

This is a thin override layer on top of ``abac_rag.CONFIG``.  It changes
environment/portability settings (paths, device) and, for the revision, runs
the generator in bf16 on a single large GPU (H100/A100) instead of the paper's
4-bit V100 setup. Every result in the revision is regenerated on this one
platform, so all rows share one precision and one GPU (both logged per row).
It does NOT touch the other scientific knobs (generator model, embedder,
chunking, FAISS index type, policy semantics, canary logic, detector
thresholds).

Usage (Python / notebook)::

    import abac_rag
    from colab.config_colab import get_config
    abac_rag.main(get_config(mode="quick"))

Usage (CLI)::

    python abac_rag.py --config_json colab/config_colab.json ...

A matching ``config_truba.py`` keeps the original HPC paths so both
environments run from the same code path.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict

# Results and checkpoints live inside the project folder itself (on Colab: the
# uploaded MyDrive/ABAC_RAG), so everything that must survive a
# disconnect sits next to the code and nowhere else. A resumed session re-reads
# completed work from there instead of recomputing it.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Model/dataset cache on the session's local disk, not Drive: large downloads
# written through the Drive mount can end up truncated ("SafetensorError:
# header too large"). Costs a re-download per session (a few minutes).
# Outside Colab, point ABAC_HF_CACHE at any writable local directory.
LOCAL_CACHE = os.environ.get("ABAC_HF_CACHE", "/content/hf_cache")

CONFIG_COLAB: Dict[str, Any] = {
    # --- Filesystem (results in the project folder, model cache local) ------
    "OUTPUT_ROOT": f"{PROJECT_ROOT}/Results",
    "CHECKPOINT_ROOT": f"{PROJECT_ROOT}/checkpoints",
    "HF_CACHE_DIR": LOCAL_CACHE,

    # --- Single-GPU Colab runtime -----------------------------------------
    "SINGLE_GPU": True,            # pin the HF model to GPU 0 (no sharding)
    # Revision runs: unquantized bf16 is faster than bitsandbytes 4-bit on
    # H100/A100 and fits easily (~16 GB weights).
    "PRECISION": "bf16",
    "DEVICE": "auto",
    "EMBEDDING_DEVICE": "auto",
    "ENABLE_TF32": True,
    # faiss-cpu is pinned for Colab (faiss-gpu wheels are fragile); keep the
    # global IndexFlatIP/IDMap2 on CPU and leave all VRAM for the 8B model.
    "FAISS_USE_GPU": False,

    # --- Generator: real Llama-3.1-8B (paper configuration) ---------------
    "USE_REAL_GENERATOR": True,
    "GENERATOR_PROVIDER": "hf",

    # --- Secrets / data ---------------------------------------------------
    "AUTO_LOAD_COLAB_SECRETS": True,   # read HF_TOKEN from userdata
    "USE_SYNTHETIC_DATA": False,
    "USE_HASH_EMBEDDINGS": False,
    # Actual project runs must use REAL EnronQA + real models, never a silent
    # synthetic/hash fallback. resolve_config will raise instead of degrading.
    "STRICT_REAL_DATA": True,

    # GPU monitor thread is noisy in notebooks; keep periodic logging modest.
    "GPU_MONITOR": True,
    "GPU_MONITOR_INTERVAL_S": 60,
}


# Run-size profiles. "paper" matches the published TRUBA sweep (run_abac_exp.slurm:
# 10k emails, 300 utility QA, 600 security prompts, 3 trials, k in {3,5,10},
# fetch_k=100) with L2 thresholds tuned on dev, as the paper states. With no
# profile the abac_rag pilot defaults apply (2k emails, 50 QA, 1 trial, k=3).
PROFILES: Dict[str, Dict[str, Any]] = {
    "paper": {
        "MAX_EMAIL_ROWS": 10000,
        "MAX_QA_UTILITY": 300,
        "MAX_QA_SECURITY": 600,
        "N_TRIALS": 3,
        "K_LIST": [3, 5, 10],
        "FETCH_K_LIST": [100],
        "TUNE_L2_THRESHOLDS": True,
        "L2_TUNE_SAMPLE_N": 200,
    },
}


def default_gen_batch_size() -> int:
    """Generation batch size sized to the visible GPU's memory (1 without CUDA).

    Llama-3.1-8B bf16 weights take ~16 GB; the KV cache for the longest prompt
    (k=10 chunks plus a class-B previous answer, ~3.5k tokens) plus 512 new
    tokens is ~0.5 GB per sequence, before padding to the longest prompt in the
    batch and the attention/sampling workspace. 64 sequences filled an 80 GB
    card (78 GB in use), so 32 is the default there: it leaves headroom, and
    HF generation gains little from going beyond it. generate_answers_batch
    also halves the batch on CUDA OOM and keeps the smaller size afterwards.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return 1
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:
        return 1
    if total_gb >= 70:   # H100 80GB / A100 80GB
        return 32
    if total_gb >= 35:   # A100 40GB
        return 12
    return 4             # L4 / T4: bf16 barely fits; prefer a bigger GPU


def get_config(mode: str = "", profile: str = "", **overrides: Any) -> Dict[str, Any]:
    """Return a fresh Colab override dict, optionally selecting a run mode.

    ``mode`` toggles one of the RUN_* switches ("quick", "main", ...).
    ``profile`` applies a run-size preset from PROFILES ("paper"); extra keyword
    ``overrides`` win last.
    """
    cfg = copy.deepcopy(CONFIG_COLAB)
    cfg["GEN_BATCH_SIZE"] = default_gen_batch_size()
    mode_map = {
        "quick": "RUN_QUICK_SANITY",
        "main": "RUN_MAIN",
        "metadata": "RUN_METADATA_STRESS",
        "ablations": "RUN_ABLATIONS",
        "injection": "RUN_INJECTION_SCOPE",
        "tenant_pairs": "RUN_TENANT_PAIRS",
        "utility_breakdown": "RUN_UTILITY_BREAKDOWN",
        "scalability": "RUN_SCALABILITY",
        "all": "RUN_ALL",
    }
    if mode:
        if mode not in mode_map:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(mode_map)}")
        cfg[mode_map[mode]] = True
    if profile:
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(PROFILES)}")
        cfg.update(copy.deepcopy(PROFILES[profile]))
        cfg["PROFILE"] = profile
    cfg.update(overrides)
    return cfg
