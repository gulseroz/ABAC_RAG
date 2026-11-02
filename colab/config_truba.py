"""TRUBA / SLURM configuration overrides (original HPC environment).

Mirrors the paths and device assumptions baked into ``run_abac_exp.slurm`` so
the same code path that serves Colab also serves the cluster.  This file is the
parallel of ``config_colab.py`` and exists so neither environment has to edit
``abac_rag.CONFIG`` in place.  The SLURM script remains the canonical TRUBA
entry point; this module is for running the new manifest/analysis tooling on
TRUBA without losing the original paths.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict

# Matches the exports in run_abac_exp.slurm (scratch, not home).
SCRATCH_ROOT = os.environ.get("ABAC_SCRATCH_ROOT", "/path/to/scratch")  # set to your cluster scratch directory

CONFIG_TRUBA: Dict[str, Any] = {
    # --- Filesystem (scratch, per TRUBA regulations) ----------------------
    "OUTPUT_ROOT": f"{SCRATCH_ROOT}/abac/Results",
    "CHECKPOINT_ROOT": f"{SCRATCH_ROOT}/abac/checkpoints",
    "HF_CACHE_DIR": f"{SCRATCH_ROOT}/hf_cache",

    # --- Multi-V100 node (original behaviour) -----------------------------
    "SINGLE_GPU": False,           # keep HF device_map="auto" sharding
    "PRECISION": "4bit",
    "DEVICE": "auto",
    "EMBEDDING_DEVICE": "auto",
    "ENABLE_TF32": True,
    "FAISS_USE_GPU": True,

    # --- Generator: real Llama-3.1-8B -------------------------------------
    "USE_REAL_GENERATOR": True,
    "GENERATOR_PROVIDER": "hf",

    "AUTO_LOAD_COLAB_SECRETS": False,
    "USE_SYNTHETIC_DATA": False,
    "USE_HASH_EMBEDDINGS": False,
}


def get_config(**overrides: Any) -> Dict[str, Any]:
    cfg = copy.deepcopy(CONFIG_TRUBA)
    cfg.update(overrides)
    return cfg
