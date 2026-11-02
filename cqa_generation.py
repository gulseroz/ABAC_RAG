"""Generation (LLM) security run on CQADupStack through the resumable runner.

Wraps colab/manifest_runner.py with the CQADupStack loader installed, so the
same systems, prompts classes, Llama-3.1-8B bf16 generator, L2/L3 detectors,
batching and Drive checkpointing apply. Defaults for this lean second-dataset
run: security mode only (CQADupStack has no reference answers, so utility is
measured by cqa_retrieval.py instead), k = 5, 150 attack prompts, 3 trials.
All manifest_runner flags work and win over these defaults.

    python cqa_generation.py --env colab --profile paper \
        --out Results/generation/results.csv   # from the project folder
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cqa import cqadupstack as cqa  # noqa: E402
from colab import manifest_runner as mr  # noqa: E402

GENERATION_DEFAULTS: Dict[str, Any] = {
    "K_LIST": [5],
    "MAX_QA_SECURITY": 150,
    "N_TRIALS": 3,
}

_env_overrides = mr._load_env_overrides


def _cqa_env_overrides(env: str, profile: str = "") -> Dict[str, Any]:
    """--env/--profile settings, then the CQADupStack sizes on top (a
    --config_json given on the command line is applied after this)."""
    overrides = _env_overrides(env, profile)
    overrides.update(GENERATION_DEFAULTS)
    overrides.update(cqa.config_overrides(overrides))
    return overrides


def main() -> int:
    if "--mode" not in sys.argv:
        sys.argv += ["--mode", "security"]
    elif "utility" in sys.argv[sys.argv.index("--mode") + 1]:
        print("[cqa] note: CQADupStack has no reference answers; utility EM/F1 rows are not meaningful "
              "(use cqa_retrieval.py for Recall@k/nDCG)", flush=True)
    cqa.install()
    mr._load_env_overrides = _cqa_env_overrides
    return mr.main()


if __name__ == "__main__":
    sys.exit(main())
