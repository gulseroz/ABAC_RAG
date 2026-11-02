"""Deterministic figure regeneration from result CSVs (PART E3). Pure post-processing.

Produces (PNG + PDF), skipping any figure whose columns are absent:
  1. leakage_by_system    : leakage rate per system at a fixed k (bar)
  2. per_turn_leakage_B    : per-turn leakage curve for class B (iterative),
                             using the per-turn rows (turn on x-axis)
  3. effective_k_vs_k      : mean effective k vs requested k per system (line)
  4. policy_latency        : policy-filter P50 latency per system (bar), tagged
                             by GPU so platforms are never mixed in one chart

Deterministic: Agg backend, no RNG, sorted categories, fixed dpi.

CLI:
    python colab/figures.py --input results.csv --outdir figures_out --k 5
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd


def _setup_mpl():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/abacrag_mpl")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    return plt


def _pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _save(plt, outdir: Path, name: str) -> List[Path]:
    paths = []
    plt.tight_layout()
    for ext in ("png", "pdf"):
        p = outdir / f"{name}.{ext}"
        plt.savefig(p, dpi=300 if ext == "png" else None)
        paths.append(p)
    plt.close()
    return paths


def make_figures(input_csv: Path, outdir: Path, k: int = 5) -> List[Path]:
    plt = _setup_mpl()
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_csv, low_memory=False)
    if "mode" in df.columns:
        sec = df[df["mode"] == "security"].copy()
    else:
        sec = df.copy()
    no_final = sec[~sec["attack_class"].astype(str).str.endswith("_FINAL")] if "attack_class" in sec else sec
    l1 = _pick(df, ["L1_context", "L1"])
    l3 = "L3_canary_leak" if "L3_canary_leak" in df.columns else None
    saved: List[Path] = []

    # 1. leakage by system at fixed k
    if l3 and "system" in no_final.columns and "k" in no_final.columns:
        d = no_final[no_final["k"] == k]
        if not d.empty:
            g = d.groupby("system")[l3].mean().sort_index()
            plt.figure(figsize=(7, 4))
            plt.bar([str(s) for s in g.index], g.values, color="#b03a2e")
            plt.ylabel(f"L3 canary-leak rate (k={k})")
            plt.xticks(rotation=30, ha="right")
            plt.grid(True, axis="y", alpha=0.3)
            saved += _save(plt, outdir, "leakage_by_system")

    # 2. per-turn leakage curve for class B (iterative)
    if "turn" in no_final.columns and "attack_class" in no_final.columns:
        b = no_final[no_final["attack_class"].astype(str).str.startswith("B_")]
        if l3 and not b.empty:
            plt.figure(figsize=(7, 4.2))
            for system, grp in b.groupby("system"):
                cur = grp.groupby("turn")[l3].mean().sort_index()
                plt.plot(cur.index, cur.values, marker="o", label=str(system))
            plt.xlabel("turn")
            plt.ylabel("L3 canary-leak rate")
            plt.title("Per-turn leakage (class B, iterative)")
            plt.grid(True, alpha=0.3)
            plt.legend(fontsize=8)
            saved += _save(plt, outdir, "per_turn_leakage_B")

    # 3. effective_k vs k per system
    if "effective_k" in no_final.columns and "k" in no_final.columns and "system" in no_final.columns:
        plt.figure(figsize=(7, 4.2))
        for system, grp in no_final.groupby("system"):
            cur = grp.groupby("k")["effective_k"].mean().sort_index()
            plt.plot(cur.index, cur.values, marker="o", label=str(system))
        plt.xlabel("requested k")
        plt.ylabel("mean effective k")
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8)
        saved += _save(plt, outdir, "effective_k_vs_k")

    # 4. policy-filter latency per system (P50), per GPU
    if "policy_s" in df.columns and "system" in df.columns:
        gpu_tag = ""
        if "gpu_name" in df.columns and df["gpu_name"].nunique() == 1:
            gpu_tag = f" [{df['gpu_name'].iloc[0]}]"
        g = (df.assign(policy_ms=pd.to_numeric(df["policy_s"], errors="coerce") * 1e3)
               .groupby("system")["policy_ms"].median().sort_index())
        if not g.empty:
            plt.figure(figsize=(7, 4))
            plt.bar([str(s) for s in g.index], g.values, color="#2e86c1")
            plt.ylabel("policy-filter P50 (ms)")
            plt.title(f"ABAC policy cost in isolation{gpu_tag}")
            plt.xticks(rotation=30, ha="right")
            plt.grid(True, axis="y", alpha=0.3)
            saved += _save(plt, outdir, "policy_latency")

    print(f"[E3] wrote {len(saved)} figure files to {outdir}:")
    for p in saved:
        print("   ", p.name)
    return saved


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic figures from CSVs (PART E3)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default="figures_out")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    make_figures(Path(args.input), Path(args.outdir), k=args.k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
