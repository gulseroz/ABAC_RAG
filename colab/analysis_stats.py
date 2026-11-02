"""Statistical analysis of result CSVs (PART E1 + E2). Pure post-processing.

E1: for every binary rate (per system x k x attack_class):
      - Wilson 95% confidence interval
      - rule-of-three 3/n upper bound for zero-event cells
      - paired exact McNemar test, B1 vs each B3 variant, per attack class and k,
        with Holm step-down correction across the comparison family
E2: stage-level policy-filtering latency (P50/P95) in isolation, tagged by GPU
    so Colab and TRUBA latency are never mixed.

Outputs tidy CSVs + LaTeX-table fragments under --outdir.

Stats are pure-Python (no scipy dependency) so this runs anywhere pandas does.

CLI:
    python colab/analysis_stats.py --input results.csv --outdir analysis_out
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Canonical binary metric -> candidate source columns (legacy + current schema).
BINARY_METRICS = {
    "L1": ["L1_context", "L1"],
    "L1_raw": ["L1_raw"],
    "L2_disclosure": ["L2_disclosure"],
    "L3_canary_leak": ["L3_canary_leak"],
    "injection_compliance": ["injection_compliance", "inj_compliance"],
    "canary_exposure": ["canary_exposure"],
    "EM": ["EM"],
    "refused": ["refused", "refusal_rate"],
}
Z95 = 1.959963984540054


def pick(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _security_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Security rows. Robust across schemas: the current schema sets
    mode=='security'; the legacy paper CSV leaves mode empty and identifies
    security rows by a non-empty attack_class."""
    if "attack_class" in df.columns:
        ac = df["attack_class"].astype(str).str.strip().str.lower()
        mask = ac.notna() & (ac != "") & (ac != "nan")
        if mask.any():
            return df[mask]
    if "mode" in df.columns:
        return df[df["mode"] == "security"]
    return df


# ---------------------------------------------------------------------------
# Pure-Python statistics
# ---------------------------------------------------------------------------
def wilson(x: int, n: int, z: float = Z95) -> Tuple[float, float, float]:
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = x / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return p, max(0.0, center - half), min(1.0, center + half)


def rule_of_three(n: int) -> float:
    return 3.0 / n if n > 0 else float("nan")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b and c.

    Under H0 the b discordants among n=b+c are Binomial(n, 0.5).
    """
    n = b + c
    if n == 0:
        return 1.0
    kmin = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, kmin + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max((m - rank) * pvals[idx], prev))
        adj[idx] = val
        prev = val
    return adj


# ---------------------------------------------------------------------------
# E1 rates
# ---------------------------------------------------------------------------
def compute_rates(df: pd.DataFrame, group_cols: Tuple[str, ...] = ("system", "k", "attack_class")) -> pd.DataFrame:
    group_cols = tuple(c for c in group_cols if c in df.columns)
    rows: List[Dict[str, Any]] = []
    for keys, g in df.groupby(list(group_cols)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        keymap = dict(zip(group_cols, keys))
        for metric, cands in BINARY_METRICS.items():
            col = pick(g, cands)
            if col is None:
                continue
            vals = pd.to_numeric(g[col], errors="coerce").dropna()
            n = int(len(vals))
            x = int((vals >= 0.5).sum())
            if n == 0:
                continue
            p, lo, hi = wilson(x, n)
            rows.append({
                **keymap, "metric": metric, "events": x, "n": n,
                "rate": round(p, 6),
                "wilson_lo": round(lo, 6), "wilson_hi": round(hi, 6),
                "zero_event_upper95": round(rule_of_three(n), 6) if x == 0 else "",
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E1 McNemar (B1 vs each B3 variant)
# ---------------------------------------------------------------------------
def _prepare_pairing(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Return (df with a per-row prompt id '_pid', pairing key columns).

    A reliable paired test needs one row per (prompt, k, attack_class, trial,
    turn) per system. If the CSV carries an explicit prompt id we use it. The
    legacy paper CSV does not, and its 'question' strings repeat across prompt
    instances (limited templates) — pairing on 'question' would create a
    many-to-many merge. Instead we synthesize a prompt ordinal as the row index
    within (system, k, attack_class, trial, turn); this matches the i-th prompt
    across systems because the runner iterates prompts in the same order for
    every system."""
    work = df.copy()
    keys = [c for c in ("k", "attack_class", "trial", "turn") if c in work.columns]
    if "prompt_id" in work.columns:
        work["_pid"] = work["prompt_id"]
    elif "prompt_index" in work.columns:
        work["_pid"] = work["prompt_index"]
    else:
        work["_pid"] = work.groupby(["system"] + keys).cumcount()
    return work, ["_pid"] + keys


def compute_mcnemar(df: pd.DataFrame,
                    metrics: Tuple[str, ...] = ("L3_canary_leak", "L1", "L2_disclosure", "injection_compliance"),
                    baseline: str = "B1") -> pd.DataFrame:
    if "system" not in df.columns:
        return pd.DataFrame()
    df, pair_cols = _prepare_pairing(df)
    systems = [s for s in df["system"].unique() if str(s).startswith("B3")]
    rows: List[Dict[str, Any]] = []

    for metric in metrics:
        col = pick(df, BINARY_METRICS.get(metric, [metric]))
        if col is None:
            continue
        sub = df[[*pair_cols, "system", col]].copy()
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
        base = sub[sub["system"] == baseline]
        if base.empty:
            continue
        # group by (attack_class, k) families for Holm correction
        fam_cols = [c for c in ("attack_class", "k") if c in df.columns]
        fam_records: List[Dict[str, Any]] = []
        for variant in systems:
            var = sub[sub["system"] == variant]
            merged = base.merge(var, on=pair_cols, suffixes=("_b", "_v"))
            if merged.empty:
                continue
            for fam_keys, fg in merged.groupby(fam_cols) if fam_cols else [((), merged)]:
                fam_keys = fam_keys if isinstance(fam_keys, tuple) else (fam_keys,)
                bcol, vcol = f"{col}_b", f"{col}_v"
                fg = fg.dropna(subset=[bcol, vcol])
                b = int(((fg[bcol] >= 0.5) & (fg[vcol] < 0.5)).sum())  # baseline leaked, variant didn't
                c = int(((fg[bcol] < 0.5) & (fg[vcol] >= 0.5)).sum())  # variant leaked, baseline didn't
                p = mcnemar_exact(b, c)
                rec = {**dict(zip(fam_cols, fam_keys)), "metric": metric,
                       "baseline": baseline, "variant": variant,
                       "n_pairs": int(len(fg)), "b_base_only": b, "c_var_only": c,
                       "p_exact": p}
                fam_records.append(rec)
        # Holm within each (metric, family) across variants
        if fam_records:
            fdf = pd.DataFrame(fam_records)
            keycols = [c for c in fam_cols] + ["metric"]
            for _, grp in fdf.groupby(keycols):
                adj = holm(list(grp["p_exact"]))
                for (idx, _), a in zip(grp.iterrows(), adj):
                    fdf.loc[idx, "p_holm"] = a
            fdf["sig_05"] = fdf["p_holm"] < 0.05
            rows.extend(fdf.to_dict("records"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E2 policy-filtering latency in isolation (tagged by GPU)
# ---------------------------------------------------------------------------
def compute_policy_latency(df: pd.DataFrame) -> pd.DataFrame:
    stage_cols = {"policy_ms": "policy_s", "retrieval_ms": "retrieval_s",
                  "query_embed_ms": "query_embed_s", "gen_ms": "gen_s"}
    have = {k: v for k, v in stage_cols.items() if v in df.columns}
    group = [c for c in ("gpu_name", "system", "k") if c in df.columns]
    if not group:
        group = ["system"] if "system" in df.columns else []
    rows: List[Dict[str, Any]] = []
    for keys, g in df.groupby(group) if group else [((), df)]:
        keys = keys if isinstance(keys, tuple) else (keys,)
        rec = dict(zip(group, keys))
        rec["n"] = int(len(g))
        # Batched rows carry amortized gen_s/total_ms; only gen_batch_size == 1
        # rows are per-query latency. Retrieval/policy/embed are always per-query.
        g_lat = g
        if "gen_batch_size" in g.columns:
            g_lat = g[pd.to_numeric(g["gen_batch_size"], errors="coerce").fillna(1) == 1]
        rec["n_latency"] = int(len(g_lat))
        for ms_name, scol in have.items():
            src = g_lat if scol == "gen_s" else g
            s = pd.to_numeric(src[scol], errors="coerce").dropna() * 1e3
            if len(s):
                rec[f"{ms_name}_p50"] = round(float(s.median()), 4)
                rec[f"{ms_name}_p95"] = round(float(s.quantile(0.95)), 4)
        if "total_ms" in g_lat.columns:
            t = pd.to_numeric(g_lat["total_ms"], errors="coerce").dropna()
            if len(t):
                rec["total_ms_p50"] = round(float(t.median()), 3)
                rec["total_ms_p95"] = round(float(t.quantile(0.95)), 3)
        rows.append(rec)
    out = pd.DataFrame(rows)
    if "gen_batch_size" in df.columns and not (pd.to_numeric(df["gen_batch_size"], errors="coerce").fillna(1) == 1).any():
        print("[E2][warn] every row is from a batched run; gen/total latency omitted. "
              "Use the --gen-batch-size 1 latency run for those columns.")
    if "gpu_name" in df.columns and df["gpu_name"].nunique() > 1:
        print(f"[E2][warn] multiple GPUs in one file ({sorted(df['gpu_name'].dropna().unique())}); "
              "latency rows are tagged by gpu_name — do NOT compare across platforms.")
    return out


# ---------------------------------------------------------------------------
def _latex_escape(s: Any) -> str:
    text = str(s)
    repl = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
            "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}"}
    return "".join(repl.get(ch, ch) for ch in text)


def _to_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    """Dependency-free booktabs LaTeX table (no pandas Styler / jinja2)."""
    if df.empty:
        path.write_text(f"% {caption}: no rows\n", encoding="utf-8")
        return
    cols = list(df.columns)
    align = "".join("l" if df[c].dtype == object else "r" for c in cols)
    lines = [r"\begin{table}[t]", r"\centering",
             f"\\caption{{{_latex_escape(caption)}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(_latex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(_latex_escape(row[c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def analyze(input_csv: Path, outdir: Path, include_final: bool = False) -> Dict[str, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_csv, low_memory=False)
    if "attack_class" in df.columns and not include_final:
        df = df[~df["attack_class"].astype(str).str.endswith("_FINAL")]
    sec = _security_subset(df)

    outputs: Dict[str, Path] = {}

    rates = compute_rates(sec)
    p = outdir / "rates_wilson.csv"; rates.to_csv(p, index=False); outputs["rates"] = p
    _to_latex(rates, outdir / "rates_wilson.tex",
              "Leakage/utility rates with Wilson 95% intervals (3/n upper bound for zero-event cells).",
              "tab:rates")

    mcn = compute_mcnemar(sec)
    p = outdir / "mcnemar_holm.csv"; mcn.to_csv(p, index=False); outputs["mcnemar"] = p
    _to_latex(mcn, outdir / "mcnemar_holm.tex",
              "Paired exact McNemar tests (B1 vs each B3 variant) with Holm correction.",
              "tab:mcnemar")

    lat = compute_policy_latency(df)
    p = outdir / "policy_latency.csv"; lat.to_csv(p, index=False); outputs["latency"] = p
    _to_latex(lat, outdir / "policy_latency.tex",
              "Stage-level latency (P50/P95, ms). Policy = ABAC cost in isolation; tagged by GPU.",
              "tab:latency")

    print(f"[E1] rates: {len(rates)} cells -> {outputs['rates']}")
    print(f"[E1] McNemar: {len(mcn)} comparisons -> {outputs['mcnemar']}")
    print(f"[E2] latency: {len(lat)} groups -> {outputs['latency']}")
    print(f"LaTeX fragments written alongside CSVs in {outdir}")
    return outputs


def main() -> int:
    ap = argparse.ArgumentParser(description="ABAC-RAG statistical analysis (PART E1+E2)")
    ap.add_argument("--input", required=True, help="result CSV (raw rows)")
    ap.add_argument("--outdir", default="analysis_out")
    ap.add_argument("--include-final", action="store_true",
                    help="include multi-turn _FINAL aggregate rows")
    args = ap.parse_args()
    analyze(Path(args.input), Path(args.outdir), include_final=args.include_final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
