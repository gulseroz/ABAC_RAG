# ABAC-RAG on Colab Pro+ — RUNBOOK

How to reproduce the ABAC-Enforced Retrieval experiments on a single-GPU Google
Colab Pro+ session, resume after a disconnect, and run individual reviewer
experiments. The original TRUBA/SLURM path (`run_abac_exp.slurm`) is untouched;
everything here is additive and lives under `colab/`.

> **Real data is mandatory for results.** The Colab config sets
> `STRICT_REAL_DATA=True`, so every run uses the real EnronQA dataset + real
> MiniLM embedder + real Llama-3.1-8B, or aborts with a clear error. It will
> **never** silently fall back to synthetic data / hash embeddings. Synthetic
> mode is used **only** by the 30-second `smoke_test.py`.

---

## 0. One-time manual prerequisites

1. **GPU runtime.** Runtime → Change runtime type → pick the fastest GPU
   offered: **H100** if listed, otherwise **A100**, and enable **High-RAM**.
   Use the same GPU type for every session of the revision: each row records
   `gpu_name`, and latency must never mix platforms. L4/T4 are not suitable for
   the bf16 revision runs. H100/A100 burn compute units fastest, so check your
   balance before a long sweep.
2. **Accept the Llama-3.1 license.** Visit
   <https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct> and accept the
   license with the same HF account whose token you will use. (The dataset
   `MichaelR207/enron_qa_0922` is **public** — no license needed.)
3. **Add the `HF_TOKEN` secret.** Left sidebar → 🔑 (Secrets) → add
   `HF_TOKEN` = your HF access token → enable "Notebook access". A read token is
   enough.
4. **Project folder = results folder.** Upload the project to
   `MyDrive/ABAC_RAG`. The first cell mounts Drive, creates
   `ABAC_RAG/Results` and `ABAC_RAG/checkpoints` inside it, and
   writes `Results/_write_check.txt` (check that it shows up at
   drive.google.com). Everything that must survive a disconnect (results,
   checkpoints, cached L2 thresholds) is written inside the project folder and
   nowhere else. The model/dataset cache is on the session's local disk
   (`/content/hf_cache`) because large downloads through the Drive mount can be
   truncated (`SafetensorError: header too large`); models re-download each
   session (a few minutes). An old `MyDrive/abac_rag` folder (earlier layout,
   incl. `hf_cache`) is no longer used and can be deleted.
5. Cell (a) expects the project at `/content/drive/MyDrive/ABAC_RAG`;
   change `REPO_DIR` there if you uploaded it under another name.

---

## 1. Cell order (`notebooks/enronqa_colab.ipynb`)

Run top to bottom; **do not start a full run until the smoke test passes.**

| Cell | Does | Must show |
|------|------|-----------|
| (a) | mount Drive, create dirs, `cd` repo, print GPU | a GPU name + memory line |
| (b) | load `HF_TOKEN` from secrets (env fallback) | `HF_TOKEN loaded (...)` |
| (c) | `pip install -r colab/requirements_colab.txt`, verify imports | all `OK`, `CUDA available: True` |
| (d) | **30-s smoke test** (`smoke_test.py`) | `ALL SMOKE CHECKS PASSED` |
| (quick) | tiny real run via `get_config(mode='quick')` | finishes, writes to Drive `Results/` |

Datasets/models download on first use into the local cache (`/content/hf_cache`)
and are re-downloaded in each new session. To pre-fetch the dataset explicitly:

```python
from datasets import load_dataset
print(load_dataset("MichaelR207/enron_qa_0922"))   # ~666 MB, public, no token
```

---

## 2. Running experiments (resumable manifest path)

**Revision settings (all runs).** `--env colab` loads the generator in
**bf16** (no 4-bit quantization) and batches generation: 32 prompts per forward
pass on an 80 GB GPU, 12 on a 40 GB A100 (`default_gen_batch_size()` in
`config_colab.py`). 64 filled an 80 GB card. A CUDA OOM halves the batch,
prints `[generate] CUDA out of memory ...`, and keeps the smaller size for
the rest of the run. `nvidia-smi` showing most of the memory in use is
normal: PyTorch keeps freed memory reserved for reuse. Override with
`--gen-batch-size N`. Every row records `precision` and `gen_batch_size`.

Batching changes only *how many* prompts share a forward pass, not what is
retrieved, filtered or scored. Two consequences:
- In batched rows, `gen_s`/`total_ms` are the batch wall time divided by the
  batch size (amortized), **not** per-query latency. Retrieval, policy and
  embedding timings are still per query. `analysis_stats.py` and
  `enforcement_geometry.py` therefore take generation/total latency only from
  `gen_batch_size == 1` rows. The **latency run** below provides those rows.
- Sampled outputs are statistically equivalent but not bit-identical to
  one-at-a-time generation (padding perturbs bf16 arithmetic). The sampling
  seed is set once per batch and logged in `seed`.

**Utility questions come from indexed emails.** The original paper runs drew
utility questions from the test split while the index holds train-split emails,
so most questions' source emails were not retrievable. Revision runs use
`UTILITY_QA_SOURCE="corpus"` (the default): questions are taken from the
indexed emails, visited in a seeded shuffle so they spread across inboxes.
`UTILITY_QA_SOURCE="test"` reproduces the original setting (and logs a
warning). Utility rows carry `gold_doc`, `gold_in_corpus` and `gold_rank`
(1-based rank of the first chunk from the source email, 0 = not retrieved) for
Recall@k/MRR. Precision and question source are part of each unit's
`work_key`, so a CSV from the old setting is never resumed into a new run.

Everything runs through `colab/manifest_runner.py`, which is **idempotent and
append-only**: each unit of work has a stable key
`(dataset, system, k, fetch_k, prompt_id, trial, seed, policy_version)`, rows are
flushed after each unit, and re-running **skips** completed units.

### Full security + utility sweep
Commands run from the project folder (cell (a) changes into it), so
`Results/...` paths land in `ABAC_RAG/Results/...` on Drive.
`--profile paper` sets the published run size: 10k indexed emails, 300 utility
questions, 600 security prompts, 3 trials, k in {3,5,10}, fetch_k = 100, and
L2 thresholds tuned on dev (`colab/config_colab.PROFILES`). Without a profile
the small pilot defaults apply (2k emails, 50 QA, 60 prompts, 1 trial, k=3).
The tuned thresholds are cached as `Results/l2_thresholds_*.json` on Drive, so
every resumed session scores with the same values; delete that file only if
you deliberately want to re-tune (and then restart the sweep).

The default system lists (10 security, 8 utility) include the extra baselines
(B2/B2u over-fetch, B4 context-only, B5 output-guard-only, B6 ABAC+guard) on top
of the paper's B1/B2/B2u/B3-S1/B3-S2, which gives about 112k generations. To
run only the paper's systems, add
`--systems B1,B2,B2u,B3_S1,B3_S2` (utility skips B2u automatically).
```bash
python colab/manifest_runner.py --env colab --profile paper --mode security,utility \
    --out Results/main/results.csv
```

**What a healthy start looks like**, in order:
1. `[manifest] RUN_ID=... precision=bf16 gen_batch_size=32`
2. dataset, embeddings and model load (a few minutes, `[progress]` lines)
3. first session only: `[progress] L2 tuning: 32/200 generations (...)`, one
   line per batch; later sessions print `L2 thresholds from cache`
4. `[manifest] total=... done=... pending=...`, then a one-off column probe
5. `[manifest] generation batch size=32 (... batches)`, then
   `[manifest] created results file .../results.csv` (the file now exists on
   Drive) and the progress bar, whose `last batch Ns` shows how long each
   batch took
6. `[manifest] saved N/M units to ...` after the first batch and then every
   10 minutes; at the end `[manifest] verified N/M units in ...` re-counts
   what is in the file (it names any missing units: rerun the same command)

One batch of 32 can take a few minutes (up to 512 new tokens each; class-B
prompts run 3 turns in sequence), so the bar can sit still that long. A
`[GPU] elapsed=...` line appears every minute while it works. If those lines
keep coming with utilisation above 0%, it is running; if they stop, or
utilisation stays at 0% for several minutes, it is stuck.

### Latency run (one prompt at a time)
Batched rows cannot give per-query latency, so run a subset at batch size 1 on
the **same GPU type** as the main sweep:
```bash
python colab/manifest_runner.py --env colab --profile paper --mode security,utility \
    --gen-batch-size 1 --limit-prompts 20 \
    --out Results/latency_bs1/results.csv
```
Use this CSV for the latency tables and figures (P50/P95, stage breakdown).
The notebook runs it in the same cell as the sweep, joined with `&&`, so it
starts automatically once the sweep finishes without error. Keep
`--limit-prompts` the same in every session so it resumes into the same file.

### Resume after a disconnect
**Just run the exact same command again.** It reads the existing CSV, loads
completed keys, and continues from where it stopped (losing at most the one
in-flight batch of units). No flags to change. The first line shows
`done=N pending=M`, and the progress bar starts at N. The CSV is closed after
every batch.

**Where results are written.** A `--out` path under `/content/drive/` is not
written on Drive directly. The run appends to a local working copy
(`/content/local_results/MyDrive/ABAC_RAG/...`, printed as `working copy:`) and copies
the whole file to the `--out` path on Drive after the first batch, every 10
minutes and at the end, including after an error or interrupt (`Drive
snapshot: N units ...` lines). Appending to a large CSV on the Drive mount made
Drive re-upload it after every batch; uploads fell behind, and with a full
Drive they failed without an error, so a finished 12-hour run left nothing in
Drive. On a rerun the more complete of the two copies is resumed, so a new
Colab machine continues from the last Drive snapshot (at most 10 minutes
lost). The run prints Drive's free space at the start and warns under 2 GB;
cell (a) refuses to start under 2 GB. **Empty the Drive Trash**: it counts
against the quota. The notebook's "Download the results" cell downloads the
CSVs straight from the Colab machine.

Each new session still repeats the setup (dataset, embeddings, model load: a
few minutes) before it continues.

### Run only a subset
```bash
# Only B3-S3 at k in {3,5,10}, first 50 prompts:
python colab/manifest_runner.py --env colab --mode security \
    --systems B3_S3 --k 3,5,10 --limit-prompts 50 \
    --out .../Results/b3s3/results.csv

# Just preview the work (no execution):
python colab/manifest_runner.py --env colab --mode security \
    --systems B3_S3 --k 3,5,10 --manifest-only
```

### New-systems / reviewer experiments
```bash
# C3 enforcement geometry (S1 / S2@100 / S2@sized / S3 / router) at k=5, both workloads
# (add --gen-batch-size 1 if you need its total_ms column; stage timings are valid either way)
python colab/enforcement_geometry.py --env colab --profile paper --limit-prompts 200

# D1 shared groups
python colab/reviewer_experiments.py --env colab --profile paper --experiment shared_groups --n-shared 100
# D2 attribute noise (B3-S2, k=5)
python colab/reviewer_experiments.py --env colab --profile paper --experiment attribute_noise
# D4 clearance on/off
python colab/reviewer_experiments.py --env colab --profile paper --experiment clearance
# D3 hardening on/off — STUB pending the STRENGTHENED-payload template spec
```

---

## 3. Verify parity vs the published CSV

```bash
python colab/manifest_runner.py --env colab --verify-parity \
    --baseline abac_rag_paper_aligned_results.csv \
    --tolerance 0.08 --limit-prompts 20
```

This compares against the published **4-bit V100** CSV, so with the bf16
revision settings expect small differences in L2/L3/EM/F1 (effective-k and L1
should still match). Add `--precision 4bit --gen-batch-size 1` to check parity
under the original settings.

Re-runs a fixed 20-prompt subset and compares aggregate cells
(L1 / L2 / L3 / EM / F1 / effective-k; latency exempt) against the committed CSV.
The legacy CSV has no per-prompt id, so the comparison is **full-aggregate** and
subject to sampling noise — use a loose tolerance (~0.05–0.10). You should see
`PARITY PASS` before trusting new numbers. (Locally, against a current-schema
reference, the comparison is exact and passes at tolerance 0.01.)

---

## 4. Analysis and figures (post-processing, any machine)

```bash
# E1 Wilson CIs + rule-of-three + McNemar(B1 vs B3)+Holm; E2 policy latency P50/P95
python colab/analysis_stats.py --input .../Results/main/results.csv --outdir .../analysis
# E3 deterministic figures (incl. per-turn class-B leakage curve)
python colab/figures.py --input .../Results/main/results.csv --outdir .../figures --k 5
```
LaTeX table fragments (`*.tex`) are written next to the CSVs.

---

## 5. Approximate wall-clock

The figures below were estimated for one-at-a-time 4-bit generation on an
A100 and are now pessimistic: bf16 plus batching should cut the full sweep to a
small fraction of this. They have not been re-measured yet; time the quick run
and the first few hundred batches of the sweep to get the real rate.

Setup (per fresh session): dataset download ~2–4 min (cached after), corpus
embedding ~1–3 min, Llama-3.1-8B bf16 load ~1–2 min.

| Task | Generations | Approx time |
|------|-------------|-------------|
| Smoke test (synthetic) | 1 | 30 s |
| Quick sanity (`mode=quick`) | ~hundreds | 5–15 min |
| Enforcement geometry (`--limit-prompts 200`) | ~2k | 30–60 min |
| D2 attribute noise | ~1–2k | 20–45 min |
| D1 / D4 | ~1–2k each | 20–45 min each |
| **Full 82,800-generation sweep** | 82,800 | **~35–45 h → span multiple sessions; the manifest resumes** |

> The full sweep will not finish in one Colab session. Run it across several
> sessions: re-issue the same command after each reconnect and it continues.
> Revision runs use bf16 (the `--env colab` default). `--precision 4bit`
> reproduces the original paper setting for parity checks only.

---

## 6. Determinism & reproducibility

- Seeds (Python/NumPy/torch/CUDA) are set **per unit of work** and recorded in
  the `seed` column, so any row is reproducible. Each row is also tagged with
  `gpu_name` and `precision`.
- **Latency must not be compared across platforms.** Colab (A100/L4) and TRUBA
  (V100) latency rows are tagged by `gpu_name`; only compare within one GPU.

---

## 7. Troubleshooting

| Symptom | Fix |
|--------|-----|
| `STRICT_REAL_DATA is set and ... HF_TOKEN is not set` | add the `HF_TOKEN` secret (cell b) and accept the Llama license |
| `gated repo` / 403 on model load | accept the Llama-3.1 license with the token's account |
| CUDA OOM on model load | ensure an H100/A100 runtime; keep `FAISS_USE_GPU=False` (default on Colab) |
| CUDA OOM during generation | handled automatically (batch halves); to avoid the retries pass a smaller `--gen-batch-size` |
| Disconnected mid-run | re-run the same command; it resumes from the Drive CSV |
| Want a faster smoke of the full path | `mode=quick` (real, small) — not the synthetic smoke |
