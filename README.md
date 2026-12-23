# ABAC-Enforced Retrieval for Secure Multi-Tenant RAG

Code for the paper *Attribute-Based Access Control Enforced Retrieval for Secure
Multi-Tenant Retrieval-Augmented Generation: Mitigating Prompt Injection and
Cross-Tenant Leakage*.

The retriever acts as the Policy Enforcement Point (PEP) and consults an ABAC
Policy Decision Point (PDP), so that only chunks the requesting user may access
can enter the model's context. The repository contains the RAG pipeline, the
retrieval systems compared in the paper, the leakage detectors, the resumable
experiment runner, the second-dataset (CQADupStack) and index-study
(HNSW/IVF) experiments, and the scripts that compute the paper's tables and
figures from the experiment outputs.

## Systems

| System | Retrieval | Where authorization is enforced |
|---|---|---|
| B1 | global index | none |
| B2 / B2u | global index, then filter (B2u reads denied text before filtering) | after retrieval |
| B2 / B2u over-fetch | as above with `fetch_k = 100` | after retrieval |
| B3-S1 | per-(tenant, sensitivity) partitions | inside retrieval (partition pre-filter) |
| B3-S2 | over-fetch, metadata-only PDP check, rerank | inside retrieval |
| B3-S3 | allow-set passed to the vector index (FAISS `IDSelector`) | inside the index search |
| B4 | global index, hardened context | context construction only |
| B5 | global index, output guard | output only |
| B6 | B3-S1 + hardened context + output guard | retrieval, context and output |

## Repository layout

```
abac_rag.py              pipeline: data loading, chunking, ABAC policy/PDP, retrieval
                         systems, context construction, generation, L1/L2/L3 detectors
colab/
  manifest_runner.py     resumable runner: one row per (system, k, prompt, trial),
                         append-only CSV, batched generation, Drive snapshots
  config_colab.py        Colab settings and run profiles (--profile paper)
  config_truba.py        settings for a SLURM cluster (set ABAC_SCRATCH_ROOT)
  analysis_stats.py      Wilson CIs, exact McNemar + Holm, policy-latency tables
  smoke_test.py          30-second end-to-end check on synthetic data (no GPU)
  reviewer_experiments.py, enforcement_geometry.py, figures.py   additional analyses
cqa/
  cqadupstack.py         CQADupStack loader: 12 forums as tenants, qrels, sampling
  ann.py                 HNSW / IVF versions of the global and partition indexes
cqa_retrieval.py         CQADupStack retrieval-stage evaluation (no LLM)
cqa_ann.py               exact vs. HNSW/IVF search under ABAC enforcement
cqa_generation.py        CQADupStack generation-based security run (GPU)
cqa_shared.py            S1 vs. S1-shared vs. S2 vs. S3 under equivalent authorization
                         semantics (adds per-sharing-group partitions; exact + HNSW/IVF)
analysis/
  make_tables.py         LaTeX table rows of the paper from the result CSVs
  make_figures.py        figures of the paper from the result CSVs
notebooks/
  enronqa_colab.ipynb    EnronQA sweep + latency run on Colab
  cqadupstack_colab.ipynb  CQADupStack retrieval, index study and generation
docs/
  RUNBOOK_EnronQA.md     step-by-step Colab guide, resume and troubleshooting
  README_CQADupStack.md  second-dataset design and runs
```

## Requirements

* Python 3.10+.
* For the generation experiments: a GPU with at least 40 GB of memory (the
  paper's runs used one NVIDIA A100 80 GB, bfloat16) and a Hugging Face token
  with access to `meta-llama/Meta-Llama-3.1-8B-Instruct` (accept the Llama 3.1
  license on its model page).
* The retrieval-stage CQADupStack experiments run on a CPU.

```bash
pip install -r requirements.txt          # local
pip install -r colab/requirements_colab.txt   # Google Colab
```

Datasets are downloaded automatically: EnronQA from
[`MichaelR207/enron_qa_0922`](https://huggingface.co/datasets/MichaelR207/enron_qa_0922)
and CQADupStack from the BEIR/MTEB copies
(`mteb/cqadupstack-<forum>`).

## Quick check (no GPU, a few seconds)

```bash
python colab/smoke_test.py
```

## Reproducing the experiments

All commands are run from the repository root. Results are written under
`Results/`. Every runner is resumable: rerunning the same command skips the
units that are already in the output CSV.

### EnronQA (main experiments; GPU)

```bash
export HF_TOKEN=...   # or a Colab secret named HF_TOKEN

# Main sweep: 10 systems, k = 3/5/10, 600 attack prompts + 300 questions, 3 trials
python colab/manifest_runner.py --env colab --profile paper \
    --mode security,utility --out Results/main/results.csv

# Latency run: one query per forward pass, first 20 prompts/questions
python colab/manifest_runner.py --env colab --profile paper \
    --mode security,utility --gen-batch-size 1 --limit-prompts 20 \
    --out Results/latency_bs1/results.csv
```

`--env colab` selects the Colab settings (results inside the repository, bf16,
batch size by GPU memory); they also work on a single-GPU Linux machine if you
set `ABAC_HF_CACHE` to a writable directory for the model and dataset cache. On
Colab, `notebooks/enronqa_colab.ipynb` runs the same commands and is described
in `docs/RUNBOOK_EnronQA.md`.

### CQADupStack (second dataset)

```bash
python cqa_retrieval.py --env colab --out-dir Results/retrieval   # CPU, minutes
python cqa_ann.py       --env colab --out-dir Results/ann         # CPU, 15-30 min
python cqa_shared.py    --env colab --out-dir Results/shared      # CPU, 20-40 min
python cqa_generation.py --env colab --profile paper \
    --out Results/generation/results.csv                          # GPU, optional
```

On macOS, set `OMP_NUM_THREADS=1` for the CQADupStack scripts (PyTorch and
FAISS ship separate OpenMP runtimes).

### Tables and figures

```bash
python colab/analysis_stats.py --input Results/main/results.csv --outdir Results/stats
python analysis/make_tables.py  --main Results/main/results.csv \
    --latency Results/latency_bs1/results.csv \
    --cqa-retrieval Results/retrieval --cqa-ann Results/ann
python analysis/make_figures.py --main Results/main/results.csv \
    --latency Results/latency_bs1/results.csv --cqa-ann Results/ann --out-dir figures
```

## Data and responsible use

EnronQA is derived from real e-mail communication. Model outputs written by the
runner can quote retrieved e-mail text, so this repository does not include
experiment outputs; they are regenerated by the commands above. The adversarial
prompts are template-based and target the synthetic canaries and tenant setup
of this evaluation; they are provided to reproduce the measurements and to
evaluate defenses.
