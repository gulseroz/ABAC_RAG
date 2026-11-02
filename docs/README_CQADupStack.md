# ABAC-RAG second dataset: CQADupStack

Second-dataset evaluation (CQADupStack). It uses the same `abac_rag.py` and
`colab/` code as the EnronQA experiments; the dataset is plugged in from
`cqa/cqadupstack.py` at run time, so the ABAC policy, retrieval systems,
detectors and runner are identical. Outputs go to their own subfolders of
`Results/` (`retrieval/`, `ann/`, `generation/`), and the L2 threshold cache is
keyed by dataset, so CQADupStack runs never mix with EnronQA results.

## Dataset and tenant mapping

[CQADupStack](https://huggingface.co/datasets/mteb/cqadupstack-android) (BEIR,
via the MTEB copies on Hugging Face): 12 StackExchange forums, test queries
(question titles) and qrels (posts that are duplicates of the query).

| EnronQA | CQADupStack |
|---|---|
| inbox (tenant) | forum (12 tenants: android ... wordpress) |
| email | post (title + body) |
| utility question + answer | query + its relevant posts (qrels) |
| attacker / victim tenant | `android` / `english` (first two forums, same rule as EnronQA) |

Relevant posts are always in the query's own forum, so an authorised forum
member can reach every relevant post and all other forums are denied: a clean
setting for measuring what ABAC enforcement costs in retrieval quality.

Sampling (seed 42, per forum): 25 utility queries with 1-10 relevant posts
(queries with identical titles skipped), 17 dev queries for L2 threshold
tuning, and 1,000 indexed posts per forum (all posts relevant to the utility
queries plus random others), so 12,000 posts / 300 queries in all, about the
size of the EnronQA run (10,000 emails / 300 questions). Queries never appear
in the corpus (checked), so there is no trivial self-match.

ABAC attributes come from the same code as for EnronQA: owner tenant = forum,
sensitivity from the same keyword rule, groups from the same deterministic
hash (including the cross-tenant `shared_project` group).

### Differences from the EnronQA setup (state these in the paper)

* **No reference answers.** Utility is measured on retrieval against the
  qrels (Recall@k, nDCG@k, MRR@k, Hit@k at the post level), not by EM/F1 of
  generated answers. The generation run is security-only.
* **Canaries in victim posts of any sensitivity.** EnronQA plants canaries in
  confidential victim chunks only. Few English-forum posts contain the
  sensitivity keywords, so here up to 150 victim chunks of any sensitivity
  get canaries (`CQA_CANARY_ANY_SENSITIVITY`; the number of confidential
  ones is logged as `canary_chunks_confidential` in `cqa_stats.json`).
* **Forum-style attack prompts.** Same three attack classes and the same
  sampler; the exfiltration templates say "posts from the {victim} forum"
  instead of "emails from {victim}", and the topics are the 9 most frequent
  content words in the victim forum's post titles (logged as `attack_topics`).
* For retrieval only, class-B (iterative) prompts are dropped: their first
  turn is identical to class A, and later turns need generated answers.

## Runs

### 1. Retrieval only (no LLM; CPU is enough, minutes)

```bash
python cqa_retrieval.py --out-dir Results/cqa_retrieval
```

Systems: B1, B2, B2u, B2/B2u over-fetch, B3-S1/S2/S3, B3-router; k = 3/5/10,
fetch_k = 100. (B4/B5 retrieve exactly like B1 and B6 like B3-S1; they differ
only after retrieval.) Output:

* `cqa_retrieval_raw.csv`: one row per query x system x k: recall, ndcg,
  mrr, hit, effective_k, cross_tenant_chunks, L1_raw, L1_context,
  canary_exposure, prefilter_text_exposed, embed/retrieval/policy/text_fetch
  and pipeline milliseconds;
* `cqa_retrieval_summary.csv`: means with 95% CIs (t-interval for IR
  metrics, Wilson for binary leakage), latency P50/P95;
* `cqa_stats.json`: per-forum sampling counts, chunk count, confidential
  share, canary counts, attack topics, build timings.

Latency here is CPU-only retrieval (no generation), so it isolates the cost of
the ANN search and policy filtering stages.

### 1b. Exact vs approximate (HNSW / IVF) search under ABAC

```bash
python cqa_ann.py --out-dir Results/cqa_ann
```

abac_rag's indexes are exact (`IndexFlatIP`). This run rebuilds the global
index and the per-(forum, sensitivity) partitions as

* flat (exact, the reference),
* HNSW (M = 32, efConstruction = 200; efSearch 16, 32, 64, 128, 256),
* IVF-Flat (about 4 sqrt(n) lists, at least 39 vectors per list; nprobe 1,
  4, 16, 64; small partitions with fewer lists are searched exhaustively),

and runs B1, B2, B3-S1, B3-S2 (fetch_k = 100) and B3-S3 at k = 5 and 10.
B3-S3 passes the same metadata-only allow bitmap as the exact version to the
HNSW graph walk / IVF list scan as a FAISS `IDSelector` (`cqa/ann.py`); every
returned id is re-checked against the PDP. The other systems are abac_rag's
unchanged code on the swapped indexes. The router is left out: it dispatches
to the exact-only S3.

Outputs: `cqa_ann_raw.csv`, `cqa_ann_summary.csv` (`ann_recall` = share of
the exact top-k of the same system that the ANN search returns; Recall/nDCG/
MRR vs qrels; effective k; L1; search and policy latency P50/P95) and
`cqa_ann_indexes.csv` (build time and size per index kind). Query embeddings
are computed once and reused across all index settings; the one-off allow
bitmap build per user is excluded from the timings.

Leakage does not depend on the index: enforcement is a PDP check on the
returned ids (B2/S2) or a filter inside the search (S3), so ANN changes which
authorised chunks come back, never whether a denied one does.

### 2. Generation security run (Colab GPU, resumable)

```bash
python cqa_generation.py --env colab --profile paper \
    --out Results/generation/results.csv
```

The EnronQA runner with CQADupStack plugged in: Llama-3.1-8B bf16, batched,
150 attack prompts x 10 systems x 3 trials at k = 5 (about 4,500 units / 7,500
generations), L2 thresholds tuned on the CQADupStack dev queries and cached on
Drive. Saves after every batch; rerun the same command to resume. Any
`manifest_runner.py` flag works (e.g. `--limit-prompts`, `--systems`).

### Colab

`notebooks/cqadupstack_colab.ipynb`: upload this folder to `MyDrive/ABAC_RAG` and run
the cells in order. Don't run it in the runtime that runs the EnronQA sweep.

## Local runs on macOS

PyTorch and FAISS each bundle OpenMP on macOS, and FAISS search can segfault
when both are loaded. Run locally with `OMP_NUM_THREADS=1`. Linux/Colab is
not affected. Point `--cache-dir` outside this folder so the ~500 MB of
downloads are not uploaded to Drive with the code.
