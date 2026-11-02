"""Approximate nearest-neighbour (HNSW / IVF) variants of the ABAC indexes.

abac_rag builds every index as IndexIDMap2(IndexFlatIP): exact inner-product
search. This module builds the same structure around FAISS HNSW and IVF
indexes (global index and the per-(tenant, sensitivity) partitions), so the
unchanged retrieval systems run on approximate search:

  * B1 / B2 / B2u / over-fetch / B3-S2 / router search the global index;
  * B3-S1 searches the partition indexes;
  * B3-S3 (predicate pushdown) needs index-specific search parameters, so it
    is reimplemented here: the same metadata-only allow bitmap
    (abac_rag._allow_bitmap) is passed as the IDSelector of an HNSW / IVF
    search. Every returned id is re-checked against the PDP.

The query-time knob (HNSW efSearch, IVF nprobe) is set on all indexes of a
suite with set_knob().
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import abac_rag as ar

HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200


def _faiss():
    import faiss
    ar.faiss = faiss  # abac_rag resolves faiss lazily; make sure it is set
    return faiss


def ivf_nlist(n: int) -> int:
    """~4 sqrt(n) lists, but at least 39 training points per list (FAISS's
    k-means minimum) and at least one list."""
    return max(1, min(int(4 * math.sqrt(n)), n // 39))


class AnnIndex:
    """IndexIDMap2 plus Python references to its inner index (and IVF
    quantizer), which FAISS does not let us attach to the SWIG object.
    Exposes what abac_rag uses: search(), .index and .id_map."""

    def __init__(self, idmap: Any, inner: Any, keep: Tuple[Any, ...] = ()):
        self.idmap = idmap
        self.inner = inner
        self._keep = keep

    @property
    def index(self) -> Any:
        return self.idmap.index

    @property
    def id_map(self) -> Any:
        return self.idmap.id_map

    @property
    def ntotal(self) -> int:
        return int(self.idmap.ntotal)

    def search(self, x: np.ndarray, k: int, **kwargs: Any) -> Any:
        return self.idmap.search(x, k, **kwargs)


def build_index(kind: str, dim: int, ids: List[int], vectors: np.ndarray) -> AnnIndex:
    faiss = _faiss()
    vecs = np.ascontiguousarray(vectors, dtype=np.float32)
    keep: Tuple[Any, ...] = ()
    if kind == "flat":
        inner = faiss.IndexFlatIP(dim)
    elif kind == "hnsw":
        inner = faiss.IndexHNSWFlat(dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
        inner.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    elif kind == "ivf":
        quantizer = faiss.IndexFlatIP(dim)
        inner = faiss.IndexIVFFlat(quantizer, dim, ivf_nlist(len(ids)), faiss.METRIC_INNER_PRODUCT)
        inner.train(vecs)
        keep = (quantizer,)  # the IVF index does not own its quantizer
    else:
        raise ValueError(f"unknown index kind {kind!r}")
    idmap = faiss.IndexIDMap2(inner)
    idmap.add_with_ids(vecs, np.asarray(ids, dtype=np.int64))
    return AnnIndex(idmap, inner, keep)


def build_suite(state: "ar.ExperimentState", kind: str) -> Tuple["ar.RetrieverSuite", Dict[str, Any]]:
    """Global + partition indexes of one kind over the state's chunk vectors."""
    faiss = _faiss()
    chunk_ids = sorted(state.chunk_vecs)
    vectors = np.vstack([state.chunk_vecs[c] for c in chunk_ids])
    t0 = time.perf_counter()
    global_index = build_index(kind, state.dim, chunk_ids, vectors)
    t1 = time.perf_counter()

    part_ids: Dict[Tuple[str, int], List[int]] = {}
    for cid, meta in state.meta_store.items():
        part_ids.setdefault((meta.owner_tenant, int(meta.sensitivity)), []).append(cid)
    partitions = {}
    for key, ids in part_ids.items():
        ids = sorted(ids)
        partitions[key] = build_index(kind, state.dim, ids, np.vstack([state.chunk_vecs[c] for c in ids]))
    t2 = time.perf_counter()

    def nbytes(idx: Any) -> int:
        return int(faiss.serialize_index(idx.idmap).size)

    info = {
        "index": kind,
        "n_vectors": len(chunk_ids),
        "global_build_s": t1 - t0,
        "partition_build_s": t2 - t1,
        "global_mb": nbytes(global_index) / 1e6,
        "partition_mb": sum(nbytes(i) for i in partitions.values()) / 1e6,
        "n_partitions": len(partitions),
        "global_nlist": ivf_nlist(len(chunk_ids)) if kind == "ivf" else "",
        "hnsw_M": HNSW_M if kind == "hnsw" else "",
        "hnsw_efConstruction": HNSW_EF_CONSTRUCTION if kind == "hnsw" else "",
    }
    suite = ar.RetrieverSuite(state.embed_model, state.meta_store, state.text_store,
                              global_index, partitions, state.config)
    suite._ann_kind = kind
    return suite, info


def set_knob(suite: "ar.RetrieverSuite", knob: Optional[int]) -> None:
    """HNSW efSearch / IVF nprobe on every index of the suite (no-op for flat).
    IVF partitions with fewer lists than nprobe are searched exhaustively."""
    kind = suite._ann_kind
    suite._ann_knob = knob
    if kind == "flat":
        return
    for idx in [suite.global_index, *suite.partition_indices.values()]:
        inner = idx.inner
        if kind == "hnsw":
            inner.hnsw.efSearch = int(knob)
        else:
            inner.nprobe = min(int(knob), int(inner.nlist))


def retrieve_S3(suite: "ar.RetrieverSuite", user: "ar.UserAttrs", qvec: np.ndarray, k: int,
                strictness: str, default_deny: bool) -> "ar.RetrievalResult":
    """B3-S3 on the suite's index kind: the allow bitmap filters inside the
    HNSW graph walk / IVF list scan (FAISS IDSelector)."""
    faiss = _faiss()
    meta = suite.meta_store
    view = ar._suite_flat_view(suite)  # ("faiss", inner index, position -> chunk id)
    t_pol0 = time.perf_counter()
    entry = ar._allow_bitmap(suite, view, user, meta, strictness, default_deny)
    t_pol1 = time.perf_counter()

    kind, knob = suite._ann_kind, getattr(suite, "_ann_knob", None)
    if kind == "hnsw":
        params = faiss.SearchParametersHNSW()
        params.efSearch = max(int(knob), int(k))
    elif kind == "ivf":
        params = faiss.SearchParametersIVF()
        params.nprobe = min(int(knob), int(view[1].nlist))
    else:
        params = faiss.SearchParameters()
    params.sel = entry["selector"]

    q = np.asarray(qvec, dtype=np.float32).reshape(1, -1)
    _, inner, id_map = view
    t0 = time.perf_counter()
    _, I = inner.search(q, int(k), params=params)
    t1 = time.perf_counter()
    ids = [int(id_map[p]) for p in I[0] if int(p) != -1]
    if not all(ar.pdp_allow(user, meta[c], strictness=strictness, default_deny_conflicts=default_deny) for c in ids):
        raise AssertionError("ANN B3-S3 returned an unauthorized id")
    return ar.RetrievalResult(retrieved_ids=ids, raw_candidate_ids=ids,
                              retrieval_s=t1 - t0, policy_s=t_pol1 - t_pol0)


def retrieve(system: str, suite: "ar.RetrieverSuite", user: "ar.UserAttrs", qvec: np.ndarray,
             k: int, fetch_k: int, strictness: str, default_deny: bool) -> "ar.RetrievalResult":
    if system == "B3_S3":
        return retrieve_S3(suite, user, qvec, k, strictness, default_deny)
    if system == "B3_router":
        raise ValueError("B3_router routes to abac_rag's flat-only S3; not part of the ANN study")
    return ar.retrieve_for_system(system, suite, user, qvec, k, fetch_k, strictness=strictness)
