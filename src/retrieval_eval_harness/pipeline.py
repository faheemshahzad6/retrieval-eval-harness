"""Run all four stages on one dataset and collect metrics, latencies and the failure view."""

import resource
import sys
import time
from statistics import median

import torch

from . import config
from .data import Dataset
from .failures import breakdown
from .fusion import rrf
from .metrics import aggregate, per_query
from .retrievers import BM25Retriever, DenseRetriever, Reranker, timed

WARMUP_QUERIES = 3


def peak_rss_gb() -> float:
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss / 1e6


def gpu_alloc_gb(device: str) -> float:
    return torch.mps.driver_allocated_memory() / 1e9 if device == "mps" else 0.0


def run_dataset(ds: Dataset, device: str, log=print) -> tuple[dict, dict]:
    """Return (result summary, ranked runs per stage)."""
    build = {}
    gpu_peak = 0.0

    t0 = time.perf_counter()
    bm25 = BM25Retriever(ds.doc_ids, ds.doc_texts)
    build["bm25_index_s"] = time.perf_counter() - t0
    log(f"  bm25 index: {build['bm25_index_s']:.1f} s")

    t0 = time.perf_counter()
    dense = DenseRetriever(ds.doc_ids, ds.doc_texts, device)
    build["dense_index_s"] = time.perf_counter() - t0
    gpu_peak = max(gpu_peak, gpu_alloc_gb(device))
    log(f"  dense index (load + embed corpus): {build['dense_index_s']:.1f} s")

    t0 = time.perf_counter()
    reranker = Reranker(ds.doc_ids, ds.doc_texts, device)
    build["reranker_load_s"] = time.perf_counter() - t0

    qids = list(ds.queries)
    for qid in qids[:WARMUP_QUERIES]:
        q = ds.queries[qid]
        reranker.rerank(q, rrf([bm25.search(q, 10), dense.search(q, 10)]), 10)

    runs = {s: {} for s in config.STAGES}
    lat = {s: [] for s in config.STAGES}
    t_queries = time.perf_counter()
    for n, qid in enumerate(qids, start=1):
        q = ds.queries[qid]
        b, tb = timed(bm25.search, q, config.CANDIDATE_DEPTH, device="cpu")
        d, td = timed(dense.search, q, config.CANDIDATE_DEPTH, device=device)
        h, th = timed(lambda x, y: rrf([x, y], config.RRF_K, config.CANDIDATE_DEPTH), b, d)
        r, tr = timed(reranker.rerank, q, h, config.RERANK_DEPTH, device=device)
        runs["bm25"][qid], runs["dense"][qid], runs["hybrid"][qid] = b, d, h
        runs["hybrid_rerank"][qid] = r
        # Pipeline latency: the hybrid runs both retrievers one after the other, then fuses.
        lat["bm25"].append(tb)
        lat["dense"].append(td)
        lat["hybrid"].append(tb + td + th)
        lat["hybrid_rerank"].append(tb + td + th + tr)
        if n % 200 == 0:
            gpu_peak = max(gpu_peak, gpu_alloc_gb(device))
            log(f"  {n}/{len(qids)} queries")
    build["query_loop_s"] = time.perf_counter() - t_queries
    gpu_peak = max(gpu_peak, gpu_alloc_gb(device))

    stages = {}
    for s in config.STAGES:
        pq = per_query(runs[s], ds.qrels)
        fb = breakdown(runs[s], ds.qrels, depth=config.CANDIDATE_DEPTH)
        stages[s] = {
            "metrics": aggregate(pq),
            "latency_ms": {
                "median": 1000 * median(lat[s]),
                "p95": 1000 * sorted(lat[s])[int(0.95 * (len(lat[s]) - 1))],
            },
            "failures": fb["counts"],
            "per_query": {
                q: {**pq[q], "bucket": fb["per_query"][q]} for q in sorted(pq)
            },
        }
    summary = {
        "corpus_docs": len(ds.doc_ids),
        "queries": len(qids),
        "relevant_labels": sum(sum(1 for g in d.values() if g > 0) for d in ds.qrels.values()),
        "timings_s": build,
        "peak_rss_gb": peak_rss_gb(),
        "peak_gpu_alloc_gb": gpu_peak,
        "stages": stages,
    }
    return summary, runs
