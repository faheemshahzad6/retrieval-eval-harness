"""The three model-backed stages: BM25, dense retrieval and cross-encoder reranking.

Each search method handles one query at a time, so the timings are per-query latencies of
a single request, not throughput of a large batch.
"""

import time

import bm25s
import numpy as np
import Stemmer
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from . import config


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _sync(device: str) -> None:
    # MPS runs asynchronously; wait for queued work so timings are honest.
    if device == "mps":
        torch.mps.synchronize()


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores, best first; ties break by lower index."""
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.lexsort((part, -scores[part]))]


class BM25Retriever:
    def __init__(self, doc_ids: list[str], doc_texts: list[str]):
        self.doc_ids = doc_ids
        self.stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize(
            doc_texts, stopwords="en", stemmer=self.stemmer, show_progress=False
        )
        self.model = bm25s.BM25(k1=config.BM25_K1, b=config.BM25_B, method="lucene")
        self.model.index(tokens, show_progress=False)

    def search(self, query: str, k: int) -> list[str]:
        toks = bm25s.tokenize(
            [query], stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False
        )[0]
        ids = self.model.get_tokens_ids(toks)
        if not ids:
            return []
        scores = self.model.get_scores(ids)
        idx = top_k(scores, k)
        return [self.doc_ids[i] for i in idx if scores[i] > 0]


class DenseRetriever:
    def __init__(self, doc_ids: list[str], doc_texts: list[str], device: str, batch_size: int = 64):
        self.doc_ids = doc_ids
        self.device = device
        self.model = SentenceTransformer(
            config.EMBEDDING_MODEL, revision=config.EMBEDDING_REVISION, device=device
        )
        # Sort by length so each batch pads to similar sizes; restore order afterwards.
        order = np.argsort([len(t) for t in doc_texts])[::-1]
        emb = self.model.encode_document(
            [doc_texts[i] for i in order],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        restored = torch.empty_like(emb)
        restored[torch.as_tensor(order.copy(), device=emb.device)] = emb
        self.doc_emb = restored
        _sync(device)

    def search(self, query: str, k: int) -> list[str]:
        q = self.model.encode_query(
            [query],
            prompt=config.EMBEDDING_QUERY_INSTRUCTION,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        scores = (self.doc_emb @ q[0]).float()
        vals, idx = torch.topk(scores, min(k, scores.shape[0]))
        idx = idx.cpu().numpy()
        return [self.doc_ids[i] for i in idx]


class Reranker:
    def __init__(
        self,
        doc_ids: list[str],
        doc_texts: list[str],
        device: str,
        batch_size: int = 50,
        model: str = config.RERANKER_MODEL,
        revision: str = config.RERANKER_REVISION,
        max_length: int | None = None,
    ):
        self.text = dict(zip(doc_ids, doc_texts, strict=True))
        self.device = device
        self.batch_size = batch_size
        self.model = CrossEncoder(model, revision=revision, device=device, max_length=max_length)

    def rerank(self, query: str, candidates: list[str], depth: int) -> list[str]:
        head, tail = candidates[:depth], candidates[depth:]
        if not head:
            return candidates
        scores = self.model.predict(
            [(query, self.text[d]) for d in head],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        order = np.lexsort((np.arange(len(head)), -np.asarray(scores)))
        return [head[i] for i in order] + tail


def timed(fn, *args, device: str = "cpu"):
    """Call fn and return (result, seconds), waiting for the GPU to finish first."""
    _sync(device)
    t0 = time.perf_counter()
    out = fn(*args)
    _sync(device)
    return out, time.perf_counter() - t0
