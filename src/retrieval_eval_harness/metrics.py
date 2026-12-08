"""Ranking metrics, written out so every formula can be read and tested.

A run maps each query to its ranked list of document ids (best first). Labels map each
query to {doc id: grade}; a grade above 0 means relevant.
"""

import math
from statistics import mean

Run = dict[str, list[str]]
Qrels = dict[str, dict[str, int]]


def ndcg_at_k(ranked: list[str], labels: dict[str, int], k: int = 10) -> float:
    """nDCG@k with linear gain (grade) and log2 discount, as trec_eval computes it."""
    dcg = sum(
        labels.get(doc, 0) / math.log2(rank + 2)
        for rank, doc in enumerate(ranked[:k])
        if labels.get(doc, 0) > 0
    )
    ideal = sorted((g for g in labels.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 2) for rank, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], labels: dict[str, int], k: int = 100) -> float:
    relevant = {d for d, g in labels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: list[str], labels: dict[str, int], k: int = 10) -> float:
    for rank, doc in enumerate(ranked[:k]):
        if labels.get(doc, 0) > 0:
            return 1.0 / (rank + 1)
    return 0.0


def first_relevant_rank(ranked: list[str], labels: dict[str, int]) -> int | None:
    """1-based rank of the best-placed relevant document, or None if none was returned."""
    for rank, doc in enumerate(ranked):
        if labels.get(doc, 0) > 0:
            return rank + 1
    return None


def per_query(run: Run, qrels: Qrels) -> dict[str, dict[str, float]]:
    """Metrics for every labelled query. A query missing from the run scores 0."""
    out = {}
    for qid, labels in qrels.items():
        ranked = run.get(qid, [])
        out[qid] = {
            "ndcg@10": ndcg_at_k(ranked, labels, 10),
            "recall@100": recall_at_k(ranked, labels, 100),
            "mrr@10": mrr_at_k(ranked, labels, 10),
        }
    return out


def aggregate(per_q: dict[str, dict[str, float]]) -> dict[str, float]:
    if not per_q:
        return {}
    names = next(iter(per_q.values())).keys()
    return {m: mean(v[m] for v in per_q.values()) for m in names}
