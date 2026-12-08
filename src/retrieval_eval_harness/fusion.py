"""Reciprocal rank fusion (Cormack, Clarke and Buettcher, SIGIR 2009)."""


def rrf(rankings: list[list[str]], k: int = 60, depth: int | None = None) -> list[str]:
    """Merge ranked lists: each document scores sum(1 / (k + rank)) over the lists it is in.

    Ranks are 1-based. Ties break by the best single rank, then by document id, so the
    output is deterministic.
    """
    scores: dict[str, float] = {}
    best: dict[str, int] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
            best[doc] = min(best.get(doc, rank), rank)
    merged = sorted(scores, key=lambda d: (-scores[d], best[d], d))
    return merged[:depth] if depth is not None else merged
