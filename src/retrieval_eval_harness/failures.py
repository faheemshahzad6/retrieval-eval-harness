"""Sort each query by where its best relevant document landed: the audit view of a run."""

from .metrics import Qrels, Run, first_relevant_rank

NEVER_RETRIEVED = "never_retrieved"
BELOW_TOP_10 = "retrieved_below_10"
TOP_10 = "in_top_10"
BUCKETS = [NEVER_RETRIEVED, BELOW_TOP_10, TOP_10]
BUCKET_LABELS = {
    NEVER_RETRIEVED: "Right document never retrieved",
    BELOW_TOP_10: "Retrieved but ranked below 10",
    TOP_10: "Ranked in top 10",
}


def bucket(ranked: list[str], labels: dict[str, int], depth: int = 100) -> str:
    rank = first_relevant_rank(ranked[:depth], labels)
    if rank is None:
        return NEVER_RETRIEVED
    return TOP_10 if rank <= 10 else BELOW_TOP_10


def breakdown(run: Run, qrels: Qrels, depth: int = 100) -> dict[str, object]:
    per_query = {q: bucket(run.get(q, []), labels, depth) for q, labels in qrels.items()}
    counts = {b: sum(1 for v in per_query.values() if v == b) for b in BUCKETS}
    return {"counts": counts, "total": len(per_query), "per_query": per_query}
