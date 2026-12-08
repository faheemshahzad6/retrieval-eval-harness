"""Fixed settings for every run: datasets, models and pipeline constants, all pinned."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    repo: str
    revision: str
    qrels_repo: str
    qrels_revision: str
    split: str = "test"


DATASETS: dict[str, DatasetSpec] = {
    "scifact": DatasetSpec(
        name="scifact",
        repo="BeIR/scifact",
        revision="b3b5335604bf5ee3c4447671af975ea25143d4f5",
        qrels_repo="BeIR/scifact-qrels",
        qrels_revision="2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
    ),
    "scidocs": DatasetSpec(
        name="scidocs",
        repo="BeIR/scidocs",
        revision="acebceec772628c6679d76d6cff30ad517d17f4e",
        qrels_repo="BeIR/scidocs-qrels",
        qrels_revision="735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc",
    ),
}

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
# The model card recommends this instruction for short queries against passages.
EMBEDDING_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"

# Chosen before any run and never changed after seeing test results.
CANDIDATE_DEPTH = 100  # documents each first-stage retriever returns
RRF_K = 60  # constant from Cormack et al. 2009
RERANK_DEPTH = 100  # hybrid candidates passed to the cross-encoder
BM25_K1 = 1.5
BM25_B = 0.75
SEED = 13

STAGES = ["bm25", "dense", "hybrid", "hybrid_rerank"]
STAGE_LABELS = {
    "bm25": "BM25",
    "dense": "Dense",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + reranker",
}
