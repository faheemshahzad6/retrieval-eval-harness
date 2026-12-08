"""Download and parse BEIR-format datasets: corpus, queries and relevance labels."""

import random
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from .config import DatasetSpec

Qrels = dict[str, dict[str, int]]


@dataclass
class Dataset:
    name: str
    doc_ids: list[str]
    doc_texts: list[str]
    queries: dict[str, str]
    qrels: Qrels


def parse_qrels(text: str) -> Qrels:
    """Parse a BEIR qrels TSV (query-id, corpus-id, score) into {query: {doc: grade}}.

    Rows with grade 0 are kept as explicit non-relevant labels; metrics treat only grade > 0
    as relevant.
    """
    qrels: Qrels = {}
    for i, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"qrels line {i + 1} has {len(parts)} fields, expected 3: {line!r}")
        qid, did, score = parts
        if i == 0 and not score.lstrip("-").isdigit():
            continue  # header row
        qrels.setdefault(qid, {})[did] = int(score)
    return qrels


def doc_text(title: str | None, text: str | None) -> str:
    """Join title and body the way BEIR evaluations do, skipping empty parts."""
    return " ".join(p.strip() for p in (title, text) if p and p.strip())


def download(spec: DatasetSpec, cache_dir: Path | None = None) -> dict[str, Path]:
    kw = {"repo_type": "dataset", "cache_dir": cache_dir}
    return {
        "corpus": Path(
            hf_hub_download(
                spec.repo, "corpus/corpus-00000-of-00001.parquet", revision=spec.revision, **kw
            )
        ),
        "queries": Path(
            hf_hub_download(
                spec.repo, "queries/queries-00000-of-00001.parquet", revision=spec.revision, **kw
            )
        ),
        "qrels": Path(
            hf_hub_download(
                spec.qrels_repo, f"{spec.split}.tsv", revision=spec.qrels_revision, **kw
            )
        ),
    }


def load(spec: DatasetSpec, cache_dir: Path | None = None) -> Dataset:
    paths = download(spec, cache_dir)
    corpus = pq.read_table(paths["corpus"]).to_pylist()
    queries_all = {
        str(r["_id"]): r["text"] for r in pq.read_table(paths["queries"]).to_pylist()
    }
    qrels = parse_qrels(paths["qrels"].read_text())
    # Evaluate only queries in the split that have at least one relevant document.
    qrels = {q: d for q, d in qrels.items() if any(g > 0 for g in d.values())}
    queries = {q: queries_all[q] for q in sorted(qrels) if q in queries_all}
    missing = set(qrels) - set(queries)
    if missing:
        example = sorted(missing)[:3]
        raise ValueError(f"{len(missing)} labelled queries have no text, e.g. {example}")
    return Dataset(
        name=spec.name,
        doc_ids=[str(r["_id"]) for r in corpus],
        doc_texts=[doc_text(r.get("title"), r.get("text")) for r in corpus],
        queries=queries,
        qrels=qrels,
    )


def smoke_slice(ds: Dataset, n_queries: int, n_docs: int, seed: int) -> Dataset:
    """A small, seeded slice for an end-to-end smoke run.

    Keeps every relevant document of the sampled queries so the metrics stay meaningful,
    then fills up with random other documents.
    """
    rng = random.Random(seed)
    qids = sorted(ds.queries)
    picked = sorted(rng.sample(qids, min(n_queries, len(qids))))
    needed = {d for q in picked for d, g in ds.qrels[q].items() if g > 0}
    index = {d: i for i, d in enumerate(ds.doc_ids)}
    keep = {index[d] for d in needed if d in index}
    others = [i for i in range(len(ds.doc_ids)) if i not in keep]
    rng.shuffle(others)
    keep.update(others[: max(0, n_docs - len(keep))])
    order = sorted(keep)
    return Dataset(
        name=ds.name,
        doc_ids=[ds.doc_ids[i] for i in order],
        doc_texts=[ds.doc_texts[i] for i in order],
        queries={q: ds.queries[q] for q in picked},
        qrels={q: ds.qrels[q] for q in picked},
    )
