# retrieval-eval-harness

Built and measured by [Coreferent](https://www.coreferent.com): search quality stage by stage: keyword, vector, hybrid and reranking, on public test sets. Write-up: [coreferent.com/work/retrieval-eval-harness](https://www.coreferent.com/work/retrieval-eval-harness). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository measures search quality stage by stage on public test sets, the same way we audit a client's search: keyword search (BM25) alone, vector search with a small open embedding model alone, the two merged with reciprocal rank fusion, and the merged list reranked by a small open cross-encoder. It answers the question "is hybrid search better than vector search, and what does a reranker add" with numbers measured on one laptop that anyone can re-run.
<!-- headline:start -->
Headline: nDCG@10 averaged over SciFact and SCIDOCS (1,300 test queries in total), measured on this machine: BM25 0.422; Dense 0.459; Hybrid (RRF) 0.460; Hybrid + reranker 0.428.
<!-- headline:end -->

The honest finding is that the cheap parts win and the small reranker loses. Hybrid search beat both BM25 and dense search on SciFact and found the right document for more queries, but on SCIDOCS it landed slightly below dense search alone, because BM25 is weak there and drags the fused list down. The default reranker, a small cross-encoder trained on web search questions, lowered nDCG@10 on both sets, on SciFact from 0.724 to 0.688. Trying stronger open rerankers on the top 20 showed that the reranker itself was the problem: `bge-reranker-v2-m3` lifted SciFact to 0.744, the only setting that beat plain hybrid (by 0.021, a modest gain on 300 queries), while on SCIDOCS no reranker we ran beat hybrid. On a client's search, this is why a reranker gets measured on their own queries before it goes in, and why the failure buckets below decide whether the work goes into recall or into ranking.

## Results

<!-- results:start -->
nDCG@10 per stage (higher is better, 0 to 1):

| Stage | SciFact | SCIDOCS | Average |
|---|---:|---:|---:|
| BM25 | 0.686 | 0.158 | 0.422 |
| Dense | 0.713 | 0.205 | 0.459 |
| Hybrid (RRF) | 0.724 | 0.196 | 0.460 |
| Hybrid + reranker | 0.688 | 0.169 | 0.428 |

All metrics, with the median and 95th percentile time to answer one query through the whole pipeline up to that stage:

| Dataset | Stage | nDCG@10 | Recall@100 | MRR@10 | Median latency | 95th pct latency |
|---|---|---:|---:|---:|---:|---:|
| SciFact | BM25 | 0.686 | 0.913 | 0.649 | 0.3 ms | 0.6 ms |
| SciFact | Dense | 0.713 | 0.942 | 0.682 | 28.8 ms | 60.0 ms |
| SciFact | Hybrid (RRF) | 0.724 | 0.965 | 0.688 | 29.2 ms | 60.6 ms |
| SciFact | Hybrid + reranker | 0.688 | 0.965 | 0.659 | 427.8 ms | 659.1 ms |
| SCIDOCS | BM25 | 0.158 | 0.365 | 0.274 | 0.5 ms | 0.9 ms |
| SCIDOCS | Dense | 0.205 | 0.459 | 0.348 | 60.8 ms | 119.6 ms |
| SCIDOCS | Hybrid (RRF) | 0.196 | 0.446 | 0.337 | 61.4 ms | 120.1 ms |
| SCIDOCS | Hybrid + reranker | 0.169 | 0.446 | 0.296 | 560.3 ms | 807.1 ms |

Where the right document ends up, per query. The best pipeline by average nDCG@10 is Hybrid (RRF). A query counts as retrieved when any relevant document is in the top 100.

| Dataset | Stage | Right document never retrieved | Retrieved but ranked below 10 | Ranked in top 10 |
|---|---|---:|---:|---:|
| SciFact | BM25 | 25 (8%) | 24 (8%) | 251 (84%) |
| SciFact | Dense | 17 (6%) | 29 (10%) | 254 (85%) |
| SciFact | Hybrid (RRF) | 10 (3%) | 30 (10%) | 260 (87%) |
| SciFact | Hybrid + reranker | 10 (3%) | 44 (15%) | 246 (82%) |
| SCIDOCS | BM25 | 215 (22%) | 289 (29%) | 496 (50%) |
| SCIDOCS | Dense | 140 (14%) | 260 (26%) | 600 (60%) |
| SCIDOCS | Hybrid (RRF) | 141 (14%) | 266 (27%) | 593 (59%) |
| SCIDOCS | Hybrid + reranker | 141 (14%) | 335 (34%) | 524 (52%) |

Measured on Apple M3 Max with 128 GB memory, device mps, Python 3.12.16, on 2026-12-08. The full run took 14.9 minutes.

| Dataset | Documents | Test queries | Relevance labels | BM25 index | Dense index | All queries, all stages | Peak memory (process) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact | 5,183 | 300 | 339 | 0.6 s | 35.4 s | 134 s | 0.8 GB |
| SCIDOCS | 25,657 | 1,000 | 4,928 | 2.2 s | 154.8 s | 562 s | 1.1 GB |
<!-- results:end -->

<!-- variations:start -->
Reranker variations. Each reranks the same saved hybrid candidates, was fixed before it was run, and is reported whether it helped or not. Recall@100 does not change because reranking only reorders the top 20.

| Variation | Dataset | nDCG@10 | Against hybrid + default reranker (top 100) | Against hybrid, no reranker | MRR@10 | Reranking step alone, median |
|---|---|---:|---:|---:|---:|---:|
| Default reranker (MiniLM-L6) on the top 20 instead of 100 | SciFact | 0.701 | +0.013 | -0.023 | 0.667 | 153 ms |
| Default reranker (MiniLM-L6) on the top 20 instead of 100 | SCIDOCS | 0.179 | +0.010 | -0.017 | 0.305 | 153 ms |
| Larger reranker (bge-reranker-base) on the top 20 | SciFact | 0.722 | +0.034 | -0.002 | 0.690 | 867 ms |
| Larger reranker (bge-reranker-base) on the top 20 | SCIDOCS | 0.178 | +0.009 | -0.019 | 0.304 | 1055 ms |
| Larger multilingual reranker (bge-reranker-v2-m3) on the top 20 | SciFact | 0.744 | +0.057 | +0.021 | 0.715 | 3554 ms |
| Larger multilingual reranker (bge-reranker-v2-m3) on the top 20 | SCIDOCS | not run | | | | |
<!-- variations:end -->

Every number between the generated markers in this file is written by `scripts/make_tables.py` from `results/results.json` and `results/variations.json`, so the text cannot drift from the result files. `uv run python scripts/make_tables.py --check` exits with code 1 when the README is stale.

## Run it yourself

You need macOS or Linux, [uv](https://docs.astral.sh/uv/) and about 4 GB of free disk space for the datasets and models, most of it for the two larger rerankers that only the optional variations use. No account or token is needed; everything downloads from Hugging Face at pinned revisions.

```sh
git clone <this repository> && cd retrieval-eval-harness
uv sync                                          # Python 3.12 and pinned libraries
uv run pytest                                    # unit tests, a few seconds
uv run python scripts/download_data.py           # download the datasets, print their sizes
uv run python scripts/evaluate.py --smoke        # 20 queries per dataset, about 1 minute
uv run python scripts/evaluate.py                # full run, about 15 minutes on an M3 Max
uv run python scripts/variations.py              # optional reranker variations, see below for time
uv run python scripts/make_tables.py             # rewrite the tables in this README
```

The full run writes `results/results.json` (metrics, latencies, failure buckets and per-query scores) and `results/runs/` (the ranked lists, kept out of git because they are about 19 MB). The variations script reads those ranked lists, so it must run after the full run.

To use the regression gate in CI, run the pipeline on your change and compare against the committed results:

```sh
uv run python scripts/evaluate.py --out new/results.json
uv run python scripts/compare.py results/results.json new/results.json --max-drop 0.01
```

`compare.py` prints every metric old against new and exits with code 0 when nothing dropped by more than the threshold (absolute, on the 0 to 1 scale), 1 when something did, and 2 when a dataset, stage or metric is missing from the new file. On a machine without Apple silicon add `--device cpu`; the metrics should match closely, while latencies will differ.

## How it works

The datasets are two scientific retrieval sets from the BEIR benchmark, SciFact and SCIDOCS, in BEIR's format on Hugging Face. They were chosen because their licences allow use by a company (CC BY 4.0 for the labels, ODC-By 1.0 for the SciFact abstracts), and because they behave differently: in SciFact a query is a scientific claim and usually has one or two relevant abstracts, while in SCIDOCS a query is a paper title and the relevant documents are papers it cites, which is a much harder and noisier task. We looked at NFCorpus, FiQA-2018 and ArguAna and left them out because their terms say academic or non-commercial use only, or could not be checked. Only the test split is used, and only queries that have at least one relevant document. Nothing in this repository is trained, so there is no training split to leak into the test set.

Each query goes through four stages, and every stage is scored on the same queries with the same labels:

1. BM25 keyword search (the `bm25s` library, Lucene variant, k1 1.5 and b 0.75, English stemming and stop words) returns its top 100 documents.
2. Dense search embeds the query with `BAAI/bge-small-en-v1.5`, using the query instruction its model card recommends, and returns the 100 documents whose embeddings have the highest cosine similarity. The corpus is embedded once before the queries run.
3. Hybrid search merges the two lists of 100 with reciprocal rank fusion: each document scores the sum of 1 / (60 + rank) over the lists it appears in. RRF needs no score calibration between BM25 and cosine similarity, which is why it is the usual first choice, and the constant 60 comes from the original paper. It is implemented in `fusion.py` in a few lines.
4. The reranker, `cross-encoder/ms-marco-MiniLM-L6-v2`, reads the query and each of the top 100 hybrid documents together and reorders them by its score.

All settings were fixed in `config.py` before the first full run and were not changed after seeing test results. Datasets and models are pinned to exact Hugging Face revisions. The pipeline is deterministic apart from small floating-point differences on the GPU; the seed (13) only matters for the smoke slice.

The metrics are written out in `metrics.py` and tested against hand-computed cases instead of coming from an evaluation framework, so every formula can be read in one screen. nDCG@10 (normalised discounted cumulative gain over the first 10 results) is the headline because it rewards putting the right documents near the top, which is what a user sees. Recall@100 says whether the right documents are in the candidate list at all, which bounds what any reranker can do. MRR@10 is one over the rank of the first relevant document, or 0 when there is none in the top 10.

Latency is the time to answer one query through the pipeline up to that stage, measured one query at a time after three warm-up queries, waiting for the GPU to finish before stopping the clock. The hybrid stage runs BM25 and dense search one after the other, so its latency is their sum plus the fusion. These are single-request latencies on a laptop whose GPU was shared with other jobs during the run, not throughput figures.

The audit view sorts every query into one of three buckets by where its first relevant document landed: never in the top 100 (a recall problem: no ranking change can fix it, the retriever or the content must change), in the top 100 but below rank 10 (a ranking problem: a reranker or better fusion can fix it), or in the top 10. On a client's search, this split decides where the engineering effort goes. The bucket of every query is stored in `results/results.json`, so the failing queries can be read one by one.

The reranker variations in `scripts/variations.py` reuse the exact hybrid candidate lists saved by the full run, so the only thing that changes between rows is the reranker or the depth. All three run on the top 20 candidates, so they compare like for like: the default reranker, `BAAI/bge-reranker-base` (about 12 times its size) and `BAAI/bge-reranker-v2-m3` (about 25 times its size), with the two larger ones truncating each query and document pair at 512 tokens. They were listed before they were run, and all of them are reported. On the shared laptop GPU the larger two took about 1 second and 3.5 seconds per query, so the variations take about 30 minutes without `bge-reranker-v2-m3` on SCIDOCS and about 90 minutes with it. The script saves after each dataset and skips finished entries when run again, so an interrupted run resumes.

## What this does not show

- Two public datasets, both scientific English text. A client's search over product pages, support articles or contracts can behave very differently, which is the reason to measure on the client's own queries.
- One embedding model, one default reranker and two larger rerankers, all small open models. Larger or commercial embedding and reranking models were not tested, so this does not say rerankers in general do not help; the SciFact row for `bge-reranker-v2-m3` says a better one can.
- `bge-reranker-v2-m3` was run on SciFact only. On SCIDOCS it would have taken about an hour on the shared GPU, beyond the compute budget we set for this project, so that cell is empty rather than estimated.
- The variation latencies were measured in a later session than the main run, with heavier load from other jobs on the same GPU (the default reranker on the top 20 took a median 153 ms there, against 44 ms in a quiet 10-query probe). Compare latencies within one table, not across the two.
- No fine-tuning. The reranker was trained on MS MARCO web search questions; adapting it to the domain is the usual fix when a reranker hurts, and it is not tried here.
- One run per setting. The pipeline is deterministic, so seeds do not apply, but there are no confidence intervals and no significance tests. Differences of about 0.01 nDCG@10 on 300 queries should not be read as real.
- Latencies are from one laptop (Apple M3 Max) with other jobs sharing the GPU, one query at a time. They show the relative cost of each stage, not what a production server would see.
- The relevance labels are sparse: a document nobody labelled counts as wrong even when it is relevant. This lowers every stage's score, and can penalise a reranker that finds relevant but unlabelled documents.

## Built on

| Item | What it is used for | Licence |
|---|---|---|
| [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) ([original](https://github.com/allenai/scifact)) | Test set: 300 queries, 5,183 abstracts | Labels CC BY 4.0, abstracts ODC-By 1.0; the BEIR copy is tagged CC BY-SA 4.0 |
| [BEIR SCIDOCS](https://huggingface.co/datasets/BeIR/scidocs) ([original](https://github.com/allenai/scidocs)) | Test set: 1,000 queries, 25,657 abstracts | CC BY 4.0; the BEIR copy is tagged CC BY-SA 4.0 |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | Embedding model for dense search | MIT |
| [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | Default reranker | Apache-2.0 (trained on MS MARCO, see NOTICE.md) |
| [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) | Reranker variation | MIT |
| [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Reranker variation | Apache-2.0 |
| [bm25s](https://github.com/xhluca/bm25s) | BM25 index and scoring | MIT |
| [PyStemmer](https://github.com/snowballstem/pystemmer) | English stemming for BM25 | MIT and BSD |
| [sentence-transformers](https://github.com/huggingface/sentence-transformers) | Loading and running the embedding and reranker models | Apache-2.0 |
| [transformers](https://github.com/huggingface/transformers) | Model backend | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) | Tensor computation on the Apple GPU (MPS) | BSD-3-Clause style |
| [NumPy](https://github.com/numpy/numpy) | Array work | BSD-3-Clause |
| [PyArrow](https://github.com/apache/arrow) | Reading the dataset files | Apache-2.0 |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | Downloading pinned datasets and models | Apache-2.0 |
| [pytest](https://github.com/pytest-dev/pytest) and [Ruff](https://github.com/astral-sh/ruff) | Tests and lint | MIT |

Reciprocal rank fusion follows Cormack, Clarke and Buettcher, SIGIR 2009. Exact versions, revisions and the attribution the dataset licences require are in [NOTICE.md](NOTICE.md).

## Licence

The code is released under the MIT licence, see [LICENSE](LICENSE). The datasets and models keep their own licences, listed above.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
