# Third-party notices

The code in this repository is our own and is released under the MIT licence (see `LICENSE`). It uses the libraries, models and datasets below through their public interfaces. None of their files are copied into this repository; models and datasets are downloaded from Hugging Face at run time, pinned to the exact revisions listed.

## Datasets

The results in this repository are computed on these datasets. We do not redistribute them.

| Dataset | Source used | Licence |
|---|---|---|
| SciFact (Wadden et al., 2020) | [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) at revision `b3b5335604bf5ee3c4447671af975ea25143d4f5`, labels from [BeIR/scifact-qrels](https://huggingface.co/datasets/BeIR/scifact-qrels) at `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029` | Original release ([allenai/scifact](https://github.com/allenai/scifact/blob/master/LICENSE.md)): claims and evidence annotations under CC BY 4.0, abstracts from S2ORC under ODC-By 1.0. The BEIR copy on Hugging Face is tagged CC BY-SA 4.0. |
| SCIDOCS (Cohan et al., 2020) | [BeIR/scidocs](https://huggingface.co/datasets/BeIR/scidocs) at revision `acebceec772628c6679d76d6cff30ad517d17f4e`, labels from [BeIR/scidocs-qrels](https://huggingface.co/datasets/BeIR/scidocs-qrels) at `735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc` | Original release ([allenai/scidocs](https://github.com/allenai/scidocs)): CC BY 4.0. The BEIR copy on Hugging Face is tagged CC BY-SA 4.0. |

Both datasets are used in the format prepared by the BEIR benchmark (Thakur et al., NeurIPS 2021 Datasets and Benchmarks, [beir-cellar/beir](https://github.com/beir-cellar/beir)).

Attribution, as the CC BY and ODC-By licences require:

- SciFact: David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine van Zuylen, Arman Cohan and Hannaneh Hajishirzi. "Fact or Fiction: Verifying Scientific Claims." EMNLP 2020. Abstracts from the S2ORC corpus (Lo et al., ACL 2020), Allen Institute for AI.
- SCIDOCS: Arman Cohan, Sergey Feldman, Iz Beltagy, Doug Downey and Daniel S. Weld. "SPECTER: Document-level Representation Learning using Citation-informed Transformers." ACL 2020. Allen Institute for AI.
- BEIR: Nandan Thakur, Nils Reimers, Andreas Rücklé, Abhishek Srivastava and Iryna Gurevych. "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models." NeurIPS 2021 Datasets and Benchmarks.

Datasets we considered and left out because their terms do not clearly allow use by a company: NFCorpus (its site says free for academic use), FiQA-2018 (its site says non-commercial use only) and ArguAna (the original licence page no longer loads, so we could not check it).

## Models

| Model | Revision | Licence |
|---|---|---|
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | MIT |
| [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | Apache-2.0 |
| [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) (variation only) | `2cfc18c9415c912f9d8155881c133215df768a70` | MIT |
| [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (variation only) | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` | Apache-2.0 |

Licences were read from each model card on Hugging Face on 8 December 2026. The model card of `cross-encoder/ms-marco-MiniLM-L6-v2` lists the MS MARCO dataset as its training data; MS MARCO itself is released for non-commercial research. The model is published under Apache-2.0 and is used here only to measure, and anyone using it in a product should check that training-data question for their own case.

## Libraries

| Library | Version | Licence |
|---|---|---|
| [bm25s](https://github.com/xhluca/bm25s) | 0.3.17 | MIT |
| [PyStemmer](https://github.com/snowballstem/pystemmer) (Snowball stemmer) | 3.1.0 | MIT and BSD |
| [sentence-transformers](https://github.com/huggingface/sentence-transformers) | 6.3.0 | Apache-2.0 |
| [transformers](https://github.com/huggingface/transformers) | 5.27.0 | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) | 2.15.0 | BSD-3-Clause style (bundled parts carry their own licences) |
| [NumPy](https://github.com/numpy/numpy) | 2.5.5 | BSD-3-Clause |
| [PyArrow](https://github.com/apache/arrow) | 26.0.1 | Apache-2.0 |
| [huggingface_hub](https://github.com/huggingface/huggingface_hub) | 2.6.0 | Apache-2.0 |
| [pytest](https://github.com/pytest-dev/pytest) (development) | 9.2.0 | MIT |
| [Ruff](https://github.com/astral-sh/ruff) (development) | 0.17.6 | MIT |
| [uv](https://github.com/astral-sh/uv) (tooling) | 0.13.9 | MIT or Apache-2.0 |

Reciprocal rank fusion follows Gordon V. Cormack, Charles L. A. Clarke and Stefan Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", SIGIR 2009. The implementation here is our own.
