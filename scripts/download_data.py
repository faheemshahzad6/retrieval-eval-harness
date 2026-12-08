"""Stage 1: download the pinned datasets and print their sizes."""

import argparse

from retrieval_eval_harness.config import DATASETS
from retrieval_eval_harness.data import load


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    args = ap.parse_args()
    for name in args.datasets:
        ds = load(DATASETS[name])
        rel = sum(sum(1 for g in d.values() if g > 0) for d in ds.qrels.values())
        print(
            f"{name}: {len(ds.doc_ids)} documents, {len(ds.queries)} test queries, "
            f"{rel} relevance labels"
        )


if __name__ == "__main__":
    main()
