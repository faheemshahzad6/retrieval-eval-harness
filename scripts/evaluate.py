"""Stage 2: run BM25, dense, hybrid and hybrid + reranker on each dataset and save results.

    uv run python scripts/evaluate.py                    # full run -> results/results.json
    uv run python scripts/evaluate.py --smoke            # tiny slice -> results/smoke/results.json
"""

import argparse
import json
import platform
import random
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from retrieval_eval_harness import config
from retrieval_eval_harness.data import load, smoke_slice
from retrieval_eval_harness.pipeline import run_dataset
from retrieval_eval_harness.retrievers import pick_device

ROOT = Path(__file__).resolve().parent.parent


def machine() -> dict:
    chip = ""
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        mem = int(
            subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
        )
    else:
        mem = 0
    return {
        "platform": platform.platform(),
        "chip": chip or platform.processor(),
        "memory_gb": round(mem / 2**30),
        "python": platform.python_version(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(config.DATASETS))
    ap.add_argument("--smoke", action="store_true", help="20 queries and 2,000 documents each")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default=None, help="mps or cpu (default: mps when available)")
    args = ap.parse_args()

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    device = args.device or pick_device()
    default_out = "results/smoke/results.json" if args.smoke else "results/results.json"
    out = args.out or ROOT / default_out
    runs_dir = out.parent / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke": args.smoke,
        "device": device,
        "machine": machine(),
        "config": {
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_revision": config.EMBEDDING_REVISION,
            "embedding_query_instruction": config.EMBEDDING_QUERY_INSTRUCTION,
            "reranker_model": config.RERANKER_MODEL,
            "reranker_revision": config.RERANKER_REVISION,
            "candidate_depth": config.CANDIDATE_DEPTH,
            "rrf_k": config.RRF_K,
            "rerank_depth": config.RERANK_DEPTH,
            "bm25": {"k1": config.BM25_K1, "b": config.BM25_B, "method": "lucene"},
            "seed": config.SEED,
        },
        "versions": {
            p: version(p)
            for p in ["bm25s", "sentence-transformers", "transformers", "torch", "numpy"]
        },
        "datasets": {},
    }
    total0 = time.perf_counter()
    for name in args.datasets:
        spec = config.DATASETS[name]
        print(f"{name}: loading")
        t0 = time.perf_counter()
        ds = load(spec)
        if args.smoke:
            ds = smoke_slice(ds, n_queries=20, n_docs=2000, seed=config.SEED)
        load_s = time.perf_counter() - t0
        print(f"{name}: {len(ds.doc_ids)} documents, {len(ds.queries)} queries")
        t0 = time.perf_counter()
        summary, runs = run_dataset(ds, device)
        summary["timings_s"]["load_s"] = load_s
        summary["timings_s"]["total_s"] = time.perf_counter() - t0 + load_s
        summary["source"] = {
            "repo": spec.repo,
            "revision": spec.revision,
            "qrels_repo": spec.qrels_repo,
            "qrels_revision": spec.qrels_revision,
            "split": spec.split,
        }
        result["datasets"][name] = summary
        (runs_dir / f"{name}.json").write_text(json.dumps(runs))
        for s in config.STAGES:
            m = summary["stages"][s]["metrics"]
            lat = summary["stages"][s]["latency_ms"]["median"]
            print(
                f"  {s:14s} nDCG@10 {m['ndcg@10']:.4f}  R@100 {m['recall@100']:.4f}  "
                f"MRR@10 {m['mrr@10']:.4f}  median {lat:.1f} ms"
            )
    result["total_s"] = time.perf_counter() - total0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=False) + "\n")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} "
          f"in {result['total_s']:.0f} s")


if __name__ == "__main__":
    main()
