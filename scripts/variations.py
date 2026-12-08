"""Stage 4 (optional): re-run the reranking stage with fixed alternatives.

Reads the hybrid candidate lists saved by scripts/evaluate.py (results/runs/) and reranks
them again, so the first-stage retrieval is identical across variations. Every variation
listed here is reported, whether it helped or not; none of them replaces the default.
All three rerankers run at depth 20 so they compare like for like; the larger two cost
about 1 s per query at depth 100 on the shared laptop GPU. Results are saved after each
dataset and finished entries are skipped on a rerun, so an interrupted run resumes.

    uv run python scripts/variations.py
"""

import argparse
import json
import time
from pathlib import Path
from statistics import median

from retrieval_eval_harness import config
from retrieval_eval_harness.data import load
from retrieval_eval_harness.failures import breakdown
from retrieval_eval_harness.metrics import aggregate, per_query
from retrieval_eval_harness.retrievers import Reranker, pick_device, timed

ROOT = Path(__file__).resolve().parent.parent

VARIATIONS = [
    {
        "name": "rerank_depth_20",
        "label": "Default reranker (MiniLM-L6) on the top 20 instead of 100",
        "model": config.RERANKER_MODEL,
        "revision": config.RERANKER_REVISION,
        "depth": 20,
        "max_length": None,
        "compare_to": "hybrid_rerank",
    },
    {
        "name": "bge_reranker_base",
        "label": "Larger reranker (bge-reranker-base) on the top 20",
        "model": "BAAI/bge-reranker-base",
        "revision": "2cfc18c9415c912f9d8155881c133215df768a70",
        "depth": 20,
        "max_length": 512,
        "compare_to": "hybrid_rerank",
    },
    {
        "name": "bge_reranker_v2_m3",
        "label": "Larger multilingual reranker (bge-reranker-v2-m3) on the top 20",
        "model": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "depth": 20,
        "max_length": 512,
        "compare_to": "hybrid_rerank",
    },
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results/results.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results/variations.json")
    ap.add_argument("--only", nargs="+", default=None, help="variation names to run")
    ap.add_argument("--limit", type=int, default=None, help="first N queries only (smoke test)")
    args = ap.parse_args()
    base = json.loads(args.results.read_text())
    runs_dir = args.results.parent / "runs"
    device = base["device"] if base["device"] in ("mps", "cpu") else pick_device()

    out = {"device": device, "variations": []}
    if args.out.exists() and not args.limit:
        out = json.loads(args.out.read_text())
    done = {v["name"]: v for v in out["variations"]}
    data = {name: load(config.DATASETS[name]) for name in base["datasets"]}
    hybrid = {
        name: json.loads((runs_dir / f"{name}.json").read_text())["hybrid"] for name in data
    }
    for v in [v for v in VARIATIONS if not args.only or v["name"] in args.only]:
        print(v["label"])
        entry = {k: v[k] for k in ("name", "label", "model", "revision", "depth", "max_length",
                                    "compare_to")}
        old = done.get(v["name"])
        if old and all(old.get(k) == entry[k] for k in entry):
            entry["datasets"] = old["datasets"]
        else:
            out["variations"] = [x for x in out["variations"] if x["name"] != v["name"]]
            entry["datasets"] = {}
        out["variations"].append(entry)
        for name, ds in data.items():
            if name in entry["datasets"]:
                print(f"  {name}: already done")
                continue
            rr = Reranker(ds.doc_ids, ds.doc_texts, device, model=v["model"],
                          revision=v["revision"], max_length=v["max_length"])
            qids = list(ds.queries)[: args.limit]
            for q in qids[:3]:
                rr.rerank(ds.queries[q], hybrid[name][q][:10], 10)  # warm-up
            run, lat = {}, []
            t0 = time.perf_counter()
            for q in qids:
                run[q], t = timed(rr.rerank, ds.queries[q], hybrid[name][q], v["depth"],
                                  device=device)
                lat.append(t)
            # Latency here is the reranking step only; first-stage time is in results.json.
            first_stage = base["datasets"][name]["stages"]["hybrid"]["latency_ms"]["median"]
            qrels = {q: ds.qrels[q] for q in qids}
            entry["datasets"][name] = {
                "queries": len(qids),
                "metrics": aggregate(per_query(run, qrels)),
                "failures": breakdown(run, qrels, config.CANDIDATE_DEPTH)["counts"],
                "latency_ms": {"median": first_stage + 1000 * median(lat)},
                "rerank_only_median_ms": 1000 * median(lat),
                "wall_s": time.perf_counter() - t0,
            }
            m = entry["datasets"][name]["metrics"]
            print(f"  {name}: nDCG@10 {m['ndcg@10']:.4f}  R@100 {m['recall@100']:.4f}  "
                  f"MRR@10 {m['mrr@10']:.4f}")
            del rr
            args.out.write_text(json.dumps(out, indent=1) + "\n")
    out["variations"].sort(key=lambda x: [v["name"] for v in VARIATIONS].index(x["name"]))
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out.name}")


if __name__ == "__main__":
    main()
