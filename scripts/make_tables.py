"""Stage 3: write the README's results sections from results/*.json.

Every number in the README between the generated markers comes from here, so the README
cannot drift from the result files. Run with --check in CI to fail when it is stale.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

from retrieval_eval_harness.config import STAGE_LABELS, STAGES
from retrieval_eval_harness.failures import BUCKET_LABELS, BUCKETS

ROOT = Path(__file__).resolve().parent.parent
DATASET_LABELS = {"scifact": "SciFact", "scidocs": "SCIDOCS"}


def label(name: str) -> str:
    return DATASET_LABELS.get(name, name)


def fmt(x: float) -> str:
    return f"{x:.3f}"


def best_stage(res: dict) -> str:
    names = list(res["datasets"])
    return max(
        STAGES,
        key=lambda s: mean(res["datasets"][d]["stages"][s]["metrics"]["ndcg@10"] for d in names),
    )


def headline(res: dict) -> str:
    names = list(res["datasets"])
    avg = {
        s: mean(res["datasets"][d]["stages"][s]["metrics"]["ndcg@10"] for d in names)
        for s in STAGES
    }
    nq = sum(res["datasets"][d]["queries"] for d in names)
    parts = "; ".join(f"{STAGE_LABELS[s]} {fmt(avg[s])}" for s in STAGES)
    sets = " and ".join(label(d) for d in names)
    return (
        f"Headline: nDCG@10 averaged over {sets} ({nq:,} test queries in total), "
        f"measured on this machine: {parts}."
    )


def ndcg_table(res: dict) -> list[str]:
    names = list(res["datasets"])
    head = "| Stage | " + " | ".join(label(d) for d in names) + " | Average |"
    rows = [head, "|---|" + "---:|" * (len(names) + 1)]
    for s in STAGES:
        vals = [res["datasets"][d]["stages"][s]["metrics"]["ndcg@10"] for d in names]
        rows.append(
            f"| {STAGE_LABELS[s]} | " + " | ".join(fmt(v) for v in vals) + f" | {fmt(mean(vals))} |"
        )
    return rows


def full_table(res: dict) -> list[str]:
    rows = [
        "| Dataset | Stage | nDCG@10 | Recall@100 | MRR@10 | Median latency | 95th pct latency |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for d, r in res["datasets"].items():
        for s in STAGES:
            st = r["stages"][s]
            m, lat = st["metrics"], st["latency_ms"]
            rows.append(
                f"| {label(d)} | {STAGE_LABELS[s]} | {fmt(m['ndcg@10'])} | "
                f"{fmt(m['recall@100'])} | {fmt(m['mrr@10'])} | {lat['median']:.1f} ms | "
                f"{lat['p95']:.1f} ms |"
            )
    return rows


def failure_table(res: dict) -> list[str]:
    rows = [
        "| Dataset | Stage | " + " | ".join(BUCKET_LABELS[b] for b in BUCKETS) + " |",
        "|---|---|" + "---:|" * len(BUCKETS),
    ]
    for d, r in res["datasets"].items():
        for s in STAGES:
            c = r["stages"][s]["failures"]
            total = sum(c.values())
            cells = [f"{c[b]} ({100 * c[b] / total:.0f}%)" for b in BUCKETS]
            rows.append(f"| {label(d)} | {STAGE_LABELS[s]} | " + " | ".join(cells) + " |")
    return rows


def setup_table(res: dict) -> list[str]:
    rows = [
        "| Dataset | Documents | Test queries | Relevance labels | BM25 index | "
        "Dense index | All queries, all stages | Peak memory (process) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d, r in res["datasets"].items():
        t = r["timings_s"]
        rows.append(
            f"| {label(d)} | {r['corpus_docs']:,} | {r['queries']:,} | {r['relevant_labels']:,} | "
            f"{t['bm25_index_s']:.1f} s | {t['dense_index_s']:.1f} s | "
            f"{t['query_loop_s']:.0f} s | {r['peak_rss_gb']:.1f} GB |"
        )
    return rows


def variations_table(var: dict, base: dict) -> list[str]:
    rows = [
        "| Variation | Dataset | nDCG@10 | Against hybrid + default reranker (top 100) | "
        "Against hybrid, no reranker | MRR@10 | Reranking step alone, median |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for v in var["variations"]:
        for d in base["datasets"]:
            r = v["datasets"].get(d)
            if r is None:
                rows.append(f"| {v['label']} | {label(d)} | not run | | | | |")
                continue
            m = r["metrics"]
            st = base["datasets"][d]["stages"]
            rer = st[v["compare_to"]]["metrics"]["ndcg@10"]
            hyb = st["hybrid"]["metrics"]["ndcg@10"]
            rows.append(
                f"| {v['label']} | {label(d)} | {fmt(m['ndcg@10'])} | {m['ndcg@10'] - rer:+.3f} | "
                f"{m['ndcg@10'] - hyb:+.3f} | {fmt(m['mrr@10'])} | "
                f"{r['rerank_only_median_ms']:.0f} ms |"
            )
    return rows


def generated_sections(res: dict, var: dict | None) -> dict[str, str]:
    best = best_stage(res)
    m = res["machine"]
    blocks = {
        "headline": headline(res),
        "results": "\n".join(
            [
                "nDCG@10 per stage (higher is better, 0 to 1):",
                "",
                *ndcg_table(res),
                "",
                "All metrics, with the median and 95th percentile time to answer one query "
                "through the whole pipeline up to that stage:",
                "",
                *full_table(res),
                "",
                f"Where the right document ends up, per query. The best pipeline by average "
                f"nDCG@10 is {STAGE_LABELS[best]}. A query counts as retrieved when any "
                f"relevant document is in the top {res['config']['candidate_depth']}.",
                "",
                *failure_table(res),
                "",
                f"Measured on {m['chip']} with {m['memory_gb']} GB memory, device "
                f"{res['device']}, Python {m['python']}, on {res['created'][:10]}. "
                f"The full run took {res['total_s'] / 60:.1f} minutes.",
                "",
                *setup_table(res),
            ]
        ),
    }
    if var:
        blocks["variations"] = "\n".join(
            [
                "Reranker variations. Each reranks the same saved hybrid candidates, was fixed "
                "before it was run, and is reported whether it helped or not. Recall@100 does "
                "not change because reranking only reorders the top 20.",
                "",
                *variations_table(var, res),
            ]
        )
    return blocks


def render(readme: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        pattern = re.compile(
            rf"(<!-- {name}:start -->\n).*?(\n<!-- {name}:end -->)", flags=re.DOTALL
        )
        if not pattern.search(readme):
            raise SystemExit(f"README has no <!-- {name}:start --> marker")
        readme = pattern.sub(lambda mt, b=body: mt.group(1) + b + mt.group(2), readme)
    return readme


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results/results.json")
    ap.add_argument("--variations", type=Path, default=ROOT / "results/variations.json")
    ap.add_argument("--readme", type=Path, default=ROOT / "README.md")
    ap.add_argument("--check", action="store_true", help="exit 1 if the README is out of date")
    args = ap.parse_args()
    res = json.loads(args.results.read_text())
    var = json.loads(args.variations.read_text()) if args.variations.exists() else None
    old = args.readme.read_text()
    new = render(old, generated_sections(res, var))
    if args.check:
        if new != old:
            print("README tables are out of date; run scripts/make_tables.py", file=sys.stderr)
            return 1
        print("README tables match the result files")
        return 0
    args.readme.write_text(new)
    print(f"updated {args.readme.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
