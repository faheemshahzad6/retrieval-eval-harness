"""Regression gate: compare two result files and exit 1 if any metric dropped too far.

    uv run python scripts/compare.py results/results.json new/results.json --max-drop 0.01

Exit codes: 0 no regression, 1 regression found, 2 results missing or unreadable.
"""

import argparse
import json
import sys
from pathlib import Path

from retrieval_eval_harness.regression import compare


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument(
        "--max-drop",
        type=float,
        default=0.01,
        help="largest allowed drop per metric, absolute on the 0 to 1 scale (default 0.01)",
    )
    args = ap.parse_args()
    try:
        old = json.loads(args.baseline.read_text())
        new = json.loads(args.candidate.read_text())
    except (OSError, json.JSONDecodeError) as e:
        print(f"cannot read results: {e}", file=sys.stderr)
        return 2

    changes, regressions, problems = compare(old, new, args.max_drop)
    for c in changes:
        flag = "REGRESSION" if c in regressions else ""
        print(f"{c.dataset:8s} {c.stage:14s} {c.metric:10s} {c.old:.4f} -> {c.new:.4f} "
              f"({c.delta:+.4f}) {flag}")
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    if problems:
        return 2
    if regressions:
        print(f"{len(regressions)} metric(s) dropped by more than {args.max_drop}", file=sys.stderr)
        return 1
    print(f"no metric dropped by more than {args.max_drop}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
