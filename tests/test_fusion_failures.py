import numpy as np

from retrieval_eval_harness.failures import (
    BELOW_TOP_10,
    NEVER_RETRIEVED,
    TOP_10,
    breakdown,
    bucket,
)
from retrieval_eval_harness.fusion import rrf
from retrieval_eval_harness.retrievers import top_k


def test_rrf_scores_and_order():
    # a: 1/61 + 1/62, b: 1/62 + 1/61, c: 1/63, d: 1/63. a and b tie; a wins on doc id.
    merged = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert merged[:2] == ["a", "b"]
    assert set(merged[2:]) == {"c", "d"}


def test_rrf_rewards_agreement():
    # x is second in both lists, y first in only one: 2/62 > 1/61.
    assert rrf([["y", "x"], ["z", "x"]], k=60)[0] == "x"


def test_rrf_depth_and_empty():
    assert rrf([["a", "b", "c"]], depth=2) == ["a", "b"]
    assert rrf([[], []]) == []


def test_rrf_k_controls_top_heaviness():
    # x and b: rank 1 in one list only. y: rank 4 in both.
    lists = [["x", "a", "c", "y"], ["b", "d", "e", "y"]]
    assert rrf(lists, k=1)[:2] == ["b", "x"]  # 1/2 > 2/5; the tie breaks on doc id
    assert rrf(lists, k=60)[0] == "y"  # 2/64 > 1/61


def test_bucket():
    labels = {"r": 1}
    assert bucket(["r"], labels) == TOP_10
    assert bucket(["x"] * 9 + ["r"], labels) == TOP_10
    assert bucket(["x"] * 10 + ["r"], labels) == BELOW_TOP_10
    assert bucket(["x"] * 100 + ["r"], labels, depth=100) == NEVER_RETRIEVED
    assert bucket([], labels) == NEVER_RETRIEVED
    assert bucket(["r"], {"r": 0}) == NEVER_RETRIEVED


def test_breakdown_counts_every_query():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"c": 1}}
    run = {"q1": ["a"], "q2": ["x"] * 20 + ["b"]}
    fb = breakdown(run, qrels)
    assert fb["counts"] == {NEVER_RETRIEVED: 1, BELOW_TOP_10: 1, TOP_10: 1}
    assert fb["total"] == 3


def test_top_k_order_and_ties():
    scores = np.array([0.1, 0.9, 0.5, 0.9, 0.0])
    assert top_k(scores, 3).tolist() == [1, 3, 2]
    assert top_k(scores, 10).tolist() == [1, 3, 2, 0, 4]
