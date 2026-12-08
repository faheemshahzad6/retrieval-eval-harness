import math

import pytest

from retrieval_eval_harness.metrics import (
    aggregate,
    first_relevant_rank,
    mrr_at_k,
    ndcg_at_k,
    per_query,
    recall_at_k,
)


def test_ndcg_perfect_and_empty():
    labels = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], labels) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], labels) == 0.0
    assert ndcg_at_k([], labels) == 0.0


def test_ndcg_hand_computed():
    # One relevant doc at rank 3: DCG = 1/log2(4) = 0.5, IDCG = 1.
    assert ndcg_at_k(["x", "y", "a"], {"a": 1}) == pytest.approx(0.5)
    # Graded: gains 2 at rank 2 and 1 at rank 1; ideal puts the 2 first.
    labels = {"a": 1, "b": 2}
    dcg = 1 / math.log2(2) + 2 / math.log2(3)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["a", "b"], labels) == pytest.approx(dcg / idcg)


def test_ndcg_ignores_zero_grades_and_cutoff():
    labels = {"a": 0, "b": 1}
    assert ndcg_at_k(["a", "b"], labels) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(["x"] * 10 + ["b"], labels, k=10) == 0.0


def test_ideal_capped_at_k():
    labels = {str(i): 1 for i in range(20)}
    assert ndcg_at_k([str(i) for i in range(10)], labels, k=10) == pytest.approx(1.0)


def test_recall():
    labels = {"a": 1, "b": 1, "c": 0}
    assert recall_at_k(["a", "c", "x"], labels, k=100) == pytest.approx(0.5)
    assert recall_at_k(["x", "a"], labels, k=1) == 0.0
    assert recall_at_k(["a"], {}, k=10) == 0.0


def test_mrr():
    labels = {"b": 1}
    assert mrr_at_k(["a", "b"], labels) == pytest.approx(0.5)
    assert mrr_at_k(["a"] * 10 + ["b"], labels, k=10) == 0.0
    assert first_relevant_rank(["a"] * 10 + ["b"], labels) == 11
    assert first_relevant_rank(["a"], labels) is None


def test_per_query_missing_query_scores_zero_and_aggregate():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    pq = per_query({"q1": ["a"]}, qrels)
    assert pq["q2"] == {"ndcg@10": 0.0, "recall@100": 0.0, "mrr@10": 0.0}
    agg = aggregate(pq)
    assert agg["ndcg@10"] == pytest.approx(0.5)
    assert agg["mrr@10"] == pytest.approx(0.5)
