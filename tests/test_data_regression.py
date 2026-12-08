import pytest

from retrieval_eval_harness.data import Dataset, doc_text, parse_qrels, smoke_slice
from retrieval_eval_harness.regression import compare


def test_parse_qrels_with_header_and_grades():
    text = "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t0\nq2\td3\t2\n\n"
    assert parse_qrels(text) == {"q1": {"d1": 1, "d2": 0}, "q2": {"d3": 2}}


def test_parse_qrels_rejects_bad_rows():
    with pytest.raises(ValueError):
        parse_qrels("q1\td1\n")


def test_doc_text():
    assert doc_text("Title", "Body") == "Title Body"
    assert doc_text("", "Body") == "Body"
    assert doc_text(None, " Body ") == "Body"


def _dataset(n_docs=50, n_queries=10):
    doc_ids = [f"d{i}" for i in range(n_docs)]
    return Dataset(
        name="toy",
        doc_ids=doc_ids,
        doc_texts=[f"text {i}" for i in range(n_docs)],
        queries={f"q{i}": f"query {i}" for i in range(n_queries)},
        qrels={f"q{i}": {f"d{i * 3}": 1, f"d{i * 3 + 1}": 0} for i in range(n_queries)},
    )


def test_smoke_slice_is_seeded_and_keeps_relevant_docs():
    ds = _dataset()
    a = smoke_slice(ds, n_queries=4, n_docs=12, seed=7)
    b = smoke_slice(ds, n_queries=4, n_docs=12, seed=7)
    assert a.queries == b.queries and a.doc_ids == b.doc_ids
    assert len(a.queries) == 4 and len(a.doc_ids) == 12
    for q in a.queries:
        rel = [d for d, g in a.qrels[q].items() if g > 0]
        assert all(d in a.doc_ids for d in rel)
    assert len(a.doc_texts) == len(a.doc_ids)


def _result(ndcg):
    return {"datasets": {"toy": {"stages": {"bm25": {"metrics": {"ndcg@10": ndcg}}}}}}


def test_compare_flags_only_drops_beyond_threshold():
    _, regressions, problems = compare(_result(0.50), _result(0.495), max_drop=0.01)
    assert regressions == [] and problems == []
    _, regressions, _ = compare(_result(0.50), _result(0.48), max_drop=0.01)
    assert len(regressions) == 1 and regressions[0].delta == pytest.approx(-0.02)
    _, regressions, _ = compare(_result(0.50), _result(0.70), max_drop=0.01)
    assert regressions == []


def test_compare_reports_missing_stage():
    new = {"datasets": {"toy": {"stages": {}}}}
    _, _, problems = compare(_result(0.5), new, max_drop=0.01)
    assert problems == ["toy/bm25 missing from new results"]
