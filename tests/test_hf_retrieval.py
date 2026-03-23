from __future__ import annotations

import pytest
import torch


pytest.importorskip("torch")

from grab_torch.hf_retrieval import (
    _candidate_pool_diagnostics,
    _dense_score_matrix,
    _dense_topk_search,
    _extract_corpus_records,
    _filter_qrels_to_available_corpus,
    _summarize_rankings,
    render_hf_retrieval_hypothesis_markdown,
    run_hf_retrieval_hypothesis,
)


def _sample_retrieval_bundle() -> dict[str, object]:
    """Create a tiny retrieval benchmark with deterministic text matches."""

    return {
        "dataset_name": "unit_test_scifact",
        "qrels_split": "test",
        "corpus": {
            "d0": "cat whiskers purr",
            "d1": "dog bark leash",
            "d2": "quantum photon experiment",
            "d3": "kitten whiskers nap",
        },
        "queries": {
            "q0": "cat whiskers",
            "q1": "quantum photon",
        },
        "qrels": {
            "q0": {"d0": 2.0, "d3": 1.0},
            "q1": {"d2": 2.0},
        },
    }


def test_retrieval_metric_helpers_report_expected_scores() -> None:
    """The ranking helpers should recover simple perfect and partial cases."""

    rankings = {
        "q0": ["d0", "d3", "d1"],
        "q1": ["d2", "d1", "d0"],
    }
    qrels = {
        "q0": {"d0": 2.0, "d3": 1.0},
        "q1": {"d2": 1.0},
    }

    summary = _summarize_rankings(rankings, qrels, ks=(1, 2, 3))

    assert summary["ndcg_at_1"] == pytest.approx(1.0, abs=1e-6)
    assert summary["recall_at_2"] == pytest.approx(1.0, abs=1e-6)
    assert summary["mrr_at_3"] == pytest.approx(1.0, abs=1e-6)


def test_candidate_pool_diagnostics_capture_hits() -> None:
    """Candidate-pool diagnostics should reflect relevant-document survival."""

    candidate_indices = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    diagnostics = _candidate_pool_diagnostics(
        candidate_indices,
        corpus_ids=["d0", "d1", "d2"],
        query_ids=["q0", "q1"],
        qrels={"q0": {"d0": 1.0}, "q1": {"d2": 1.0}},
    )

    assert diagnostics["candidate_pool_hit_rate"] == pytest.approx(1.0, abs=1e-6)
    assert diagnostics["candidate_pool_recall_mean"] == pytest.approx(1.0, abs=1e-6)


def test_dense_topk_search_matches_full_dense_topk() -> None:
    """Chunked dense top-k search should agree with the full dense matrix path."""

    generator = torch.Generator().manual_seed(23)
    queries = torch.randn(5, 7, generator=generator)
    corpus = torch.randn(11, 7, generator=generator)

    full_scores = _dense_score_matrix(queries, corpus, max_elements=10_000)
    expected = torch.topk(full_scores, k=4, dim=-1)
    actual_scores, actual_indices = _dense_topk_search(
        queries,
        corpus,
        top_k=4,
        max_elements=20,
    )

    assert torch.equal(actual_indices, expected.indices)
    assert torch.allclose(actual_scores, expected.values, atol=1e-6, rtol=1e-6)


def test_retrieval_loader_helpers_drop_empty_corpus_rows() -> None:
    """Empty corpus rows should be dropped instead of crashing the benchmark loader."""

    class _FakeDataset(list):
        column_names = ["_id", "title", "text"]

    corpus_records = _extract_corpus_records(
        _FakeDataset(
            [
                {"_id": "d0", "title": "", "text": "alpha"},
                {"_id": "d1", "title": "", "text": ""},
            ]
        ),
        text_columns=("title", "text"),
    )
    qrels, queries = _filter_qrels_to_available_corpus(
        {"q0": {"d0": 1.0}, "q1": {"d1": 1.0}},
        {"q0": "alpha query", "q1": "missing query"},
        corpus_ids=set(corpus_records),
    )

    assert corpus_records == {"d0": "alpha"}
    assert qrels == {"q0": {"d0": 1.0}}
    assert queries == {"q0": "alpha query"}


def test_run_hf_retrieval_hypothesis_uses_loaded_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """The HF retrieval runner should produce a structured reranking report on fake data."""

    records = _sample_retrieval_bundle()

    def _fake_loader(*args, **kwargs):  # type: ignore[no-untyped-def]
        return records

    monkeypatch.setattr("grab_torch.hf_retrieval.load_hf_retrieval_data", _fake_loader)

    report = run_hf_retrieval_hypothesis(
        module_name="hybrid",
        dataset_name="unit_test_scifact",
        encoder="hash",
        feature_dim=64,
        batch_size=2,
        candidate_pool_size=3,
        metrics_ks=(1, 3),
        max_dense_score_elements=4,
    )
    markdown = render_hf_retrieval_hypothesis_markdown(report)

    assert report["metadata"]["study"] == "hf_retrieval_hypothesis"
    assert report["metadata"]["dataset_name"] == "unit_test_scifact"
    assert report["hypothesis"]["primary_metric"] == "ndcg_at_3"
    assert "hybrid_grab" in report["aggregates"]
    assert "dense_retrieval" in report["aggregates"]
    assert "candidate_pool_hit_rate" in report["cases"][0]["module_summary"]
    assert "ndcg_at_1" in report["cases"][0]["module_summary"]
    assert "# GRAB HF Retrieval Report" in markdown


def test_run_hf_retrieval_hypothesis_rejects_small_candidate_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Candidate pools smaller than the requested metrics cutoff should fail clearly."""

    def _fake_loader(*args, **kwargs):  # type: ignore[no-untyped-def]
        return _sample_retrieval_bundle()

    monkeypatch.setattr("grab_torch.hf_retrieval.load_hf_retrieval_data", _fake_loader)

    with pytest.raises(ValueError, match="candidate_pool_size"):
        run_hf_retrieval_hypothesis(
            module_name="hs",
            dataset_name="unit_test_scifact",
            encoder="hash",
            feature_dim=32,
            candidate_pool_size=2,
            metrics_ks=(1, 3),
        )
