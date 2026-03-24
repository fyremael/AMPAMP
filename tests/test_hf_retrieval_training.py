from __future__ import annotations

import math

import pytest
torch = pytest.importorskip("torch")

from grab_torch.hf_retrieval_training import (
    _HybridRetrievalReranker,
    _adapt_supervised_retrieval_config,
    _default_supervised_retrieval_config,
    _inject_positive_documents,
    _logit_from_probability,
    render_hf_retrieval_supervised_markdown,
    run_hf_retrieval_supervised_study,
)


def test_inject_positive_documents_adds_missing_positive() -> None:
    candidate_indices = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    corpus_id_to_index = {"d0": 0, "d1": 1, "d2": 2, "d3": 3}
    qrels = {
        "q0": {"d3": 1.0},
        "q1": {"d1": 1.0},
    }

    injected = _inject_positive_documents(
        candidate_indices=candidate_indices,
        corpus_id_to_index=corpus_id_to_index,
        query_ids=["q0", "q1"],
        qrels=qrels,
    )

    assert 3 in injected[0].tolist()
    assert injected[1].tolist() == [1, 2, 3]


def test_hybrid_reranker_blends_base_and_hybrid_scores() -> None:
    query_features = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    candidate_memory = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.0], [0.6, 0.8, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    config = _adapt_supervised_retrieval_config(
        _default_supervised_retrieval_config("hybrid", hidden_dim=4, num_memories=3),
        hidden_dim=4,
        num_memories=3,
    )
    model = _HybridRetrievalReranker(
        input_dim=4,
        hidden_dim=4,
        config=config,
        mark_signal_mode="similarity",
        score_blend_init=0.2,
    )
    model.eval()

    with torch.no_grad():
        model.score_blend_logit.fill_(-20.0)
        scores_base, _ = model(query_features, candidate_memory)
        model.score_blend_logit.fill_(20.0)
        scores_hybrid, _ = model(query_features, candidate_memory)
        model.score_blend_logit.fill_(_logit_from_probability(0.25))
        scores_blended, metrics = model(query_features, candidate_memory)

    expected = scores_base + 0.25 * (scores_hybrid - scores_base)
    assert torch.allclose(scores_blended, expected, atol=1e-5, rtol=1e-5)
    assert metrics["score_blend_alpha"].mean().item() == pytest.approx(0.25, abs=1e-5)


def test_supervised_retrieval_study_reports_expected_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    feature_map = {
        "doc alpha": torch.tensor([1.0, 0.0, 0.0, 0.0]),
        "doc beta": torch.tensor([0.0, 1.0, 0.0, 0.0]),
        "doc gamma": torch.tensor([0.0, 0.0, 1.0, 0.0]),
        "doc delta": torch.tensor([0.0, 0.0, 0.0, 1.0]),
        "query alpha train": torch.tensor([0.8, 0.2, 0.0, 0.0]),
        "query beta train": torch.tensor([0.2, 0.8, 0.0, 0.0]),
        "query alpha eval": torch.tensor([0.75, 0.1, 0.15, 0.0]),
        "query beta eval": torch.tensor([0.05, 0.8, 0.0, 0.15]),
    }

    def fake_load(dataset_name: str, *, qrels_split: str, **_: object) -> dict[str, object]:
        corpus = {
            "d0": "doc alpha",
            "d1": "doc beta",
            "d2": "doc gamma",
            "d3": "doc delta",
        }
        if qrels_split == "train":
            return {
                "dataset_name": dataset_name,
                "qrels_split": "train",
                "corpus": corpus,
                "queries": {
                    "q0": "query alpha train",
                    "q1": "query beta train",
                },
                "qrels": {
                    "q0": {"d0": 1.0},
                    "q1": {"d1": 1.0},
                },
            }
        return {
            "dataset_name": dataset_name,
            "qrels_split": "test",
            "corpus": corpus,
            "queries": {
                "q2": "query alpha eval",
                "q3": "query beta eval",
            },
            "qrels": {
                "q2": {"d0": 1.0},
                "q3": {"d1": 1.0},
            },
        }

    def fake_encode(texts: list[str], **_: object) -> torch.Tensor:
        rows = [feature_map[text] for text in texts]
        stacked = torch.stack(rows, dim=0).to(dtype=torch.float32)
        return stacked / stacked.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    monkeypatch.setattr("grab_torch.hf_retrieval_training.load_hf_retrieval_data", fake_load)
    monkeypatch.setattr("grab_torch.hf_retrieval_training.encode_texts", fake_encode)

    report = run_hf_retrieval_supervised_study(
        module_name="hs",
        dataset_name="synthetic/retrieval",
        encoder="hash",
        batch_size=1,
        candidate_pool_size=3,
        metrics_ks=(1, 3),
        train_epochs=4,
        learning_rate=5e-2,
        weight_decay=0.0,
        grad_clip_max_norm=1.0,
        device="cpu",
        max_dense_score_elements=4,
        seed=11,
    )

    assert report["metadata"]["study"] == "hf_retrieval_supervised"
    assert set(report["variants"]) == {"dense_trained", "hs_grab_trained"}
    assert len(report["variants"]["dense_trained"]["history"]["train_loss"]) == 5
    assert report["variants"]["dense_trained"]["best_epoch"] >= 0
    assert report["variants"]["hs_grab_trained"]["selection_metric"] == "ndcg_at_3"
    assert report["candidate_pool_diagnostics"]["train"]["candidate_pool_hit_rate"] == 1.0
    assert math.isfinite(report["variants"]["dense_trained"]["eval_metrics"]["ndcg_at_1"])
    assert (
        report["variants"]["dense_trained"]["history"]["train_loss"][-1]
        <= report["variants"]["dense_trained"]["history"]["train_loss"][0]
    )

    markdown = render_hf_retrieval_supervised_markdown(report)
    assert "dense_trained" in markdown
    assert "hs_grab_trained" in markdown
    assert "Best epoch" in markdown


def test_supervised_retrieval_study_rejects_invalid_hybrid_score_blend() -> None:
    with pytest.raises(ValueError, match="hybrid_score_blend_init"):
        run_hf_retrieval_supervised_study(
            module_name="hybrid",
            dataset_name="synthetic/retrieval",
            encoder="hash",
            batch_size=1,
            candidate_pool_size=3,
            metrics_ks=(1, 3),
            train_epochs=1,
            learning_rate=1e-2,
            weight_decay=0.0,
            grad_clip_max_norm=1.0,
            hybrid_score_blend_init=1.5,
            device="cpu",
        )
