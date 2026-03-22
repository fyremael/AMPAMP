from __future__ import annotations

import pytest
import torch


pytest.importorskip("torch")

from grab_torch.hf_text import (
    build_text_classification_grab_inputs,
    encode_texts,
    run_hf_text_classification_hypothesis,
)


def _sample_text_records() -> dict[str, object]:
    """Create a small non-synthetic-looking text classification task."""

    return {
        "dataset_name": "unit_test_news",
        "subset_name": None,
        "text_column": "text",
        "label_column": "label",
        "label_names": ["finance", "sports", "science"],
        "train": {
            "texts": [
                "market stocks finance earnings outlook",
                "investors market stocks portfolio gains",
                "football match stadium league fans",
                "basketball playoffs coach stadium win",
                "space launch orbit telescope mission",
                "science research orbit telescope data",
            ],
            "labels": [0, 0, 1, 1, 2, 2],
        },
        "eval": {
            "validation": {
                "texts": [
                    "market outlook investors stocks",
                    "league coach stadium playoffs",
                    "orbit mission telescope science",
                ],
                "labels": [0, 1, 2],
            },
            "test": {
                "texts": [
                    "portfolio finance market gains",
                    "football league fans stadium",
                    "launch telescope orbit data",
                ],
                "labels": [0, 1, 2],
            },
        },
    }


def test_encode_texts_hash_is_deterministic() -> None:
    """The default hash encoder should be deterministic across repeated calls."""

    texts = ["market stocks finance", "space telescope mission"]
    first = encode_texts(texts, encoder="hash", feature_dim=64, batch_size=2)
    second = encode_texts(texts, encoder="hash", feature_dim=64, batch_size=2)

    assert first.shape == (2, 64)
    assert torch.allclose(first, second)


def test_build_text_classification_grab_inputs_returns_expected_shapes() -> None:
    """Text inputs should convert into runner-format tensors for hybrid evaluation."""

    records = _sample_text_records()
    inputs, metadata = build_text_classification_grab_inputs(
        "hybrid",
        train_texts=records["train"]["texts"],
        train_labels=records["train"]["labels"],
        eval_texts=records["eval"]["validation"]["texts"],
        eval_labels=records["eval"]["validation"]["labels"],
        encoder="hash",
        feature_dim=64,
        batch_size=2,
        beta=6.0,
    )

    assert inputs["x"].shape == (3, 64)
    assert inputs["memory"].shape == (3, 64)
    assert inputs["base_logits"].shape == (3, 3)
    assert inputs["mark_signal"].shape == (3, 3)
    assert inputs["labels"].shape == (3,)
    assert inputs["target"].shape == (3, 64)
    assert metadata["feature_dim"] == 64
    assert metadata["num_classes"] == 3


def test_run_hf_text_classification_hypothesis_uses_loaded_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """The HF text hypothesis runner should expose stricter real-data defaults."""

    records = _sample_text_records()

    def _fake_loader(*args, **kwargs):  # type: ignore[no-untyped-def]
        return records

    monkeypatch.setattr("grab_torch.hf_text.load_hf_text_classification_data", _fake_loader)

    report = run_hf_text_classification_hypothesis(
        module_name="hybrid",
        dataset_name="unit_test_news",
        encoder="hash",
        feature_dim=64,
        batch_size=2,
    )

    assert report["metadata"]["study"] == "hf_text_classification_hypothesis"
    assert report["metadata"]["dataset_name"] == "unit_test_news"
    assert report["summary"]["num_cases"] == 2
    assert report["hypothesis"]["primary_metric"] == "class_nll_mean"
    assert report["hypothesis"]["baseline_variant"] == "softmax_retrieval"
    assert report["hypothesis"]["goal"] == "minimize"
    assert "class_nll_mean" in report["aggregates"]["hybrid_grab"]
    assert "class_nll_mean" in report["aggregates"]["softmax_retrieval"]


def test_run_hf_text_classification_hypothesis_supports_cs_records(monkeypatch: pytest.MonkeyPatch) -> None:
    """The HF text runner should also work for coefficient-space evaluation."""

    records = _sample_text_records()

    def _fake_loader(*args, **kwargs):  # type: ignore[no-untyped-def]
        return records

    monkeypatch.setattr("grab_torch.hf_text.load_hf_text_classification_data", _fake_loader)

    report = run_hf_text_classification_hypothesis(
        module_name="cs",
        dataset_name="unit_test_news",
        encoder="hash",
        feature_dim=64,
        batch_size=2,
    )

    assert report["metadata"]["module"] == "cs"
    assert report["hypothesis"]["primary_metric"] == "class_nll_mean"
    assert "softmax_baseline" in report["aggregates"]


def test_run_hf_text_classification_hypothesis_accepts_metric_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary-metric overrides should flow through to the final report."""

    records = _sample_text_records()

    def _fake_loader(*args, **kwargs):  # type: ignore[no-untyped-def]
        return records

    monkeypatch.setattr("grab_torch.hf_text.load_hf_text_classification_data", _fake_loader)

    report = run_hf_text_classification_hypothesis(
        module_name="cs",
        dataset_name="unit_test_news",
        encoder="hash",
        feature_dim=64,
        batch_size=2,
        primary_metric="target_mass_mean",
        baseline_variant="softmax_baseline",
        goal="maximize",
    )

    assert report["hypothesis"]["primary_metric"] == "target_mass_mean"
    assert report["hypothesis"]["baseline_variant"] == "softmax_baseline"
    assert report["hypothesis"]["goal"] == "maximize"
