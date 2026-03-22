from __future__ import annotations

import pytest
import torch


pytest.importorskip("torch")

from grab_torch import (
    classification_probabilities_from_hidden,
    summarize_classification_probabilities,
    summarize_hidden_classification,
)


def test_summarize_classification_probabilities_reports_perfect_predictions() -> None:
    """Perfect predictions should have near-zero loss and calibration error."""

    probs = torch.tensor(
        [
            [[0.99, 0.01], [0.02, 0.98]],
            [[0.97, 0.03], [0.01, 0.99]],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)

    summary = summarize_classification_probabilities(probs, labels, eps=1e-8)

    assert summary["class_accuracy_mean"] == pytest.approx(1.0, abs=1e-6)
    assert summary["class_nll_mean"] < 0.03
    assert summary["class_brier_mean"] < 0.003
    assert summary["class_ece_mean"] < 0.03
    assert summary["class_selective_risk_at_80_coverage"] == pytest.approx(0.0, abs=1e-6)


def test_hidden_classification_summary_respects_memory_mask() -> None:
    """Masked class memories should be excluded from the derived class probabilities."""

    hidden = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    memory = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor([0], dtype=torch.long)
    memory_mask = torch.tensor([True, False, True], dtype=torch.bool)

    probs = classification_probabilities_from_hidden(
        hidden,
        memory,
        beta=12.0,
        memory_mask=memory_mask,
        eps=1e-8,
    )
    summary = summarize_hidden_classification(
        hidden,
        memory,
        labels,
        beta=12.0,
        memory_mask=memory_mask,
        eps=1e-8,
    )

    assert probs.shape == (1, 1, 3)
    assert probs[0, 0, 1].item() == pytest.approx(0.0, abs=1e-8)
    assert summary["class_accuracy_mean"] == pytest.approx(1.0, abs=1e-6)
    assert summary["class_target_mass_mean"] > 0.99
