from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from grab_torch.training_examples import (
    run_toy_cs_grab_training,
    run_toy_hs_grab_training,
    run_toy_hybrid_grab_training,
)


def test_toy_hs_grab_training_improves_retrieval_metrics() -> None:
    """The toy HS training loop should improve cosine and target mass."""

    report = run_toy_hs_grab_training(steps=12, train_size=48, eval_size=48)
    summary = report["summary"]
    optimizer_history = report["optimizer_history"]
    optimizer_summary = report["optimizer_summary"]

    assert summary["final_train_output_cosine_mean"] > summary["initial_train_output_cosine_mean"] + 0.2
    assert summary["final_train_target_mass_mean"] > summary["initial_train_target_mass_mean"] + 0.2
    assert summary["final_eval_output_cosine_mean"] > summary["initial_eval_output_cosine_mean"] + 0.15
    assert summary["final_train_loss"] < summary["initial_train_loss"]
    assert summary["final_eval_loss"] < summary["initial_eval_loss"]
    assert len(optimizer_history["pre_clip_grad_norm"]) == 12
    assert len(optimizer_history["update_norm"]) == 12
    assert optimizer_summary["max_pre_clip_grad_norm"] >= optimizer_summary["max_clipped_grad_norm"] > 0.0
    assert 0.0 < optimizer_summary["min_clip_fraction"] <= 1.0
    assert optimizer_summary["max_update_to_parameter_ratio"] > 0.0
    assert optimizer_summary["mean_gradient_finite_fraction"] == pytest.approx(1.0)


def test_toy_cs_grab_training_improves_routing_metrics() -> None:
    """The toy CS training loop should improve target routing mass and accuracy."""

    report = run_toy_cs_grab_training(steps=12, train_size=64, eval_size=64)
    summary = report["summary"]
    optimizer_history = report["optimizer_history"]
    optimizer_summary = report["optimizer_summary"]

    assert summary["final_train_target_mass_mean"] > summary["initial_train_target_mass_mean"] + 0.35
    assert summary["final_train_target_accuracy_mean"] > summary["initial_train_target_accuracy_mean"] + 0.45
    assert summary["final_eval_target_accuracy_mean"] > summary["initial_eval_target_accuracy_mean"] + 0.25
    assert summary["final_train_loss"] < summary["initial_train_loss"]
    assert summary["final_eval_loss"] < summary["initial_eval_loss"]
    assert len(optimizer_history["pre_clip_grad_norm"]) == 12
    assert len(optimizer_history["clip_fraction"]) == 12
    assert optimizer_summary["max_update_norm"] > 0.0
    assert optimizer_summary["trainable_parameter_count"] > 0.0
    assert optimizer_summary["mean_parameters_with_grad_fraction"] == pytest.approx(1.0)


def test_toy_hybrid_grab_training_improves_retrieval_and_routing_metrics() -> None:
    """The toy Hybrid training loop should improve both output cosine and coefficient quality."""

    report = run_toy_hybrid_grab_training(steps=12, train_size=48, eval_size=48)
    summary = report["summary"]
    optimizer_history = report["optimizer_history"]
    optimizer_summary = report["optimizer_summary"]

    assert summary["final_train_output_cosine_mean"] > summary["initial_train_output_cosine_mean"] + 0.25
    assert summary["final_train_target_mass_mean"] > summary["initial_train_target_mass_mean"] + 0.25
    assert summary["final_eval_target_mass_mean"] > summary["initial_eval_target_mass_mean"] + 0.2
    assert summary["final_train_loss"] < summary["initial_train_loss"]
    assert summary["final_eval_loss"] < summary["initial_eval_loss"]
    assert len(optimizer_history["parameter_norm"]) == 12
    assert len(optimizer_history["post_step_parameter_norm"]) == 12
    assert optimizer_summary["max_update_to_parameter_ratio"] > 0.0
    assert optimizer_summary["mean_gradient_finite_fraction"] == pytest.approx(1.0)
