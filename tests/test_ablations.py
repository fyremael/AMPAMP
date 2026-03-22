from __future__ import annotations

import pytest


pytest.importorskip("torch")

from grab_torch import render_ablation_markdown, run_torch_ablation_suite


def test_torch_ablation_suite_returns_all_phase_seven_sections() -> None:
    """The ablation suite should return the expected sections and entry grids."""

    report = run_torch_ablation_suite(
        seed=707,
        retrieval_batch_size=12,
        routing_batch_size=4,
        routing_seq_len=5,
        hidden_dim=8,
        num_memories=9,
        recurrence_depths=(1, 2),
        multi_head_choices=(1, 2),
    )

    routing_entries = report["routing_regularizer_ablation"]["entries"]
    iterative_entries = report["iterative_hybrid_ablation"]["entries"]
    multi_head_entries = report["multi_head_ablation"]["entries"]

    assert report["metadata"]["backend"] == "torch"
    assert len(routing_entries) == 8
    assert len(iterative_entries) == 4
    assert len(multi_head_entries) == 2
    assert {entry["name"] for entry in iterative_entries} == {"hybrid", "rescored_hybrid"}
    assert {entry["num_heads"] for entry in multi_head_entries} == {1, 2}
    assert all("entropy_shift_vs_softmax" in entry for entry in routing_entries)
    assert all("cosine_gain_vs_no_op" in entry for entry in iterative_entries)
    assert all("head_diversity_mean" in entry for entry in multi_head_entries)


def test_render_ablation_markdown_includes_all_tables() -> None:
    """Rendered ablation Markdown should include the expected report sections."""

    report = run_torch_ablation_suite(
        seed=707,
        retrieval_batch_size=10,
        routing_batch_size=4,
        routing_seq_len=5,
        hidden_dim=8,
        num_memories=9,
        recurrence_depths=(1,),
        multi_head_choices=(1, 2),
    )

    markdown = render_ablation_markdown(report)

    assert "# GRAB Ablation Report" in markdown
    assert "## Routing Regularizer Ablation" in markdown
    assert "## Iterative Hybrid Ablation" in markdown
    assert "## Multi-Head Hybrid Ablation" in markdown
    assert "## Summary" in markdown
