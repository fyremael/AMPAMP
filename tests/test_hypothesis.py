from __future__ import annotations

import pytest


pytest.importorskip("torch")

from grab_torch import render_hypothesis_markdown, run_torch_hypothesis_suite


def test_torch_hypothesis_suite_reports_expected_multi_seed_findings() -> None:
    """The first synthetic hypothesis study should pass on the seeded toy cases."""

    report = run_torch_hypothesis_suite(
        seeds=(404, 405),
        retrieval_batch_size=24,
        routing_batch_size=4,
        routing_seq_len=5,
        hidden_dim=8,
        num_memories=9,
        warmup=0,
        repeats=1,
        recurrence_depths=(1, 2),
        multi_head_choices=(1, 2),
    )

    assert report["metadata"]["backend"] == "torch"
    assert report["summary"]["all_primary_hypotheses_passed"] is True
    assert report["hypotheses"]["retrieval_improves_with_grab"]["passed"] is True
    assert report["hypotheses"]["routing_sharpens_with_cs_grab"]["passed"] is True
    assert report["retrieval"]["aggregates"]["hybrid_grab"]["output_cosine_mean"]["mean"] > report["retrieval"]["aggregates"]["softmax_retrieval"]["output_cosine_mean"]["mean"]
    assert report["routing"]["aggregates"]["cs_grab"]["entropy_mean"]["mean"] < report["routing"]["aggregates"]["softmax_baseline"]["entropy_mean"]["mean"]
    assert report["ablations"]["best_iterative_variant_counts"]
    assert report["ablations"]["best_multi_head_setting_counts"]
    assert report["ablations"]["sharpest_routing_variant_counts"]


def test_render_hypothesis_markdown_includes_primary_sections() -> None:
    """Rendered hypothesis Markdown should include the main summary tables."""

    report = run_torch_hypothesis_suite(
        seeds=(404,),
        retrieval_batch_size=16,
        routing_batch_size=4,
        routing_seq_len=4,
        hidden_dim=8,
        num_memories=7,
        warmup=0,
        repeats=1,
        recurrence_depths=(1, 2),
        multi_head_choices=(1, 2),
    )

    markdown = render_hypothesis_markdown(report)

    assert "# GRAB Hypothesis Report" in markdown
    assert "## Primary Checks" in markdown
    assert "## Retrieval Aggregates" in markdown
    assert "## Routing Aggregates" in markdown
    assert "## Ablation Preference Counts" in markdown
    assert "PASS" in markdown


def test_hypothesis_suite_rejects_invalid_settings() -> None:
    """Invalid hypothesis settings should raise clear errors."""

    with pytest.raises(ValueError, match="seeds must contain at least one integer seed"):
        run_torch_hypothesis_suite(seeds=())

    with pytest.raises(ValueError, match="routing_seq_len must be at least 2"):
        run_torch_hypothesis_suite(seeds=(404,), routing_seq_len=1)

    with pytest.raises(ValueError, match="repeats must be positive"):
        run_torch_hypothesis_suite(seeds=(404,), repeats=0)
