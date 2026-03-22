from __future__ import annotations

import pytest


pytest.importorskip("torch")

from grab_torch import render_benchmark_markdown, run_torch_benchmark_suite


def test_torch_benchmark_suite_reports_expected_improvements() -> None:
    """The benchmark suite should show the intended retrieval and routing gains."""

    report = run_torch_benchmark_suite(
        seed=404,
        retrieval_batch_size=24,
        routing_batch_size=6,
        routing_seq_len=5,
        hidden_dim=8,
        num_memories=9,
        warmup=1,
        repeats=2,
    )

    retrieval = report["retrieval"]["variants"]
    routing = report["routing"]["variants"]

    assert report["metadata"]["backend"] == "torch"
    assert retrieval["softmax_retrieval"]["cosine_gain_vs_no_op"] > 0.1
    assert retrieval["hs_grab"]["cosine_gain_vs_no_op"] > 0.1
    assert retrieval["hybrid_grab"]["output_cosine_mean"] > retrieval["softmax_retrieval"]["output_cosine_mean"]
    assert retrieval["hybrid_grab"]["target_mass_mean"] > retrieval["softmax_retrieval"]["target_mass_mean"]
    assert routing["cs_grab"]["entropy_mean"] < routing["softmax_baseline"]["entropy_mean"]
    assert routing["cs_grab"]["top1_mass_mean"] > routing["softmax_baseline"]["top1_mass_mean"]
    assert routing["cs_grab"]["target_accuracy_mean"] > routing["softmax_baseline"]["target_accuracy_mean"]
    assert report["summary"]["best_retrieval_variant"] == "hybrid_grab"
    assert report["summary"]["best_routing_variant"] == "cs_grab"

    for section in (retrieval, routing):
        for metrics in section.values():
            assert metrics["runtime_ms"] > 0.0
            assert metrics["reported_bytes"] >= metrics["output_bytes"] >= 0


def test_render_benchmark_markdown_includes_phase_four_sections() -> None:
    """Rendered Markdown should expose the core benchmark sections and caveats."""

    report = run_torch_benchmark_suite(
        seed=404,
        retrieval_batch_size=12,
        routing_batch_size=4,
        routing_seq_len=4,
        hidden_dim=8,
        num_memories=7,
        warmup=1,
        repeats=1,
    )

    markdown = render_benchmark_markdown(report)

    assert "# GRAB Benchmark Report" in markdown
    assert "## Retrieval Benchmark" in markdown
    assert "## Routing Benchmark" in markdown
    assert "## Summary" in markdown
    assert "Reported bytes are a deterministic tensor-footprint proxy" in markdown
    assert "`hybrid_grab`" in markdown
    assert "`cs_grab`" in markdown


def test_benchmark_suite_rejects_invalid_settings() -> None:
    """Invalid benchmark settings should raise clear errors."""

    with pytest.raises(ValueError, match="routing_seq_len must be at least 2"):
        run_torch_benchmark_suite(routing_seq_len=1)

    with pytest.raises(ValueError, match="num_memories must be at least 2"):
        run_torch_benchmark_suite(num_memories=1)

    with pytest.raises(ValueError, match="repeats must be positive"):
        run_torch_benchmark_suite(repeats=0)
