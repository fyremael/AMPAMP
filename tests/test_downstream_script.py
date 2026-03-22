from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from grab_torch import GRABConfig, build_demo_inputs, metrics_to_python


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = REPO_ROOT / ".pytest_tmp"
TEMP_ROOT.mkdir(exist_ok=True)


def _runner_config_payload() -> dict[str, object]:
    """Create a small runner config payload for subprocess tests."""

    return GRABConfig(
        hidden_dim=8,
        num_memories=9,
        num_steps=2,
        beta=8.0,
        eta=1.0,
        lambda_base=1.0,
        tau=0.25,
        gate_init=0.5,
        temperature=0.35,
        anchor_mode="sequence_mean",
        use_entropy_reg=True,
        entropy_reg_weight=0.5,
        use_load_balance_reg=True,
        load_balance_reg_weight=1.0,
        metrics_top_k=1,
    ).to_dict()


def test_downstream_hypothesis_script_emits_reports() -> None:
    """The downstream hypothesis CLI should accept a manifest and write reports."""

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        temp_path = Path(temp_dir)
        config_path = temp_path / "config.yaml"
        inputs_path = temp_path / "hybrid_case.json"
        manifest_path = temp_path / "manifest.yaml"
        output_json = temp_path / "downstream_report.json"
        output_markdown = temp_path / "downstream_report.md"
        script_path = REPO_ROOT / "scripts" / "run_grab_downstream_hypothesis.py"

        config_path.write_text(yaml.safe_dump(_runner_config_payload(), sort_keys=True), encoding="utf-8")
        config = GRABConfig.from_dict(_runner_config_payload())
        inputs, _ = build_demo_inputs("hybrid", config, seed=31, batch_size=4, seq_len=3)
        inputs_path.write_text(json.dumps(metrics_to_python(inputs), indent=2), encoding="utf-8")
        manifest_path.write_text(
            yaml.safe_dump(
                {
                    "module": "hybrid",
                    "config_path": str(config_path),
                    "primary_metric": "output_target_cosine_mean",
                    "baseline_variant": "no_op",
                    "goal": "maximize",
                    "cases": [{"name": "validation", "inputs_path": str(inputs_path)}],
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        command = [
            sys.executable,
            str(script_path),
            "--manifest",
            str(manifest_path),
            "--output-json",
            str(output_json),
            "--output-markdown",
            str(output_markdown),
        ]

        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr or result.stdout
        assert output_json.exists()
        assert output_markdown.exists()

        payload = json.loads(output_json.read_text(encoding="utf-8"))
        markdown = output_markdown.read_text(encoding="utf-8")

        assert payload["metadata"]["backend"] == "torch"
        assert payload["metadata"]["demo"] == "run_grab_downstream_hypothesis"
        assert payload["metrics"]["hypothesis"]["passed"] is True
        assert payload["metrics"]["metadata"]["module"] == "hybrid"
        assert "# GRAB Downstream Hypothesis Report" in markdown
        assert "Saved JSON downstream hypothesis report" in result.stdout
        assert "Saved Markdown downstream hypothesis report" in result.stdout
