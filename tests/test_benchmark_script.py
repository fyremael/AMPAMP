from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = REPO_ROOT / ".pytest_tmp"
TEMP_ROOT.mkdir(exist_ok=True)


def test_benchmark_script_emits_json_and_markdown_reports() -> None:
    """The torch benchmark script should emit machine-readable and Markdown reports."""

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        output_json = Path(temp_dir) / "benchmark.json"
        output_markdown = Path(temp_dir) / "benchmark.md"
        script_path = REPO_ROOT / "scripts" / "benchmark_grab_torch.py"
        command = [
            sys.executable,
            str(script_path),
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--retrieval-batch-size",
            "16",
            "--routing-batch-size",
            "4",
            "--routing-seq-len",
            "5",
            "--hidden-dim",
            "8",
            "--num-memories",
            "9",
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
        assert payload["metadata"]["demo"] == "benchmark_grab_torch"
        assert payload["metrics"]["summary"]["best_routing_variant"] == "cs_grab"
        assert "retrieval" in payload["metrics"]
        assert "routing" in payload["metrics"]
        assert "# GRAB Benchmark Report" in markdown
        assert "## Routing Benchmark" in markdown
        assert "Saved JSON benchmark report" in result.stdout
        assert "Saved Markdown benchmark report" in result.stdout
