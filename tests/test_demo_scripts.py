from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = REPO_ROOT / ".pytest_tmp"
TEMP_ROOT.mkdir(exist_ok=True)

DEMO_CASES: list[tuple[str, str, str]] = []
if importlib.util.find_spec("torch") is not None:
    DEMO_CASES.extend(
        [
            ("demo_retrieval_with_distractors.py", "torch", "retrieval_with_distractors"),
            ("demo_routing_sharpening.py", "torch", "routing_sharpening"),
        ]
    )
if importlib.util.find_spec("jax") is not None:
    DEMO_CASES.extend(
        [
            ("demo_retrieval_with_distractors.py", "jax", "retrieval_with_distractors"),
            ("demo_routing_sharpening.py", "jax", "routing_sharpening"),
        ]
    )

if not DEMO_CASES:
    pytest.skip("requires torch or jax", allow_module_level=True)


@pytest.mark.parametrize(
    ("script_name", "backend", "demo_name"),
    DEMO_CASES,
)
def test_demo_scripts_emit_json_reports(
    script_name: str,
    backend: str,
    demo_name: str,
) -> None:
    """Demo scripts should run successfully and emit machine-readable JSON reports."""

    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
        output_path = Path(temp_dir) / f"{backend}_{script_name}.json"
        script_path = REPO_ROOT / "scripts" / script_name
        command = [
            sys.executable,
            str(script_path),
            "--backend",
            backend,
            "--output",
            str(output_path),
        ]

        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, result.stderr or result.stdout
        assert output_path.exists()

        payload = json.loads(output_path.read_text(encoding="utf-8"))
        assert payload["metadata"]["backend"] == backend
        assert payload["metadata"]["demo"] == demo_name
        assert "summary" in payload["metrics"]
        assert "backend_metrics" in payload["metrics"]
