from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import (
    render_downstream_hypothesis_markdown,
    run_torch_downstream_hypothesis_file,
    save_metrics_json,
)


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for downstream hypothesis evaluation."""

    parser = argparse.ArgumentParser(
        description="Run a manifest-driven downstream GRAB hypothesis study on exported task tensors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run a downstream hypothesis study and emit reports."""

    args = _parse_args()
    report = run_torch_downstream_hypothesis_file(args.manifest)
    markdown = render_downstream_hypothesis_markdown(report)
    print(markdown, end="")

    if args.output_json is not None:
        save_metrics_json(
            report,
            args.output_json,
            metadata={
                "backend": "torch",
                "demo": "run_grab_downstream_hypothesis",
                "manifest_path": str(args.manifest),
            },
        )
        print(f"Saved JSON downstream hypothesis report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown downstream hypothesis report to {args.output_markdown}")


if __name__ == "__main__":
    main()
