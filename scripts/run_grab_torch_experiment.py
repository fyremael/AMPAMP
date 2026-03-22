from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import (
    build_demo_inputs,
    load_grab_config_file,
    load_torch_experiment_inputs,
    render_experiment_markdown,
    run_torch_experiment,
    save_metrics_json,
)


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the torch experiment runner."""

    parser = argparse.ArgumentParser(
        description="Run a torch GRAB experiment from a JSON or YAML config file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--module", choices=("hs", "cs", "hybrid"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=None)
    parser.add_argument(
        "--demo-input",
        choices=("default", "retrieval_with_distractors", "routing_sharpening"),
        default="default",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=3)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run a torch GRAB experiment and emit reports."""

    args = _parse_args()
    config = load_grab_config_file(args.config)

    if args.inputs is not None:
        inputs = load_torch_experiment_inputs(args.inputs)
        input_metadata = {"source": "file", "path": str(args.inputs)}
    else:
        inputs, input_metadata = build_demo_inputs(
            args.module,
            config,
            seed=args.seed,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            demo_name=args.demo_input,
        )

    report = run_torch_experiment(
        args.module,
        config,
        inputs,
        input_metadata=input_metadata,
    )
    markdown = render_experiment_markdown(report)
    print(markdown, end="")

    if args.output_json is not None:
        save_metrics_json(
            report,
            args.output_json,
            metadata={
                "backend": "torch",
                "demo": "run_grab_torch_experiment",
                "module": args.module,
                "config_path": str(args.config),
            },
        )
        print(f"Saved JSON experiment report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown experiment report to {args.output_markdown}")


if __name__ == "__main__":
    main()
