from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import (
    render_hf_text_classification_hypothesis_markdown,
    run_hf_text_classification_hypothesis,
    save_metrics_json,
)


def _parse_csv(value: str) -> tuple[str, ...]:
    """Parse a comma-separated string list."""

    entries = tuple(item.strip() for item in value.split(",") if item.strip())
    if not entries:
        raise argparse.ArgumentTypeError("expected at least one comma-separated entry.")
    return entries


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the Hugging Face text hypothesis runner."""

    parser = argparse.ArgumentParser(
        description="Run a GRAB downstream hypothesis study on a Hugging Face text classification dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--module", choices=("hs", "cs", "hybrid"), required=True)
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset name or local datasets path.")
    parser.add_argument("--subset", default=None, help="Optional dataset subset/config name.")
    parser.add_argument("--config", type=Path, default=None, help="Optional GRAB config JSON or YAML file.")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-splits", type=_parse_csv, default=("test",))
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--max-train-examples", type=int, default=20000)
    parser.add_argument("--max-eval-examples", type=int, default=4000)
    parser.add_argument("--encoder", choices=("hash", "transformer"), default="hash")
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--transformer-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--mark-signal-mode",
        choices=("similarity", "centered_similarity", "self_top1"),
        default="similarity",
    )
    parser.add_argument("--primary-metric", default=None)
    parser.add_argument("--baseline-variant", default=None)
    parser.add_argument("--goal", choices=("maximize", "minimize"), default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the Hugging Face text hypothesis study and emit reports."""

    args = _parse_args()
    report = run_hf_text_classification_hypothesis(
        module_name=args.module,
        dataset_name=args.dataset,
        subset_name=args.subset,
        config_path=args.config,
        train_split=args.train_split,
        eval_splits=args.eval_splits,
        text_column=args.text_column,
        label_column=args.label_column,
        max_train_examples=args.max_train_examples,
        max_eval_examples=args.max_eval_examples,
        encoder=args.encoder,
        feature_dim=args.feature_dim,
        batch_size=args.batch_size,
        transformer_model_name=args.transformer_model,
        max_length=args.max_length,
        device=args.device,
        mark_signal_mode=args.mark_signal_mode,
        primary_metric=args.primary_metric,
        baseline_variant=args.baseline_variant,
        goal=args.goal,
        seed=args.seed,
    )
    markdown = render_hf_text_classification_hypothesis_markdown(report)
    print(markdown, end="")

    if args.output_json is not None:
        save_metrics_json(
            report,
            args.output_json,
            metadata={
                "backend": "torch",
                "demo": "run_grab_hf_text_hypothesis",
                "module": args.module,
                "dataset": args.dataset,
            },
        )
        print(f"Saved JSON Hugging Face hypothesis report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown Hugging Face hypothesis report to {args.output_markdown}")


if __name__ == "__main__":
    main()
