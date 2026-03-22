from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import (
    render_hf_retrieval_hypothesis_markdown,
    run_hf_retrieval_hypothesis,
    save_metrics_json,
)


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    """Parse a comma-separated integer list."""

    items = tuple(int(entry.strip()) for entry in value.split(",") if entry.strip())
    if not items:
        raise argparse.ArgumentTypeError("expected at least one comma-separated integer.")
    return items


def _parse_csv_strings(value: str) -> tuple[str, ...]:
    """Parse a comma-separated string list."""

    items = tuple(entry.strip() for entry in value.split(",") if entry.strip())
    if not items:
        raise argparse.ArgumentTypeError("expected at least one comma-separated string.")
    return items


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the HF retrieval hypothesis runner."""

    parser = argparse.ArgumentParser(
        description="Run a GRAB retrieval hypothesis study on an MTEB/BEIR-style Hugging Face dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--module", choices=("hs", "cs", "hybrid"), required=True)
    parser.add_argument("--dataset", default="mteb/scifact")
    parser.add_argument("--config", type=Path, default=None, help="Optional GRAB config JSON or YAML file.")
    parser.add_argument("--qrels-splits", type=_parse_csv_strings, default=("test",))
    parser.add_argument("--max-query-examples", type=int, default=None)
    parser.add_argument("--max-corpus-examples", type=int, default=None)
    parser.add_argument("--encoder", choices=("hash", "transformer"), default="hash")
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--transformer-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--candidate-pool-size", type=int, default=64)
    parser.add_argument("--metrics-ks", type=_parse_csv_ints, default=(1, 3, 5, 10))
    parser.add_argument(
        "--mark-signal-mode",
        choices=("similarity", "centered_similarity", "self_top1"),
        default="similarity",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the HF retrieval hypothesis study and emit reports."""

    args = _parse_args()
    report = run_hf_retrieval_hypothesis(
        module_name=args.module,
        dataset_name=args.dataset,
        config_path=args.config,
        qrels_splits=args.qrels_splits,
        max_query_examples=args.max_query_examples,
        max_corpus_examples=args.max_corpus_examples,
        encoder=args.encoder,
        feature_dim=args.feature_dim,
        batch_size=args.batch_size,
        transformer_model_name=args.transformer_model,
        max_length=args.max_length,
        device=args.device,
        candidate_pool_size=args.candidate_pool_size,
        metrics_ks=args.metrics_ks,
        mark_signal_mode=args.mark_signal_mode,
        seed=args.seed,
    )
    markdown = render_hf_retrieval_hypothesis_markdown(report)
    print(markdown, end="")

    if args.output_json is not None:
        save_metrics_json(
            report,
            args.output_json,
            metadata={
                "backend": "torch",
                "demo": "run_grab_hf_retrieval_hypothesis",
                "module": args.module,
                "dataset": args.dataset,
            },
        )
        print(f"Saved JSON Hugging Face retrieval report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown Hugging Face retrieval report to {args.output_markdown}")


if __name__ == "__main__":
    main()
