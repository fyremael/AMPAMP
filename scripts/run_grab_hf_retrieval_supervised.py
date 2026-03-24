from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import (
    render_hf_retrieval_supervised_markdown,
    run_hf_retrieval_supervised_study,
    save_metrics_json,
)


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    """Parse a comma-separated integer list."""

    items = tuple(int(entry.strip()) for entry in value.split(",") if entry.strip())
    if not items:
        raise argparse.ArgumentTypeError("expected at least one comma-separated integer.")
    return items


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the supervised HF retrieval runner."""

    parser = argparse.ArgumentParser(
        description="Train a GRAB reranker on Hugging Face retrieval qrels and compare it to a trainable dense baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--module", choices=("hs", "hybrid"), required=True)
    parser.add_argument("--dataset", default="mteb/scifact")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--train-qrels-split", default="train")
    parser.add_argument("--eval-qrels-split", default="test")
    parser.add_argument("--encoder", choices=("hash", "transformer"), default="transformer")
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-max-norm", type=float, default=1.0)
    parser.add_argument("--aux-loss-weight", type=float, default=None)
    parser.add_argument("--candidate-pool-size", type=int, default=256)
    parser.add_argument("--metrics-ks", type=_parse_csv_ints, default=(1, 3, 5, 10))
    parser.add_argument("--max-dense-score-elements", type=int, default=25_000_000)
    parser.add_argument("--transformer-model", default="sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-train-queries", type=int, default=None)
    parser.add_argument("--max-eval-queries", type=int, default=None)
    parser.add_argument("--max-corpus-examples", type=int, default=None)
    parser.add_argument(
        "--mark-signal-mode",
        choices=("similarity", "centered_similarity", "self_top1"),
        default="similarity",
    )
    parser.add_argument("--hybrid-score-blend-init", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the supervised HF retrieval study and emit reports."""

    args = _parse_args()
    report = run_hf_retrieval_supervised_study(
        module_name=args.module,
        dataset_name=args.dataset,
        config_path=args.config,
        train_qrels_split=args.train_qrels_split,
        eval_qrels_split=args.eval_qrels_split,
        encoder=args.encoder,
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        transformer_model_name=args.transformer_model,
        max_length=args.max_length,
        device=args.device,
        candidate_pool_size=args.candidate_pool_size,
        metrics_ks=args.metrics_ks,
        max_dense_score_elements=args.max_dense_score_elements,
        train_epochs=args.train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        grad_clip_max_norm=args.grad_clip_max_norm,
        aux_loss_weight=args.aux_loss_weight,
        max_train_queries=args.max_train_queries,
        max_eval_queries=args.max_eval_queries,
        max_corpus_examples=args.max_corpus_examples,
        mark_signal_mode=args.mark_signal_mode,
        hybrid_score_blend_init=args.hybrid_score_blend_init,
        seed=args.seed,
    )
    markdown = render_hf_retrieval_supervised_markdown(report)
    print(markdown, end="")

    if args.output_json is not None:
        save_metrics_json(
            report,
            args.output_json,
            metadata={
                "backend": "torch",
                "demo": "run_grab_hf_retrieval_supervised",
                "module": args.module,
                "dataset": args.dataset,
            },
        )
        print(f"Saved JSON supervised retrieval report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown supervised retrieval report to {args.output_markdown}")


if __name__ == "__main__":
    main()
