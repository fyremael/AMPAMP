from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import render_benchmark_markdown, run_torch_benchmark_suite, save_metrics_json


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the torch benchmark suite."""

    parser = argparse.ArgumentParser(
        description="Run the torch GRAB benchmark suite and optionally save JSON and Markdown reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=int, default=404)
    parser.add_argument("--retrieval-batch-size", type=int, default=128)
    parser.add_argument("--routing-batch-size", type=int, default=16)
    parser.add_argument("--routing-seq-len", type=int, default=12)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--num-memories", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the torch benchmark suite and emit reports."""

    args = _parse_args()
    report = run_torch_benchmark_suite(
        seed=args.seed,
        retrieval_batch_size=args.retrieval_batch_size,
        routing_batch_size=args.routing_batch_size,
        routing_seq_len=args.routing_seq_len,
        hidden_dim=args.hidden_dim,
        num_memories=args.num_memories,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    markdown = render_benchmark_markdown(report)
    print(markdown, end="")

    if args.output_json is not None:
        save_metrics_json(
            report,
            args.output_json,
            metadata={"backend": "torch", "demo": "benchmark_grab_torch", "seed": args.seed},
        )
        print(f"Saved JSON benchmark report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown benchmark report to {args.output_markdown}")


if __name__ == "__main__":
    main()
