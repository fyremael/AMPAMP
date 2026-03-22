from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import render_hypothesis_markdown, run_torch_hypothesis_suite, save_metrics_json


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    """Parse a comma-separated integer list for CLI options."""

    entries = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not entries:
        raise argparse.ArgumentTypeError("expected at least one integer.")
    return entries


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the multi-seed hypothesis study."""

    parser = argparse.ArgumentParser(
        description="Run the first multi-seed torch GRAB hypothesis study and optionally save reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seeds", type=_parse_csv_ints, default=(404, 405, 406, 407, 408))
    parser.add_argument("--retrieval-batch-size", type=int, default=64)
    parser.add_argument("--routing-batch-size", type=int, default=8)
    parser.add_argument("--routing-seq-len", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--num-memories", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--recurrence-depths", type=_parse_csv_ints, default=(1, 2, 4))
    parser.add_argument("--multi-head-choices", type=_parse_csv_ints, default=(1, 2, 4))
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the multi-seed hypothesis study and emit reports."""

    args = _parse_args()
    report = run_torch_hypothesis_suite(
        seeds=args.seeds,
        retrieval_batch_size=args.retrieval_batch_size,
        routing_batch_size=args.routing_batch_size,
        routing_seq_len=args.routing_seq_len,
        hidden_dim=args.hidden_dim,
        num_memories=args.num_memories,
        warmup=args.warmup,
        repeats=args.repeats,
        recurrence_depths=args.recurrence_depths,
        multi_head_choices=args.multi_head_choices,
    )
    markdown = render_hypothesis_markdown(report)
    print(markdown, end="")

    if args.output_json is not None:
        save_metrics_json(
            report,
            args.output_json,
            metadata={"backend": "torch", "demo": "run_grab_hypothesis", "seeds": list(args.seeds)},
        )
        print(f"Saved JSON hypothesis report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown hypothesis report to {args.output_markdown}")


if __name__ == "__main__":
    main()
