from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import render_ablation_markdown, run_torch_ablation_suite, save_metrics_json


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    """Parse a comma-separated integer list for CLI ablation options."""

    entries = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not entries:
        raise argparse.ArgumentTypeError("expected at least one integer.")
    return entries


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the phase-7 ablation suite."""

    parser = argparse.ArgumentParser(
        description="Run torch-first GRAB ablations for research extensions and optionally save reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=int, default=707)
    parser.add_argument("--retrieval-batch-size", type=int, default=48)
    parser.add_argument("--routing-batch-size", type=int, default=8)
    parser.add_argument("--routing-seq-len", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--num-memories", type=int, default=9)
    parser.add_argument("--recurrence-depths", type=_parse_csv_ints, default=(1, 2, 4))
    parser.add_argument("--multi-head-choices", type=_parse_csv_ints, default=(1, 2, 4))
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the phase-7 ablation suite and emit JSON/Markdown reports."""

    args = _parse_args()
    report = run_torch_ablation_suite(
        seed=args.seed,
        retrieval_batch_size=args.retrieval_batch_size,
        routing_batch_size=args.routing_batch_size,
        routing_seq_len=args.routing_seq_len,
        hidden_dim=args.hidden_dim,
        num_memories=args.num_memories,
        recurrence_depths=args.recurrence_depths,
        multi_head_choices=args.multi_head_choices,
    )
    markdown = render_ablation_markdown(report)
    print(markdown, end="")

    if args.output_json is not None:
        save_metrics_json(
            report,
            args.output_json,
            metadata={"backend": "torch", "demo": "run_grab_ablations", "seed": args.seed},
        )
        print(f"Saved JSON ablation report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")
        print(f"Saved Markdown ablation report to {args.output_markdown}")


if __name__ == "__main__":
    main()
