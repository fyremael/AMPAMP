from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from grab_torch import save_metrics_json
from grab_torch.training_examples import run_toy_hybrid_grab_training


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the Hybrid training example."""

    parser = argparse.ArgumentParser(
        description="Train a toy torch HybridGRAB retrieval model and optionally save a JSON report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--grad-clip-max-norm", type=float, default=1.0)
    parser.add_argument("--feature-dim", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--num-memories", type=int, default=5)
    parser.add_argument("--train-size", type=int, default=96)
    parser.add_argument("--eval-size", type=int, default=96)
    parser.add_argument("--noise-scale", type=float, default=0.45)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the toy Hybrid training example and optionally write a JSON report."""

    args = _parse_args()
    report = run_toy_hybrid_grab_training(
        seed=args.seed,
        steps=args.steps,
        lr=args.lr,
        grad_clip_max_norm=args.grad_clip_max_norm,
        feature_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        num_memories=args.num_memories,
        train_size=args.train_size,
        eval_size=args.eval_size,
        noise_scale=args.noise_scale,
    )
    summary = report["summary"]

    print(
        "HybridGRAB train cosine={before:.4f}->{after:.4f}  eval target mass={eval_before:.4f}->{eval_after:.4f}".format(
            before=summary["initial_train_output_cosine_mean"],
            after=summary["final_train_output_cosine_mean"],
            eval_before=summary["initial_eval_target_mass_mean"],
            eval_after=summary["final_eval_target_mass_mean"],
        )
    )

    if args.output is not None:
        save_metrics_json(
            report,
            args.output,
            metadata={"backend": "torch", "demo": "train_hybrid_grab_toy", "seed": args.seed},
        )
        print(f"Saved metrics report to {args.output}")


if __name__ == "__main__":
    main()
