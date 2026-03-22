from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize vectors along the last axis."""

    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), a_min=eps, a_max=None)


def _build_case(
    distractor_count: int,
    *,
    hidden_dim: int,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic retrieval case with one true target and many distractors."""

    target = np.zeros((hidden_dim,), dtype=np.float32)
    target[0] = 1.0

    distractors = rng.normal(size=(distractor_count, hidden_dim)).astype(np.float32)
    distractors = distractors - (distractors @ target)[:, None] * target[None, :]
    distractors = _normalize(distractors)
    memory = np.concatenate([target[None, :], distractors], axis=0)

    hidden_noise = rng.normal(size=(batch_size, 1, hidden_dim)).astype(np.float32)
    hidden_noise[..., 0] = 0.0
    x = _normalize((0.62 * target[None, None, :]) + (0.38 * hidden_noise))

    num_memories = distractor_count + 1
    base_logits = np.full((batch_size, 1, num_memories), -0.05, dtype=np.float32)
    base_logits[..., 0] = 0.05
    base_logits += rng.normal(scale=0.01, size=base_logits.shape).astype(np.float32)

    mark_signal = np.full((batch_size, 1, num_memories), -0.25, dtype=np.float32)
    mark_signal[..., 0] = 1.0

    target_batch = np.broadcast_to(target.reshape(1, 1, -1), x.shape)
    return x, memory, base_logits, mark_signal, target_batch


def _run_torch_demo(
    distractor_counts: list[int],
    *,
    hidden_dim: int,
    batch_size: int,
    seed: int,
) -> tuple[dict[str, Any], Any]:
    """Run the synthetic retrieval demo with the torch backend."""

    import torch

    from grab_torch import GRABConfig, HybridGRAB, save_metrics_json

    rng = np.random.default_rng(seed)
    summary: dict[str, Any] = {
        "distractor_counts": [],
        "baseline_cosine_mean": [],
        "updated_cosine_mean": [],
        "cosine_gain_mean": [],
        "baseline_target_coeff_mean": [],
        "updated_target_coeff_mean": [],
        "retrieval_norm_mean": [],
    }
    last_backend_metrics: dict[str, Any] = {}

    for distractor_count in distractor_counts:
        x, memory, base_logits, mark_signal, target_batch = _build_case(
            distractor_count,
            hidden_dim=hidden_dim,
            batch_size=batch_size,
            rng=rng,
        )
        model = HybridGRAB(
            GRABConfig(
                hidden_dim=hidden_dim,
                num_memories=distractor_count + 1,
                num_steps=2,
                eta=1.0,
                lambda_base=1.0,
                tau=0.25,
                beta=8.0,
                temperature=0.7,
                gate_init=1.0,
                metrics_top_k=1,
            )
        )

        with torch.no_grad():
            hidden, coeffs, _, metrics = model(
                torch.tensor(x, dtype=torch.float32),
                torch.tensor(memory, dtype=torch.float32),
                torch.tensor(base_logits, dtype=torch.float32),
                torch.tensor(mark_signal, dtype=torch.float32),
            )

        baseline_cosine = float(np.mean(np.sum(x * target_batch, axis=-1)))
        updated_cosine = float(np.mean(np.sum(hidden.detach().cpu().numpy() * target_batch, axis=-1)))
        baseline_coeffs = torch.softmax(torch.tensor(base_logits, dtype=torch.float32), dim=-1)
        updated_target_coeff = float(coeffs[..., 0].mean().item())
        retrieval_norm_mean = float(metrics["hybrid_retrieval_norm"].mean().item())

        summary["distractor_counts"].append(distractor_count)
        summary["baseline_cosine_mean"].append(baseline_cosine)
        summary["updated_cosine_mean"].append(updated_cosine)
        summary["cosine_gain_mean"].append(updated_cosine - baseline_cosine)
        summary["baseline_target_coeff_mean"].append(float(baseline_coeffs[..., 0].mean().item()))
        summary["updated_target_coeff_mean"].append(updated_target_coeff)
        summary["retrieval_norm_mean"].append(retrieval_norm_mean)
        last_backend_metrics = {
            "hs_cosine_delta_mean": float(metrics["hs_cosine_delta"].mean().item()),
            "cs_coeff_entropy_mean": float(metrics["cs_coeff_entropy"].mean().item()),
            "hybrid_retrieval_norm_mean": retrieval_norm_mean,
        }

    return summary, (save_metrics_json, last_backend_metrics)


def _run_jax_demo(
    distractor_counts: list[int],
    *,
    hidden_dim: int,
    batch_size: int,
    seed: int,
) -> tuple[dict[str, Any], Any]:
    """Run the synthetic retrieval demo with the JAX backend."""

    import jax.numpy as jnp

    from grab_jax import GRABConfig, HybridGRAB, save_metrics_json

    rng = np.random.default_rng(seed)
    summary: dict[str, Any] = {
        "distractor_counts": [],
        "baseline_cosine_mean": [],
        "updated_cosine_mean": [],
        "cosine_gain_mean": [],
        "baseline_target_coeff_mean": [],
        "updated_target_coeff_mean": [],
        "retrieval_norm_mean": [],
    }
    last_backend_metrics: dict[str, Any] = {}

    for distractor_count in distractor_counts:
        x, memory, base_logits, mark_signal, target_batch = _build_case(
            distractor_count,
            hidden_dim=hidden_dim,
            batch_size=batch_size,
            rng=rng,
        )
        model = HybridGRAB(
            GRABConfig(
                hidden_dim=hidden_dim,
                num_memories=distractor_count + 1,
                num_steps=2,
                eta=1.0,
                lambda_base=1.0,
                tau=0.25,
                beta=8.0,
                temperature=0.7,
                gate_init=1.0,
                metrics_top_k=1,
            )
        )

        hidden, coeffs, _, metrics = model(
            jnp.asarray(x),
            jnp.asarray(memory),
            jnp.asarray(base_logits),
            jnp.asarray(mark_signal),
        )

        baseline_cosine = float(np.mean(np.sum(x * target_batch, axis=-1)))
        updated_cosine = float(np.mean(np.sum(np.asarray(hidden) * target_batch, axis=-1)))
        baseline_coeffs = np.exp(base_logits - np.max(base_logits, axis=-1, keepdims=True))
        baseline_coeffs = baseline_coeffs / np.sum(baseline_coeffs, axis=-1, keepdims=True)
        updated_target_coeff = float(np.asarray(coeffs[..., 0]).mean())
        retrieval_norm_mean = float(np.asarray(metrics["hybrid_retrieval_norm"]).mean())

        summary["distractor_counts"].append(distractor_count)
        summary["baseline_cosine_mean"].append(baseline_cosine)
        summary["updated_cosine_mean"].append(updated_cosine)
        summary["cosine_gain_mean"].append(updated_cosine - baseline_cosine)
        summary["baseline_target_coeff_mean"].append(float(np.asarray(baseline_coeffs[..., 0]).mean()))
        summary["updated_target_coeff_mean"].append(updated_target_coeff)
        summary["retrieval_norm_mean"].append(retrieval_norm_mean)
        last_backend_metrics = {
            "hs_cosine_delta_mean": float(np.asarray(metrics["hs_cosine_delta"]).mean()),
            "cs_coeff_entropy_mean": float(np.asarray(metrics["cs_coeff_entropy"]).mean()),
            "hybrid_retrieval_norm_mean": retrieval_norm_mean,
        }

    return summary, (save_metrics_json, last_backend_metrics)


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the retrieval demo."""

    parser = argparse.ArgumentParser(
        description="Run a synthetic HybridGRAB retrieval-with-distractors demo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backend", choices=("torch", "jax"), default="torch")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--distractor-counts", nargs="+", type=int, default=[3, 7, 15, 31])
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the selected backend demo and optionally save a JSON report."""

    args = _parse_args()
    if args.backend == "torch":
        summary, (save_metrics_json, backend_metrics) = _run_torch_demo(
            args.distractor_counts,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        summary, (save_metrics_json, backend_metrics) = _run_jax_demo(
            args.distractor_counts,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    print(f"Backend: {args.backend}")
    for index, distractor_count in enumerate(summary["distractor_counts"]):
        print(
            "distractors={count:>2}  cosine={before:.4f}->{after:.4f}  target_coeff={base:.4f}->{updated:.4f}".format(
                count=distractor_count,
                before=summary["baseline_cosine_mean"][index],
                after=summary["updated_cosine_mean"][index],
                base=summary["baseline_target_coeff_mean"][index],
                updated=summary["updated_target_coeff_mean"][index],
            )
        )

    if args.output is not None:
        save_metrics_json(
            {
                "summary": summary,
                "backend_metrics": backend_metrics,
            },
            args.output,
            metadata={
                "backend": args.backend,
                "demo": "retrieval_with_distractors",
                "seed": args.seed,
            },
        )
        print(f"Saved metrics report to {args.output}")


if __name__ == "__main__":
    main()
