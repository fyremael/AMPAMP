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


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Apply a stable softmax along the final axis."""

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


def _coefficient_entropy(coeffs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute entropy along the routing axis."""

    safe_coeffs = np.clip(coeffs, a_min=eps, a_max=None)
    return -np.sum(coeffs * np.log(safe_coeffs), axis=-1)


def _top1_mass(coeffs: np.ndarray) -> np.ndarray:
    """Return the top-1 routing mass for each token."""

    return np.max(coeffs, axis=-1)


def _router_load(coeffs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute average router load over valid tokens."""

    weights = mask.astype(np.float32)[..., None]
    denom = np.clip(np.sum(weights, axis=1), a_min=1.0, a_max=None)
    return np.sum(coeffs * weights, axis=1) / denom


def _build_case(
    *,
    batch_size: int,
    seq_len: int,
    num_memories: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic routing case with mild expert separation and token masking."""

    target_indices = np.arange(batch_size * seq_len, dtype=np.int64).reshape(batch_size, seq_len) % num_memories
    base_logits = rng.normal(scale=0.03, size=(batch_size, seq_len, num_memories)).astype(np.float32)
    base_logits[..., 0] += 0.18

    mark_signal = np.full((batch_size, seq_len, num_memories), -0.12, dtype=np.float32)
    for batch_index in range(batch_size):
        for token_index in range(seq_len):
            mark_signal[batch_index, token_index, target_indices[batch_index, token_index]] = 0.48

    mask = np.ones((batch_size, seq_len), dtype=bool)
    mask[:, -1] = False
    return base_logits, mark_signal, mask


def _summarize(coeffs: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Collect user-facing routing summary metrics."""

    entropy = _coefficient_entropy(coeffs)[mask]
    top1 = _top1_mass(coeffs)[mask]
    load = _router_load(coeffs, mask)
    uniform = np.full((coeffs.shape[-1],), 1.0 / coeffs.shape[-1], dtype=np.float32)
    load_distance = np.linalg.norm(load - uniform[None, :], axis=-1)
    return {
        "entropy_mean": float(entropy.mean()),
        "top1_mass_mean": float(top1.mean()),
        "router_load": load.tolist(),
        "router_load_distance_mean": float(load_distance.mean()),
    }


def _run_torch_demo(
    *,
    batch_size: int,
    seq_len: int,
    num_memories: int,
    seed: int,
) -> tuple[dict[str, Any], Any]:
    """Run the synthetic routing demo with the torch backend."""

    import torch

    from grab_torch import CSGRAB, GRABConfig, save_metrics_json

    rng = np.random.default_rng(seed)
    base_logits, mark_signal, mask = _build_case(
        batch_size=batch_size,
        seq_len=seq_len,
        num_memories=num_memories,
        rng=rng,
    )

    baseline = _softmax(base_logits)
    sharp_model = CSGRAB(
        GRABConfig(
            hidden_dim=num_memories,
            num_memories=num_memories,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=2.0,
            temperature=0.75,
            use_entropy_reg=True,
            entropy_reg_weight=0.5,
            metrics_top_k=1,
        )
    )
    balanced_model = CSGRAB(
        GRABConfig(
            hidden_dim=num_memories,
            num_memories=num_memories,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=2.0,
            temperature=0.75,
            use_entropy_reg=True,
            entropy_reg_weight=0.5,
            use_load_balance_reg=True,
            load_balance_reg_weight=2.5,
            metrics_top_k=1,
        )
    )

    with torch.no_grad():
        sharp_coeffs, _, sharp_metrics = sharp_model(
            torch.tensor(base_logits, dtype=torch.float32),
            torch.tensor(mark_signal, dtype=torch.float32),
            mask=torch.tensor(mask, dtype=torch.bool),
        )
        balanced_coeffs, _, balanced_metrics = balanced_model(
            torch.tensor(base_logits, dtype=torch.float32),
            torch.tensor(mark_signal, dtype=torch.float32),
            mask=torch.tensor(mask, dtype=torch.bool),
        )

    summary = {
        "baseline": _summarize(baseline, mask),
        "sharp": _summarize(sharp_coeffs.detach().cpu().numpy(), mask),
        "balanced": _summarize(balanced_coeffs.detach().cpu().numpy(), mask),
    }
    backend_metrics = {
        "sharp_coeff_entropy_mean": float(sharp_metrics["coeff_entropy"][mask].mean().item()),
        "sharp_top_k_mass_mean": float(sharp_metrics["top_k_mass"][mask].mean().item()),
        "balanced_router_load": balanced_metrics["router_load"].detach().cpu().tolist(),
    }
    return summary, (save_metrics_json, backend_metrics)


def _run_jax_demo(
    *,
    batch_size: int,
    seq_len: int,
    num_memories: int,
    seed: int,
) -> tuple[dict[str, Any], Any]:
    """Run the synthetic routing demo with the JAX backend."""

    import jax.numpy as jnp

    from grab_jax import CSGRAB, GRABConfig, save_metrics_json

    rng = np.random.default_rng(seed)
    base_logits, mark_signal, mask = _build_case(
        batch_size=batch_size,
        seq_len=seq_len,
        num_memories=num_memories,
        rng=rng,
    )

    baseline = _softmax(base_logits)
    sharp_model = CSGRAB(
        GRABConfig(
            hidden_dim=num_memories,
            num_memories=num_memories,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=2.0,
            temperature=0.75,
            use_entropy_reg=True,
            entropy_reg_weight=0.5,
            metrics_top_k=1,
        )
    )
    balanced_model = CSGRAB(
        GRABConfig(
            hidden_dim=num_memories,
            num_memories=num_memories,
            num_steps=3,
            eta=1.0,
            lambda_base=1.0,
            tau=2.0,
            temperature=0.75,
            use_entropy_reg=True,
            entropy_reg_weight=0.5,
            use_load_balance_reg=True,
            load_balance_reg_weight=2.5,
            metrics_top_k=1,
        )
    )

    sharp_coeffs, _, sharp_metrics = sharp_model(
        jnp.asarray(base_logits),
        jnp.asarray(mark_signal),
        mask=jnp.asarray(mask),
    )
    balanced_coeffs, _, balanced_metrics = balanced_model(
        jnp.asarray(base_logits),
        jnp.asarray(mark_signal),
        mask=jnp.asarray(mask),
    )

    summary = {
        "baseline": _summarize(baseline, mask),
        "sharp": _summarize(np.asarray(sharp_coeffs), mask),
        "balanced": _summarize(np.asarray(balanced_coeffs), mask),
    }
    backend_metrics = {
        "sharp_coeff_entropy_mean": float(np.asarray(sharp_metrics["coeff_entropy"])[mask].mean()),
        "sharp_top_k_mass_mean": float(np.asarray(sharp_metrics["top_k_mass"])[mask].mean()),
        "balanced_router_load": np.asarray(balanced_metrics["router_load"]).tolist(),
    }
    return summary, (save_metrics_json, backend_metrics)


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments for the routing demo."""

    parser = argparse.ArgumentParser(
        description="Run a synthetic CSGRAB routing-sharpening demo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backend", choices=("torch", "jax"), default="torch")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--num-memories", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the selected backend demo and optionally save a JSON report."""

    args = _parse_args()
    if args.backend == "torch":
        summary, (save_metrics_json, backend_metrics) = _run_torch_demo(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            num_memories=args.num_memories,
            seed=args.seed,
        )
    else:
        summary, (save_metrics_json, backend_metrics) = _run_jax_demo(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            num_memories=args.num_memories,
            seed=args.seed,
        )

    print(f"Backend: {args.backend}")
    print(
        "baseline entropy={baseline:.4f}  sharp entropy={sharp:.4f}  balanced entropy={balanced:.4f}".format(
            baseline=summary["baseline"]["entropy_mean"],
            sharp=summary["sharp"]["entropy_mean"],
            balanced=summary["balanced"]["entropy_mean"],
        )
    )
    print(
        "baseline top1={baseline:.4f}  sharp top1={sharp:.4f}  balanced load distance={balanced:.4f}".format(
            baseline=summary["baseline"]["top1_mass_mean"],
            sharp=summary["sharp"]["top1_mass_mean"],
            balanced=summary["balanced"]["router_load_distance_mean"],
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
                "demo": "routing_sharpening",
                "seed": args.seed,
            },
        )
        print(f"Saved metrics report to {args.output}")


if __name__ == "__main__":
    main()
