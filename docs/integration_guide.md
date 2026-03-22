# Integration Guide

This guide shows the intended call patterns for the current `grab_torch` and `grab_jax` APIs.

## Backends

- `grab_torch` is module-oriented. `HSGRAB`, `CSGRAB`, and `HybridGRAB` are `torch.nn.Module` instances.
- `grab_jax` is lightweight and functional. The classes are callable objects with no hidden parameter store.
- The torch benchmark and runner tooling are torch-first. The core GRAB math is available in both backends.

## Shared Config

Both backends use the same `GRABConfig` fields for the core behavior:

- `hidden_dim`, `num_memories`, `num_steps`
- `beta` for retrieval scoring scale
- `eta`, `lambda_base`, `tau`, and `temperature` for coefficient-space updates
- `gate_init`, `use_gated_residual`, and `learnable_gate`
- `anchor_mode`, `top_k`, `metrics_top_k`, `eps`, and `eps_dir`

## Torch Patterns

### HS-GRAB

```python
import torch
from grab_torch import GRABConfig, HSGRAB

config = GRABConfig(hidden_dim=8, num_memories=16, num_steps=2, gate_init=0.5)
model = HSGRAB(config)

x = torch.randn(4, 3, 8)
memory = torch.randn(16, 8)
mask = torch.tensor([[True, True, False]]).expand(4, 3)

hidden, metrics = model(x, memory, mask=mask)
```

Use `HSGRAB` when you have hidden vectors and a memory bank of prototype directions.

### CS-GRAB

```python
import torch
from grab_torch import GRABConfig, CSGRAB

config = GRABConfig(
    hidden_dim=8,
    num_memories=16,
    num_steps=3,
    eta=1.0,
    lambda_base=1.0,
    tau=0.25,
    temperature=0.7,
)
model = CSGRAB(config)

base_logits = torch.randn(4, 3, 16)
mark_signal = torch.randn(4, 3, 16)
mask = torch.ones(4, 3, dtype=torch.bool)

coeffs, logits, metrics = model(base_logits, mark_signal, mask=mask)
```

Use `CSGRAB` when you already have candidate logits and want sharper, instrumented routing.

### HybridGRAB

```python
import torch
from grab_torch import GRABConfig, HybridGRAB

config = GRABConfig(hidden_dim=8, num_memories=16, num_steps=2, gate_init=0.5)
model = HybridGRAB(config)

x = torch.randn(4, 3, 8)
memory = torch.randn(16, 8)
base_logits = torch.randn(4, 3, 16)
mark_signal = torch.randn(4, 3, 16)

hidden, coeffs, logits, metrics = model(x, memory, base_logits, mark_signal)
```

Use `HybridGRAB` when you have both vector memories and routing logits, and you want CS sharpening before HS state updates.

## JAX Patterns

The JAX side mirrors the torch call signatures, but you construct callable objects instead of `nn.Module` instances.

### HS-GRAB

```python
import jax.numpy as jnp
from grab_jax import GRABConfig, HSGRAB

config = GRABConfig(hidden_dim=8, num_memories=16, num_steps=2, gate_init=0.5)
model = HSGRAB(config)

x = jnp.asarray([[1.0] * 8] * 4).reshape(4, 1, 8)
memory = jnp.ones((16, 8))

hidden, metrics = model(x, memory)
```

### CS-GRAB

```python
import jax.numpy as jnp
from grab_jax import GRABConfig, CSGRAB

config = GRABConfig(hidden_dim=8, num_memories=16, num_steps=3, temperature=0.7)
model = CSGRAB(config)

base_logits = jnp.zeros((4, 3, 16))
mark_signal = jnp.zeros((4, 3, 16))

coeffs, logits, metrics = model(base_logits, mark_signal)
```

### HybridGRAB

```python
import jax.numpy as jnp
from grab_jax import GRABConfig, HybridGRAB

config = GRABConfig(hidden_dim=8, num_memories=16, num_steps=2, gate_init=0.5)
model = HybridGRAB(config)

x = jnp.zeros((4, 3, 8))
memory = jnp.zeros((16, 8))
base_logits = jnp.zeros((4, 3, 16))
mark_signal = jnp.zeros((4, 3, 16))

hidden, coeffs, logits, metrics = model(x, memory, base_logits, mark_signal)
```

## Non-Default JAX Parameters

For default dot-scoring and fixed-gate use, the JAX constructors are simple.

For non-default behavior:

- pass `learned_anchor` when `anchor_mode="learned"`
- pass `bilinear_weight` when `scorer="bilinear"`
- pass `scorer_params` when `scorer="mlp"`
- pass `gate_parameter` when `learnable_gate=True`

That explicitness is intentional. The JAX port stays functional instead of hiding learned state inside a framework-specific module wrapper.

## Integration Checklist

- Feed raw hidden states and memory vectors. The modules normalize internally where required.
- Pick `HS-GRAB` for vector-state updates, `CS-GRAB` for routing updates, and `HybridGRAB` when you need both.
- Use token masks when a sequence contains padding or inactive positions.
- Use memory masks when each batch item has a different set of valid memory entries.
- Expect per-step metrics when `num_steps > 1`; the final metrics dict also includes `step_*` stacks.
- Use `model.eval()` plus `torch.inference_mode()` for deterministic reporting in torch scripts.
