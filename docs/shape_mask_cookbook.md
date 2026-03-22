# Shape and Mask Cookbook

This page collects the accepted input forms and the most common broadcasting patterns.

## Hidden and Logit Inputs

### HS-GRAB

- Batch-only hidden state: `[B, D]`
- Sequence hidden state: `[B, L, D]`
- Shared memory bank: `[K, D]`
- Per-batch memory bank: `[B, K, D]`

Returns:

- hidden output matching the input shape
- metrics with batch or batch-sequence shapes, plus `step_*` stacks in recurrent mode

### CS-GRAB

- Batch-only logits: `[B, K]`
- Sequence logits: `[B, L, K]`

Returns:

- `coeffs` matching the input logit shape
- `logits` matching the input logit shape
- metrics matching the same batch or batch-sequence layout

### HybridGRAB

- hidden input: `[B, D]` or `[B, L, D]`
- memory: `[K, D]` or `[B, K, D]`
- `base_logits`: `[B, K]` or `[B, L, K]`
- `mark_signal`: `[B, K]` or `[B, L, K]`

Returns:

- hidden output matching `x`
- `coeffs` matching the CS input layout
- `logits` matching the CS input layout

## Token Masks

Accepted token-mask forms in HS, CS, and Hybrid:

- `[B]`
- `[B, L]`
- `[B, 1]`
- `[1, L]`

Broadcast target:

- always `[B, L]`

Behavior:

- masked HS tokens keep the incoming hidden state
- masked CS tokens keep the previous recurrent logits and emit zero routing mass
- masked Hybrid tokens skip both the effective retrieval update and the HS state change

## Memory Masks

Accepted memory-mask forms in HS and Hybrid:

- `[K]`
- `[B, K]`
- `[1, K]`

Broadcast target:

- always `[B, K]`

Behavior:

- masked memories receive zero coefficient mass
- Hybrid applies `memory_mask` after CS routing, then renormalizes the remaining mass
- if every memory is masked for a token, retrieval falls back to the current hidden state

## Anchor Shapes

Accepted external anchor forms in HS and Hybrid:

- `[D]`
- `[B, D]`
- `[L, D]`
- `[B, L, D]`

Broadcast target:

- always `[B, L, D]`

Useful patterns:

- use `[D]` for one global anchor direction
- use `[B, D]` for one anchor per example
- use `[L, D]` for a position-dependent anchor shared across the batch
- use `[B, L, D]` for fully explicit anchors

## Common Recipes

### Shared memory bank for all examples

```python
x = torch.randn(8, 12, 64)        # [B, L, D]
memory = torch.randn(32, 64)      # [K, D]
hidden, metrics = hs_grab(x, memory)
```

### Per-example memory banks

```python
x = torch.randn(8, 12, 64)        # [B, L, D]
memory = torch.randn(8, 32, 64)   # [B, K, D]
memory_mask = torch.ones(8, 32, dtype=torch.bool)
hidden, metrics = hs_grab(x, memory, memory_mask=memory_mask)
```

### Batch-only routing

```python
base_logits = torch.randn(8, 32)      # [B, K]
mark_signal = torch.randn(8, 32)      # [B, K]
coeffs, logits, metrics = cs_grab(base_logits, mark_signal)
```

### Sequence routing with padding

```python
base_logits = torch.randn(8, 12, 32)  # [B, L, K]
mark_signal = torch.randn(8, 12, 32)  # [B, L, K]
mask = torch.ones(8, 12, dtype=torch.bool)
mask[:, -2:] = False

coeffs, logits, metrics = cs_grab(base_logits, mark_signal, mask=mask)
```

### Hybrid with a shared anchor

```python
anchor = torch.tensor([1.0] + [0.0] * 63)  # [D]
hidden, coeffs, logits, metrics = hybrid_grab(
    x,
    memory,
    base_logits,
    mark_signal,
    anchor=anchor,
)
```

## Error-Handling Tips

- If you get a hidden-dimension error, check the final axis of `x`, `memory`, and `anchor`.
- If you get a `num_memories` mismatch, check the final axis of logits and the memory-bank length.
- If a mask is rejected, reshape it to one of the documented broadcastable forms instead of relying on implicit expansion.
- If external anchors are cumbersome, prefer `anchor_mode="sequence_mean"` first and only move to explicit anchors when you need tighter control.
