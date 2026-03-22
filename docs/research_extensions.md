# Research Extensions

Phase 7 adds a small torch-first experimental layer without changing the stable GRAB modules.

## Experimental Components

### `MultiHeadHybridGRAB`

An experimental wrapper that runs several `HybridGRAB` heads and averages:

- hidden outputs after head-wise HS updates
- coefficient outputs
- logit outputs

It also exposes:

- `head_hidden_stack`
- `head_coeff_stack`
- `head_logit_stack`
- `head_diversity`

Use it when you want to explore whether several slightly different Hybrid heads are more robust than one.

### `ReScoredHybridGRAB`

An experimental Hybrid variant that recomputes similarity scores from the current hidden state at each inner step and injects them back into the coefficient-space update.

This is the first exploration of “re-score or re-retrieve inside Hybrid recurrence” from the roadmap. It does not replace the default `HybridGRAB`; it lives alongside it.

### `adapt_memory_bank`

A functional online memory adaptation helper:

- no hidden state
- no in-place global updates
- returns a new normalized memory bank plus update metrics

Use it when you want to explore coefficient-weighted memory refreshes between batches or evaluation steps.

## Ablation Tooling

The phase-7 ablation runner lives at:

- `grab_torch.run_torch_ablation_suite`
- `grab_torch.render_ablation_markdown`
- `scripts/run_grab_ablations.py`

It currently covers:

- routing regularizer choices across recurrence depths
- default Hybrid versus iterative re-scoring Hybrid
- multi-head Hybrid settings

## Suggested Usage

Start with the stable modules first:

1. `HSGRAB`
2. `CSGRAB`
3. `HybridGRAB`

Then move to the experimental layer only when:

- you already have baseline reports
- you can compare against the stable modules
- you are comfortable treating the results as exploratory rather than default behavior

## Example

```python
from grab_torch import GRABConfig, MultiHeadHybridGRAB

config = GRABConfig(
    hidden_dim=8,
    num_memories=9,
    num_steps=2,
    gate_init=0.25,
    learnable_gate=True,
    anchor_mode="learned",
)
model = MultiHeadHybridGRAB(config, num_heads=3, parameter_jitter_std=0.05, jitter_seed=11)
```

And for ablations:

```bash
python scripts/run_grab_ablations.py --output-json reports/ablations.json --output-markdown reports/ablations.md
```
