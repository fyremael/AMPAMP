# Which GRAB Variant Should I Use?

This page is the short decision guide for choosing between `HSGRAB`, `CSGRAB`, and `HybridGRAB`.

If you want the longer conceptual explanation of what each variant consists of and how the data flows through the family, start with [grab_family_guide.md](/F:/_codex/AMPAMP/docs/grab_family_guide.md).

## Quick Rule

- Use `HSGRAB` when your main object is a hidden vector and you want a geometry-preserving update from retrieved directions.
- Use `CSGRAB` when you already have candidate logits and mainly want sharper, more instrumented routing.
- Use `HybridGRAB` when you have both memory vectors and routing logits, and you can justify the extra complexity with benchmark gains.

## Comparison Table

| Variant | Main Input | Main Output | Best For | Main Cost |
| --- | --- | --- | --- | --- |
| `HSGRAB` | hidden states + memory vectors | updated hidden states | retrieval-driven state updates | memory scoring plus Householder reflections |
| `CSGRAB` | base logits + mark signal | sharpened coefficients and logits | routing or expert selection | recurrent logit updates and regularizer gradients |
| `HybridGRAB` | hidden states + memory vectors + logits | sharpened coefficients plus updated hidden states | systems that need both routing and state movement | combines CS and HS cost |

## Start Here

### Prefer HSGRAB if

- you care most about moving hidden states toward retrieved prototypes
- you do not already have a strong routing/logit stack
- you want norm-preserving updates with explicit degenerate-direction handling

Good first metrics:

- `cosine_delta`
- `retrieval_norm`
- `coeff_entropy`

### Prefer CSGRAB if

- you already have candidate scores or expert logits
- you want sharper routing without introducing vector reflections
- you care about entropy, top-k mass, and router load more than hidden-state geometry

Good first metrics:

- `coeff_entropy`
- `top_k_mass`
- `router_load`
- `regularizer_grad_norm`

### Prefer HybridGRAB if

- your system already produces both hidden vectors and routing logits
- you want CS sharpening before HS state updates
- you can afford more instrumentation and a slightly heavier forward path

Good first metrics:

- `cs_coeff_entropy`
- `hs_cosine_delta`
- `hybrid_retrieval_norm`
- target-mass or cosine improvements versus a softmax or no-op baseline

## Practical Tradeoffs

### HSGRAB

Strengths:

- directly updates hidden states
- keeps the geometric interpretation clear
- robust to degenerate reflection directions

Watch for:

- weak gains if gating is near zero
- memory scoring quality dominating downstream behavior

### CSGRAB

Strengths:

- simplest path when logits already exist
- strongest router-level instrumentation
- easy to benchmark against a plain softmax baseline

Watch for:

- overly aggressive sharpening when temperature is too low
- router collapse if entropy and load-balance regularization are both too weak

### HybridGRAB

Strengths:

- strongest option when both routing and state updates matter
- can improve coefficient mass and hidden-state alignment together

Watch for:

- more moving parts to tune
- retrieval and HS gating interacting in ways that can hide where gains are coming from

## Suggested Adoption Order

1. Start with `CSGRAB` if your current model is already logit-heavy.
2. Start with `HSGRAB` if your current model is already retrieval-heavy.
3. Move to `HybridGRAB` only after you can measure what each branch buys you separately.

## Benchmarking Advice

- Compare against a no-op baseline for hidden-state tasks.
- Compare against plain softmax for routing tasks.
- For Hybrid, look at both retrieval quality and routing sharpness; one improving while the other degrades is a sign to revisit temperature, gate, or recurrence depth.
