# GRAB Family Guide

This guide explains what "GRAB" means in this repository, what each variant actually does, and how the pieces fit together in practice.

It is intentionally more explanatory than the API docs. The goal is to help a new reader understand the model family before they start reading code or running experiments.

## First Principle

`GRAB` is not a single layer. It is a family of retrieval and routing modules built around the same motif:

1. mark
2. mix
3. sharpen

In this repository, that family includes:

- `HSGRAB`
- `CSGRAB`
- `HybridGRAB`

The mathematical contract for the family lives in [SPEC.md](/F:/_codex/AMPAMP/SPEC.md). The implementation is split across torch and jax backends.

## What "GRAB" Means Here

In plain language, GRAB is a way to use a memory bank or candidate set more aggressively than plain softmax retrieval.

Instead of only computing scores and taking a weighted average, GRAB can:

- sharpen which candidates matter
- turn retrieved evidence into a geometric state update
- instrument what happened at each step
- keep norm behavior controlled through explicit normalization and reflection-based updates

That shared family behavior is why the name `GRAB` appears across several files:

- [config.py](/F:/_codex/AMPAMP/src/grab_torch/config.py)
- [retrieval.py](/F:/_codex/AMPAMP/src/grab_torch/retrieval.py)
- [hs_grab.py](/F:/_codex/AMPAMP/src/grab_torch/hs_grab.py)
- [cs_grab.py](/F:/_codex/AMPAMP/src/grab_torch/cs_grab.py)
- [hybrid.py](/F:/_codex/AMPAMP/src/grab_torch/hybrid.py)

## Shared Building Blocks

All three variants use some subset of the same ingredients.

### 1. Memory scoring

Candidates are scored against a hidden state or query:

`s = beta * (h @ M^T) + bias`

The repo also supports alternatives like top-k masking, bilinear scoring, and MLP scoring, but dot-product retrieval is the common baseline.

### 2. Normalization

The family assumes normalized operation whenever possible:

- hidden states are normalized before geometric updates
- memory directions are normalized before retrieval
- retrieved directions are normalized before reflection-based use

This is why [householder.py](/F:/_codex/AMPAMP/src/grab_torch/householder.py) and `l2_normalize` matter so much.

### 3. Masking and shape handling

The implementation is built to safely handle:

- batch-only inputs
- batch-sequence inputs
- token masks
- memory masks
- broadcast anchors

Those rules are documented in [shape_mask_cookbook.md](/F:/_codex/AMPAMP/docs/shape_mask_cookbook.md).

### 4. Instrumentation

The family emits metrics instead of treating retrieval as a black box.

Common examples:

- coefficient entropy
- top-k mass
- router load
- retrieval norm
- cosine delta
- gate alpha
- per-step traces when recurrence is enabled

Interpretation guidance lives in [metrics_guide.md](/F:/_codex/AMPAMP/docs/metrics_guide.md).

## The Three Variants

### HSGRAB

`HSGRAB` is the hidden-state geometry variant.

Its main job is to update the hidden state itself using retrieved directions on the unit sphere.

It does that with a product of two Householder reflections:

- one reflection built from the current state and the retrieved direction
- one reflection built from the current state and an anchor

In compact form:

- `u = normalize(h - r)`
- `v = normalize(h - c)`
- `h_tilde = H(v) H(u) h`

Then, optionally:

- `h_next = normalize((1 - alpha) * h + alpha * h_tilde)`

So `HSGRAB` is fundamentally a representation update.

It does not just sharpen coefficients. It changes the hidden vector itself.

Use `HSGRAB` when:

- you care about moving hidden states toward or away from retrieved prototypes
- you want norm-stable geometric updates
- you do not already have a strong separate routing stack

Primary files:

- [hs_grab.py](/F:/_codex/AMPAMP/src/grab_torch/hs_grab.py)
- [householder.py](/F:/_codex/AMPAMP/src/grab_torch/householder.py)

### CSGRAB

`CSGRAB` is the coefficient-space variant.

It does not update the hidden vector directly. Instead, it updates logits or routing coefficients over memories or experts.

Its core step is:

`z_next = z + eta * (g - mean(g)) + lambda * (b - mean(b)) - tau * grad_Omega(z)`

Then:

`alpha = softmax(z_next / temperature)`

So `CSGRAB` is fundamentally a routing update.

It is about:

- making target candidates more dominant
- making routing sharper or more structured
- managing entropy and load balance

Use `CSGRAB` when:

- you already have logits and mostly want better routing
- you do not need reflection-based hidden-state movement
- you care more about entropy, top-k mass, and router behavior than geometry

Primary file:

- [cs_grab.py](/F:/_codex/AMPAMP/src/grab_torch/cs_grab.py)

### HybridGRAB

`HybridGRAB` composes the two ideas.

It first uses `CSGRAB` to sharpen coefficients, then uses that sharpened retrieval result inside `HSGRAB`.

So the flow is:

1. start with base logits
2. sharpen them in coefficient space
3. use sharpened coefficients to build a retrieved direction
4. feed that retrieved direction into the hidden-state geometric update

That means `HybridGRAB` changes both:

- which memories matter
- how the hidden state moves

Use `HybridGRAB` when:

- you have both hidden vectors and candidate logits
- you want routing refinement before geometric update
- the extra complexity is justified by downstream gains

Primary file:

- [hybrid.py](/F:/_codex/AMPAMP/src/grab_torch/hybrid.py)

## Side-by-Side Summary

| Variant | Main object it changes | Inputs | Outputs | Main intuition |
| --- | --- | --- | --- | --- |
| `HSGRAB` | hidden state | hidden state + memory bank | updated hidden state + metrics | move the representation geometrically |
| `CSGRAB` | routing distribution | logits + mark signal | sharpened coeffs/logits + metrics | sharpen which candidates matter |
| `HybridGRAB` | both | hidden state + memory bank + logits | updated hidden state + sharpened coeffs/logits + metrics | sharpen first, then move |

## Core Data Flow

### HSGRAB Flow

```mermaid
flowchart LR
    H["Hidden state h"] --> N1["Normalize / prepare"]
    M["Memory bank M"] --> N2["Normalize memories"]
    N1 --> S["Score memories"]
    N2 --> S
    S --> R["Retrieved direction r"]
    N1 --> U["u = normalize(h - r)"]
    R --> U
    N1 --> V["v = normalize(h - c)"]
    C["Anchor c"] --> V
    U --> HH["Householder pair H(v) H(u) h"]
    V --> HH
    HH --> G["Optional gated residual"]
    G --> O["Updated hidden state"]
```

### HybridGRAB Flow

```mermaid
flowchart LR
    H["Hidden state h"] --> Prep["Normalize / prepare"]
    M["Memory bank M"] --> Mem["Normalize memories"]
    Prep --> Base["Base logits"]
    Mem --> Base
    Base --> CS["CSGRAB logit update"]
    Mark["Mark signal g"] --> CS
    CS --> A["Sharpened coefficients alpha"]
    A --> R["Retrieved direction r"]
    Mem --> R
    R --> HS["HSGRAB hidden update"]
    Prep --> HS
    Anchor["Anchor c"] --> HS
    HS --> O["Updated hidden state"]
```

## What Makes HSGRAB Different From HybridGRAB

This is the distinction people usually care about most.

`HSGRAB`:

- retrieves from memory directly
- uses that retrieval to perform Householder-based hidden-state updates
- has no separate coefficient-space amplifier in front of the geometric update

`HybridGRAB`:

- runs a coefficient amplifier first
- turns the sharpened coefficients into a retrieved direction
- then performs the same style of hidden-state update using that sharpened retrieval

The cleanest way to say it is:

- `HSGRAB` is geometric retrieval
- `HybridGRAB` is sharpened geometric retrieval

## What the Retrieval Experiment Wrappers Add

The research wrappers used in real-data retrieval studies are not the same thing as the bare core modules.

The supervised retrieval workflow in [hf_retrieval_training.py](/F:/_codex/AMPAMP/src/grab_torch/hf_retrieval_training.py) adds:

- text encoders
- candidate-pool construction
- query/document projection heads
- qrels-based listwise training
- dense baseline comparison
- report generation

For `HybridGRAB`, it currently also adds a residual score blend over the frozen dense similarity in the supervised retrieval path.

That means the experiment-layer reranker is:

- core `HybridGRAB`
- plus projection heads
- plus training/eval infrastructure
- plus a residual scoring wrapper for stability on strong dense encoders

This distinction matters because someone can be right about the core module while still being wrong about the current experiment wrapper, or vice versa.

## How to Read the Current Retrieval Story

Right now:

- `HybridGRAB` is the main retrieval track
- `HSGRAB` retrieval is a separate stabilization problem

That does not mean `HSGRAB` is mathematically wrong. It means its current retrieval wins depend too much on an unstable auxiliary objective in the supervised retrieval studies.

`HybridGRAB` is mainline because it is the most stable and reproducible retrieval variant in the real-data workflow.

That status is explained in:

- [hf_retrieval_supervised_workflow.md](/F:/_codex/AMPAMP/docs/hf_retrieval_supervised_workflow.md)
- [hf_fiqa_supervised_decision.md](/F:/_codex/AMPAMP/docs/reports/hf_fiqa_supervised_decision.md)

## When to Reach for Each Variant

If you are designing a system from scratch:

- start with `CSGRAB` if your system is already router- or expert-logit-heavy
- start with `HSGRAB` if your system is already prototype- or retrieval-vector-heavy
- move to `HybridGRAB` when you need both routing refinement and hidden-state movement

If you are evaluating real retrieval:

- use `HybridGRAB` as the mainline GRAB candidate
- treat `HSGRAB` as exploratory until its auxiliary objective is aligned better

If you want the short chooser rather than this long guide, use [which_grab_variant.md](/F:/_codex/AMPAMP/docs/which_grab_variant.md).

## Glossary

`memory bank`
: a set of candidate vectors or prototypes to retrieve from

`base logits`
: the initial candidate scores before coefficient sharpening

`mark signal`
: the signal used to bias coefficient updates toward some candidates and away from others

`anchor`
: the reference direction used in the second Householder reflection

`Householder reflection`
: a norm-preserving reflection defined by a unit direction `u`, applied as `x - 2u(u^T x)`

`coefficient entropy`
: how diffuse or sharp the routing distribution is

`router load`
: how evenly routing mass is distributed across candidates or experts

`cosine delta`
: how much the hidden state's cosine alignment changed relative to a target or retrieved direction

`residual score blend`
: a scoring strategy that treats GRAB as a bounded correction to a base dense score instead of a full replacement

## FAQ

### Is GRAB supposed to replace attention?

No. The spec explicitly says universal attention replacement is not the goal.

### Is HSGRAB just CSGRAB with different math?

No. `HSGRAB` changes the hidden state geometrically. `CSGRAB` changes routing coefficients. They operate in different spaces.

### Is HybridGRAB just "HSGRAB plus extras"?

More or less, yes, but the important extra is not superficial. The coefficient-space stage changes the retrieved direction that HS ultimately acts on.

### Why does the repo sometimes talk about GRAB as one thing and sometimes as several things?

Because "GRAB" is the family name, while `HSGRAB`, `CSGRAB`, and `HybridGRAB` are the concrete variants.

### Which doc should I read next?

- For exact calling patterns: [integration_guide.md](/F:/_codex/AMPAMP/docs/integration_guide.md)
- For masks and shapes: [shape_mask_cookbook.md](/F:/_codex/AMPAMP/docs/shape_mask_cookbook.md)
- For metric interpretation: [metrics_guide.md](/F:/_codex/AMPAMP/docs/metrics_guide.md)
- For the short chooser: [which_grab_variant.md](/F:/_codex/AMPAMP/docs/which_grab_variant.md)
