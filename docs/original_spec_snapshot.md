# SPEC.md — Grover-Style Retrieval Amplification Block (GRAB)

## Status
Draft v0.1 for implementation by coding agents.

## Purpose
This specification defines a family of **Grover-inspired retrieval modules** for normalized / retrieval-centric ML systems. The intended use is **selective amplification** of task-relevant memory, expert, or latent directions via repeated **mark → mix → sharpen** updates. The design goal is **not** to reproduce quantum speedups on classical hardware; rather, it is to transplant the **product-of-reflections / iterative amplification** motif from amplitude amplification into practical neural modules for routing, retrieval, and recurrent inference. The mathematical template is Grover-style amplitude amplification, where a product of two reflections acts as a rotation on a 2D invariant subspace, together with the modern Hopfield / attention viewpoint and energy-based recurrent transformer variants. citeturn680755search0turn680755search1turn680755search2turn680755search3

## Scope
This spec covers two primary variants:

1. **HS-GRAB**: a hyperspherical hidden-state update using explicit Householder reflections.
2. **CS-GRAB**: a coefficient-space amplification block for memory routing / MoE / retrieval over candidate banks.

Both variants support optional recurrent inner-loop steps (`num_steps >= 1`), instrumentation, and ablations. Both are designed to integrate into normalized transformer-like architectures, retrieval-augmented systems, and expert routing stacks.

## Non-goals
This spec does **not** claim:

- a generic \(\sqrt{N}\) search speedup on ordinary digital hardware,
- a literal realization of quantum phase kickback in classical neural nets,
- superiority over attention or MoE in all settings,
- universal replacement of attention.

The intended claim is narrower: repeated **mark + global mixing + sharpening** may yield a useful inductive bias for retrieval and routing, especially in normalized or manifold-aware systems. The caution against overclaiming quantum-style asymptotic advantage is consistent with the dequantization literature. citeturn680755search3

---

# 1. Design summary

## 1.1 Core idea
Given a current state \(h_t\) and a memory bank \(M = \{m_i\}_{i=1}^K\), define a **marking operator** that identifies task-relevant directions and a **mixing operator** that globally re-centers / redistributes mass. Compose them repeatedly:

\[
\text{state}_{t+1} = \text{Sharpen}\big(\text{Mix}(\text{Mark}(\text{state}_t))\big).
\]

In HS-GRAB, `Mark` and `Mix` are implemented as reflections; their product is a rotation-like norm-preserving update. In CS-GRAB, the same logic is implemented on coefficient logits over memories / experts rather than directly in hidden-state space.

## 1.2 Intended ML interpretation
The proposed correspondence is:

- **good subspace** \(\leftrightarrow\) task-conditioned signal subspace / relevant memories,
- **oracle reflection** \(\leftrightarrow\) scoring or energy-based marking operator,
- **diffusion reflection** \(\leftrightarrow\) global centering / mixing around a learned or computed anchor,
- **amplitude amplification iterations** \(\leftrightarrow\) recurrent retrieval sharpening steps.

This is motivated by amplitude amplification’s reflection geometry and by the fact that modern Hopfield retrieval and transformer attention already admit an energy / associative-memory interpretation. citeturn680755search0turn680755search1turn680755search2

---

# 2. Mathematical formulation

## 2.1 Common notation
- Batch size: \(B\)
- Sequence length: \(L\)
- Hidden dimension: \(d\)
- Number of memories / experts: \(K\)
- Number of recurrent inner steps: \(T\)
- Token state: \(h_t \in \mathbb{R}^d\) or \(\mathbb{C}^d\) (real-valued implementation is the default)
- Memory bank: \(M \in \mathbb{R}^{K \times d}\), rows \(m_i\)
- Optional context anchor: \(c_t \in \mathbb{R}^d\)

All normalized states and memories satisfy
\[
\|h_t\|_2 = 1, \qquad \|m_i\|_2 = 1.
\]

Normalization is part of the design, not an incidental implementation detail.

## 2.2 Retrieval scoring
The default scorer is cosine / dot-product similarity on normalized representations:
\[
s_i = \beta\, h_t^\top m_i + b_i,
\qquad
p_i = \operatorname{softmax}(s)_i.
\]

Optional scorer variants:
- top-\(k\) masked softmax,
- sparsemax / entmax,
- learned bilinear score \(h_t^\top W m_i\),
- MLP scorer on \([h_t, m_i, h_t \odot m_i]\).

Default retrieved direction:
\[
r_t = \frac{\sum_{i=1}^K p_i m_i}{\left\|\sum_{i=1}^K p_i m_i\right\|_2 + \varepsilon}.
\]

## 2.3 Householder reflection primitive
For a unit vector \(u\in\mathbb{R}^d\), the Householder reflection is
\[
H(u) = I - 2uu^\top.
\]

Properties:
\[
H(u)^\top H(u)=I,
\qquad H(u)^2 = I,
\qquad \|H(u)x\|_2 = \|x\|_2.
\]

A product of two reflections is an orthogonal transformation acting like a rotation on the 2-plane they generate. This is the key geometric motif imported from amplitude amplification. citeturn680755search0

## 2.4 HS-GRAB update
Given token state \(h_t\), retrieved direction \(r_t\), and anchor \(c_t\), define mark and mix directions:
\[
u_t = \frac{h_t - r_t}{\|h_t - r_t\|_2 + \varepsilon},
\qquad
v_t = \frac{h_t - c_t}{\|h_t - c_t\|_2 + \varepsilon}.
\]

Then the core update is
\[
\tilde h_{t+1} = H(v_t) H(u_t) h_t.
\]

Optional gated residual form:
\[
h_{t+1} = \operatorname{Norm}\big((1-\alpha_t) h_t + \alpha_t \tilde h_{t+1}\big),
\qquad \alpha_t \in [0,1].
\]

Recommended default: use a learned scalar or per-head gate \(\alpha_t\) initialized small, e.g. via sigmoid of a zero-initialized parameter.

### 2.4.1 Anchor choices
Possible anchors \(c_t\):
- the current context mean over tokens,
- a learned prior state,
- the previous-layer state,
- a low-rank reconstruction from memory,
- the uniform / isotropic anchor in coefficient space mapped back to hidden state.

Default recommendation: context mean over the local attention window or current sequence block.

### 2.4.2 Multi-step recurrence
Run for \(T\) steps:
\[
h_{t+1} = \mathcal{F}_{\theta}(h_t, M, c_t), \qquad t=0,\dots,T-1.
\]

Typical range: \(T \in \{1,2,4\}\). More than 4 should be treated as research-only until stability data supports it.

## 2.5 CS-GRAB update
Work in coefficient space over memories / experts.

Let logits \(z_t \in \mathbb{R}^K\), coefficients \(\alpha_t = \operatorname{softmax}(z_t)\), base logits \(b\), and mark signal \(g\). Define centered update:
\[
z_{t+1} = z_t + \eta (g - \bar g \mathbf{1}) + \lambda (b - \bar b \mathbf{1}) - \tau \nabla \Omega(z_t),
\]
where
- \(\bar g = \frac{1}{K}\sum_i g_i\),
- \(\bar b = \frac{1}{K}\sum_i b_i\),
- \(\Omega\) is an optional regularizer (e.g. entropy, load-balance, \(\ell_2\) penalty),
- \(\eta, \lambda, \tau\) are scalars or learned gates.

Then
\[
\alpha_{t+1} = \operatorname{softmax}(z_{t+1}).
\]

Optional sharpen step:
\[
\alpha_{t+1}^{\text{sharp}} = \operatorname{softmax}(z_{t+1} / T_{\mathrm{temp}})
\]
with temperature annealing \(T_{\mathrm{temp}}\downarrow 1\) or below.

### 2.5.1 Mark signal choices
Possible \(g\):
- similarity scores to memory entries,
- critic / value signal for experts,
- per-memory surprise or reconstruction error,
- contrastive margin to positive / negative memories,
- learned router score.

### 2.5.2 Interpretation
CS-GRAB is the coefficient-space analogue of amplitude amplification: increase contrast on marked support while maintaining a global centering pressure. The structure is intentionally classical and compatible with sparse routing.

---

# 3. Module variants

## 3.1 HS-GRAB-Single
One inner step, one memory retrieval, one mark reflection, one mix reflection.

Use when:
- low latency matters,
- replacing or augmenting a single attention sublayer,
- initial smoke tests.

## 3.2 HS-GRAB-Recurrent
\(T>1\) inner steps with either shared or unshared parameters across steps.

Use when:
- iterative refinement / “thinking” is desired,
- retrieval under distractors is difficult,
- test-time compute scaling is acceptable.

## 3.3 CS-GRAB-Router
Coefficient-space amplification for MoE expert routing.

Use when:
- expert scores are noisy or diffuse,
- top-\(k\) selection is unstable,
- one wants iterative sharpening before dispatch.

## 3.4 CS-GRAB-Memory
Coefficient-space amplification over retrieval candidates.

Use when:
- memory bank is large,
- approximate nearest-neighbor candidate set is already available,
- one wants a refinement stage after coarse retrieval.

## 3.5 Hybrid GRAB
Run CS-GRAB on candidate coefficients, compute retrieved vector from sharpened coefficients, then apply HS-GRAB on token state.

This is the most expressive variant and the recommended research configuration.

---

# 4. Integration points

## 4.1 Transformer block insertion options
Supported placements:

1. **Pre-attention auxiliary block**
   - `LN -> GRAB -> Attention -> MLP`
2. **Post-attention refinement**
   - `LN -> Attention -> GRAB -> MLP`
3. **Attention replacement research path**
   - `LN -> GRAB -> MLP`
4. **Parallel branch**
   - `LN -> (Attention || GRAB) -> merge -> MLP`

Default recommendation: **post-attention refinement** or **parallel branch**.

## 4.2 Retrieval-augmented generation (RAG)
GRAB can sit between retrieved document chunk embeddings and token hidden states as a recurrent refinement module.

## 4.3 MoE routing
Use CS-GRAB-Router between raw expert scores and top-\(k\) dispatch.

## 4.4 Latent memory / Hopfield-style models
GRAB can replace or augment one-step retrieval with a few structured recurrent updates, informed by the modern Hopfield / energy view of attention. citeturn680755search1turn680755search2

---

# 5. Computational complexity

## 5.1 HS-GRAB
For dense memory retrieval:
- scoring: \(O(BLKd)\),
- retrieval aggregation: \(O(BLKd)\),
- two Householder applications: \(O(BLd)\) each if implemented as rank-1 updates rather than explicit matrices.

**Do not instantiate** \(d\times d\) reflection matrices. Implement
\[
H(u)x = x - 2u(u^\top x)
\]
as a rank-1 update.

For \(T\) steps, total cost is roughly
\[
O\big(T \cdot BLKd\big)
\]
assuming scoring dominates.

## 5.2 CS-GRAB
Per step:
- mark/base update on logits: \(O(BLK)\),
- softmax/top-\(k\): \(O(BLK)\) or \(O(BL K \log k)\) depending on implementation.

This makes CS-GRAB especially appealing when the candidate set has already been pruned.

## 5.3 Memory-efficient modes
Support:
- top-\(k\) candidate pruning,
- ANN preselection,
- chunked bank scoring,
- low-rank memory projections,
- grouped / head-wise memory banks.

The preference for candidate pruning and low-rank sampling is aligned with the broader lesson from quantum-inspired classical algorithms: the useful crossover is often via sampling and numerical linear algebra rather than literal simulation of quantum dynamics. citeturn680755search3

---

# 6. Numerical stability and training constraints

## 6.1 Normalization rules
- Always normalize hidden states before scoring if the variant assumes cosine geometry.
- Normalize memory bank rows at init and after optimizer step if memory is trainable.
- Use `eps >= 1e-6` in all normalization denominators.

## 6.2 Degeneracy handling
When \(h_t \approx r_t\) or \(h_t \approx c_t\), the direction vectors become ill-conditioned. Use:
- fallback to no-op reflection,
- or fallback to previous valid direction,
- or blend with random but fixed orthogonal direction for research experiments only.

Default production behavior: **no-op reflection** when norm below threshold.

## 6.3 Gate initialization
Initialize update gate \(\alpha_t\) small (e.g. effective value 0.05–0.15).

## 6.4 Temperature / sharpening schedule
For CS-GRAB, do not over-sharpen early. Begin with standard softmax temperature 1.0; optionally anneal only after warmup.

## 6.5 Gradient flow
- Backpropagate through all recurrent steps by default.
- Support truncated inner-loop backprop as an ablation.
- Support stop-gradient through retrieval bank as an ablation.

## 6.6 Precision
- FP32 or BF16 with FP32 accumulators for scoring and normalization.
- Avoid BF16-only normalization denominators in early experiments.

---

# 7. Losses and training objectives

The GRAB module itself is task-agnostic; it attaches to a host objective.

## 7.1 Host-task losses
Examples:
- next-token prediction,
- sequence classification,
- retrieval contrastive loss,
- expert-routing auxiliary objective,
- reconstruction or denoising loss.

## 7.2 Optional GRAB-specific auxiliaries
### 7.2.1 Retrieval sharpening loss
Encourage coefficient concentration on known relevant memories:
\[
\mathcal{L}_{\mathrm{sharp}} = -\log \sum_{i \in \mathcal{P}} \alpha_i
\]
for positive set \(\mathcal{P}\).

### 7.2.2 Alignment improvement loss
Encourage increased post-GRAB alignment with target memory / target direction:
\[
\mathcal{L}_{\mathrm{align}} = -\cos(h_{T}, h^*)
\]

### 7.2.3 Load-balance loss for routing
Standard MoE load-balance regularizer on \(\alpha\).

### 7.2.4 Step consistency loss
Encourage monotone improvement across recurrent steps:
\[
\mathcal{L}_{\mathrm{step}} = \sum_{t=0}^{T-1} \max(0, \delta - s(h_{t+1}) + s(h_t))
\]
for score function \(s\).

---

# 8. Instrumentation and diagnostics

These metrics are mandatory for initial experiments.

## 8.1 Routing / retrieval metrics
- top-1 / top-k retrieval accuracy,
- MRR / nDCG,
- coefficient entropy,
- coefficient Gini / concentration,
- number of coefficient support changes across steps,
- expert load balance.

## 8.2 Geometric metrics
- \(\cos(h_t, r_t)\) per step,
- \(\cos(h_t, c_t)\) per step,
- norm drift pre/post module,
- stepwise geodesic distance on sphere,
- principal-angle statistics between pre/post representation subspaces,
- layerwise post-MLP cosine similarity and collapse/recovery curves.

## 8.3 Optimization metrics
- gradient norms by module,
- gate values \(\alpha_t\),
- recurrence-step Jacobian spectral norm estimate,
- training loss vs steps,
- activation saturation and NaN incidence.

## 8.4 Runtime metrics
- tokens/s,
- wall-clock per step,
- memory usage,
- bank scoring time,
- recurrence overhead relative to baseline attention block.

## 8.5 Visualization requirements
- heatmaps of coefficients across recurrent steps,
- alignment curves across steps,
- routing entropy histograms,
- per-layer cosine-collapse trajectories,
- ablation summary tables.

---

# 9. Required ablations

## 9.1 Structural ablations
1. baseline host model without GRAB,
2. HS-GRAB only,
3. CS-GRAB only,
4. Hybrid GRAB,
5. recurrent steps \(T \in \{1,2,4\}\),
6. shared vs unshared recurrent parameters,
7. post-attention vs parallel-branch placement.

## 9.2 Geometric ablations
1. normalized vs unnormalized hidden states,
2. Householder reflections vs learned orthogonal linear layer,
3. one reflection only vs two reflections,
4. no anchor / fixed anchor / learned anchor / context-mean anchor,
5. no-op fallback vs previous-direction fallback.

## 9.3 Routing ablations
1. softmax vs sparsemax / entmax,
2. dense vs top-\(k\) candidate sets,
3. raw router scores vs amplified router scores,
4. no load-balance loss vs with load-balance loss.

## 9.4 Gradient and recurrence ablations
1. full BPTT vs truncated BPTT,
2. stop-gradient through memory bank vs full gradient,
3. gate fixed vs learned,
4. recurrence at train time only vs train+test time scaling.

## 9.5 System ablations
1. exact bank scan vs ANN candidate preselection,
2. full precision vs BF16 mixed precision,
3. single-head vs multi-head GRAB,
4. bank frozen vs trainable.

---

# 10. Benchmarks and evaluation plan

## 10.1 Near-term benchmark families
### A. Synthetic retrieval under distractors
- One relevant memory among many near-duplicates and distractors.
- Measure iterative sharpening benefits.

### B. Associative recall tasks
- Key-value memory recall with controlled ambiguity.
- Vary number of spurious neighbors.

### C. MoE routing stability tasks
- Compare expert selection entropy, load balance, and downstream loss.

### D. Long-context token retrieval
- Needle-in-a-haystack style retrieval or memory-focused language tasks.

### E. Standard language-model add-on experiments
- Insert GRAB into a small normalized transformer and measure perplexity, stability, and representation geometry.

## 10.2 Success criteria
A GRAB variant is promising if it achieves at least one of the following at acceptable compute overhead:
- better retrieval accuracy under distractors,
- lower routing entropy with preserved or improved task performance,
- measurable improvement from extra recurrent steps at inference,
- improved representation geometry (less harmful collapse, better alignment recovery),
- better robustness to ambiguous candidate sets.

---

# 11. API specification

## 11.1 PyTorch interface
```python
import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple

class GRABConfig:
    variant: str               # "hs", "cs", "hybrid"
    dim: int
    memory_dim: int
    num_memories: int
    num_steps: int = 1
    topk: Optional[int] = None
    use_shared_steps: bool = True
    use_trainable_memory: bool = True
    anchor_mode: str = "context_mean"   # "context_mean", "learned", "prev_state", "none"
    scorer: str = "cosine"              # "cosine", "bilinear", "mlp"
    sharpen: str = "softmax"            # "softmax", "sparsemax", "entmax"
    gate_mode: str = "learned_scalar"   # "fixed", "learned_scalar", "learned_headwise"
    eps: float = 1e-6

class GRABOutput(dict):
    hidden: torch.Tensor
    coeffs: Optional[torch.Tensor]
    metrics: Dict[str, torch.Tensor]

class GRABBlock(nn.Module):
    def __init__(self, config: GRABConfig):
        super().__init__()

    def forward(
        self,
        hidden: torch.Tensor,              # [B, L, d]
        memory: Optional[torch.Tensor] = None,   # [K, d] or [B, K, d]
        mask: Optional[torch.Tensor] = None,     # [B, L, K] or broadcastable
        anchor: Optional[torch.Tensor] = None,   # [B, L, d]
        return_metrics: bool = False,
    ) -> GRABOutput:
        ...
```

### 11.1.1 PyTorch implementation requirements
- Implement Householder as rank-1 updates, never as explicit dense reflection matrices.
- Support `memory` as shared bank `[K, d]` and per-batch bank `[B, K, d]`.
- Support autograd through recurrence.
- Return instrumentation when `return_metrics=True`.
- Provide deterministic fallback behavior for degenerate directions.

## 11.2 JAX interface
```python
from typing import Optional, Any
import jax
import jax.numpy as jnp
from flax import linen as nn

class GRABConfig:
    variant: str
    dim: int
    memory_dim: int
    num_memories: int
    num_steps: int = 1
    topk: Optional[int] = None
    use_shared_steps: bool = True
    use_trainable_memory: bool = True
    anchor_mode: str = "context_mean"
    scorer: str = "cosine"
    sharpen: str = "softmax"
    gate_mode: str = "learned_scalar"
    eps: float = 1e-6

class GRABBlock(nn.Module):
    config: GRABConfig

    @nn.compact
    def __call__(
        self,
        hidden: jnp.ndarray,           # [B, L, d]
        memory: Optional[jnp.ndarray] = None,   # [K, d] or [B, K, d]
        mask: Optional[jnp.ndarray] = None,
        anchor: Optional[jnp.ndarray] = None,
        return_metrics: bool = False,
    ):
        ...
```

### 11.2.1 JAX implementation requirements
- Use `lax.scan` for recurrent inner steps.
- Ensure shapes are static where possible for compilation friendliness.
- Provide pjit/sharding-friendly bank access paths.
- Avoid host callbacks in the main forward pass.

---

# 12. Reference pseudocode

## 12.1 Householder primitive
```python
def householder_apply(x, u, eps=1e-6):
    # x: [..., d], u: [..., d]
    u_norm = (u**2).sum(axis=-1, keepdims=True)**0.5
    valid = (u_norm > eps)
    u_hat = u / (u_norm + eps)
    y = x - 2.0 * (x * u_hat).sum(axis=-1, keepdims=True) * u_hat
    return where(valid, y, x)
```

## 12.2 HS-GRAB step
```python
def hs_grab_step(h, memory, anchor, scorer, gate, eps=1e-6):
    scores = scorer(h, memory)                      # [..., K]
    probs = softmax(scores, axis=-1)
    r = normalize(probs @ memory, eps=eps)         # [..., d]
    u = h - r
    v = h - anchor
    h_tilde = householder_apply(h, u, eps=eps)
    h_tilde = householder_apply(h_tilde, v, eps=eps)
    a = gate(h, r, anchor)                         # scalar or [..., 1]
    return normalize((1.0 - a) * h + a * h_tilde, eps=eps), probs
```

## 12.3 CS-GRAB step
```python
def cs_grab_step(z, g, b, eta, lam, tau=0.0, reg_grad=None, temp=1.0):
    g_centered = g - g.mean(axis=-1, keepdims=True)
    b_centered = b - b.mean(axis=-1, keepdims=True)
    z_new = z + eta * g_centered + lam * b_centered
    if reg_grad is not None:
        z_new = z_new - tau * reg_grad(z)
    alpha = softmax(z_new / temp, axis=-1)
    return z_new, alpha
```

---

# 13. Testing requirements

## 13.1 Unit tests
- normalization correctness,
- Householder involution property: applying twice returns original input,
- norm preservation in ungated HS-GRAB,
- degeneracy fallback correctness,
- shape and dtype coverage,
- deterministic outputs with fixed seed.

## 13.2 Property tests
- reflection preserves norm up to tolerance,
- repeated HS-GRAB with zero gate equals identity,
- CS-GRAB centered update preserves additive-logit gauge invariance up to softmax equivalence,
- masked candidate scores never affect outputs.

## 13.3 Integration tests
- model forward/backward on a toy transformer,
- train for a few hundred steps without NaNs,
- instrumentation values finite and logged correctly,
- JAX and PyTorch parity on a fixed test case within tolerance.

---

# 14. Default configurations

## 14.1 Smoke-test config
```yaml
variant: hybrid
dim: 256
memory_dim: 256
num_memories: 128
num_steps: 2
topk: 16
use_shared_steps: true
use_trainable_memory: true
anchor_mode: context_mean
scorer: cosine
sharpen: softmax
gate_mode: learned_scalar
eps: 1.0e-6
```

## 14.2 MoE routing config
```yaml
variant: cs
dim: 512
memory_dim: 512
num_memories: 64
num_steps: 2
topk: 8
use_shared_steps: true
use_trainable_memory: false
anchor_mode: none
scorer: cosine
sharpen: softmax
gate_mode: fixed
```

## 14.3 Long-context retrieval config
```yaml
variant: hybrid
dim: 1024
memory_dim: 1024
num_memories: 512
num_steps: 4
topk: 32
use_shared_steps: true
use_trainable_memory: true
anchor_mode: prev_state
scorer: bilinear
sharpen: entmax
gate_mode: learned_headwise
```

---

# 15. Risks and open questions

1. **Over-sharpening / brittle routing**: iterative amplification may become too peaky and hurt generalization.
2. **Anchor mis-specification**: poor anchors can create unhelpful rotations.
3. **Recurrence overhead**: multiple inner steps may cost too much relative to gains.
4. **Representation drift across layers**: even with normalization, repeated retrieval may collapse diversity.
5. **Bank quality bottleneck**: no amplification block can rescue a poor memory bank.
6. **Gradient pathologies**: recurrent inner loops can destabilize optimization if gates are too large.

These risks are exactly why the ablations and instrumentation above are mandatory.

---

# 16. Recommended implementation order

## Phase 1 — Minimal viable research block
- Implement HS-GRAB-Single in PyTorch.
- Add synthetic retrieval benchmark.
- Validate norm preservation and stability.

## Phase 2 — Coefficient routing
- Implement CS-GRAB-Router.
- Test on toy MoE routing and retrieval-candidate refinement.

## Phase 3 — Hybrid recurrent version
- Compose CS and HS variants.
- Add 2-step and 4-step recurrence.
- Instrument geometry metrics.

## Phase 4 — JAX/Flax port
- Add `lax.scan` recurrence.
- Integrate into normalized transformer block.
- Add sharded memory-bank path if needed.

## Phase 5 — Serious evaluation
- Long-context retrieval,
- routing stability,
- representation geometry diagnostics,
- inference-time compute scaling.

---

# 17. Decision criteria

Proceed to larger-scale investment if at least one configuration demonstrates:
- statistically meaningful retrieval/routing gains at modest compute overhead,
- stable recurrent inference with \(T>1\),
- improved geometric diagnostics in a way that tracks downstream performance,
- evidence that the gain is not reducible to “just add another MLP” or trivial temperature tuning.

Terminate or redesign if results show:
- no gains over simpler retrieval sharpening baselines,
- unstable training requiring extreme hand-holding,
- benefits only in synthetic setups with no transfer.

---

# 18. References

1. Gilles Brassard, Peter Høyer, Michele Mosca, Alain Tapp. **Quantum Amplitude Amplification and Estimation**. 2000. The source for the reflection-product / invariant-subspace viewpoint used here. citeturn680755search0
2. Hubert Ramsauer et al. **Hopfield Networks is All You Need**. 2020. Supports the attention-as-modern-Hopfield-update connection used to motivate retrieval-style amplification. citeturn680755search1
3. Benjamin Hoover et al. **Energy Transformer**. 2023. Supports the use of recurrent energy-descent-style attention updates as a design frame for iterative refinement. citeturn680755search2
4. Nadiia Chepurko et al. **Quantum-Inspired Algorithms from Randomized Numerical Linear Algebra**. 2022. Grounds the caution that useful classical crossover often appears through sampling and numerical linear algebra, not direct reproduction of quantum speedups. citeturn680755search3

