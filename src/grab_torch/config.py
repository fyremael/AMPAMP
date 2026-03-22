from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass
class GRABConfig:
    """Configuration for torch GRAB modules."""

    hidden_dim: int
    num_memories: int
    num_steps: int = 1
    beta: float = 8.0
    eta: float = 1.0
    lambda_base: float = 1.0
    tau: float = 1.0
    eps: float = 1e-8
    eps_dir: float = 1e-6
    gate_init: float = 0.0
    use_gated_residual: bool = True
    learnable_gate: bool = False
    temperature: float = 1.0
    top_k: int | None = None
    metrics_top_k: int = 1
    use_entropy_reg: bool = False
    entropy_reg_weight: float = 0.0
    use_load_balance_reg: bool = False
    load_balance_reg_weight: float = 0.0
    l2_reg_weight: float = 0.0
    anchor_mode: str = "sequence_mean"
    scorer: str = "dot"
    scorer_hidden_dim: int | None = None

    def __post_init__(self) -> None:
        """Validate and canonicalize configuration values."""

        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.num_memories <= 0:
            raise ValueError("num_memories must be positive.")
        if self.num_steps < 1:
            raise ValueError("num_steps must be at least 1.")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")
        if self.eps_dir <= 0.0:
            raise ValueError("eps_dir must be positive.")
        if self.eta < 0.0:
            raise ValueError("eta must be non-negative.")
        if self.lambda_base < 0.0:
            raise ValueError("lambda_base must be non-negative.")
        if self.tau < 0.0:
            raise ValueError("tau must be non-negative.")
        if not 0.0 <= self.gate_init <= 1.0:
            raise ValueError("gate_init must lie in [0, 1].")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if self.top_k is not None and (self.top_k <= 0 or self.top_k > self.num_memories):
            raise ValueError("top_k must be between 1 and num_memories when provided.")
        if self.metrics_top_k <= 0:
            raise ValueError("metrics_top_k must be positive.")

        anchor_aliases = {"prev_state": "previous_layer"}
        scorer_choices = {"dot", "bilinear", "mlp"}
        anchor_choices = {"sequence_mean", "learned", "previous_layer", "external"}
        canonical_anchor = anchor_aliases.get(self.anchor_mode, self.anchor_mode)
        if canonical_anchor not in anchor_choices:
            raise ValueError(
                "anchor_mode must be one of sequence_mean, learned, previous_layer, or external."
            )
        if self.scorer not in scorer_choices:
            raise ValueError("scorer must be one of dot, bilinear, or mlp.")
        if self.scorer_hidden_dim is not None and self.scorer_hidden_dim <= 0:
            raise ValueError("scorer_hidden_dim must be positive when provided.")
        if self.entropy_reg_weight < 0.0:
            raise ValueError("entropy_reg_weight must be non-negative.")
        if self.load_balance_reg_weight < 0.0:
            raise ValueError("load_balance_reg_weight must be non-negative.")
        if self.l2_reg_weight < 0.0:
            raise ValueError("l2_reg_weight must be non-negative.")

        self.anchor_mode = canonical_anchor

    def to_dict(self) -> dict[str, Any]:
        """Serialize the config to a plain Python dictionary."""

        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GRABConfig":
        """Construct a config from a plain Python dictionary."""

        return cls(**dict(data))

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the config to a JSON string."""

        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "GRABConfig":
        """Construct a config from a JSON string."""

        return cls.from_dict(json.loads(payload))

    def save_json(self, path: str | Path) -> None:
        """Write the config to a JSON file."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "GRABConfig":
        """Load a config from a JSON file."""

        return cls.from_json(Path(path).read_text(encoding="utf-8"))
