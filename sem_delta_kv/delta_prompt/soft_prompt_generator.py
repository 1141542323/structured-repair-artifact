from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .delta_encoder import DeltaEncoding


@dataclass
class SoftPromptGeneratorConfig:
    hidden_dim: int
    num_virtual_tokens: int = 8
    generator_dim: Optional[int] = None
    dropout: float = 0.10
    use_layer_norm: bool = True
    use_gating: bool = True
    gate_bias: float = 0.0
    use_residual_base_prompt: bool = True
    delta_scale_init: float = 0.10
    output_scale: float = 1.0
    insertion_strategy: str = "before_first_edit"
    query_prefix_len: int = 0


@dataclass
class SoftPromptOutput:
    prompt_embeddings: torch.Tensor
    insertion_index: int
    gate_values: Optional[torch.Tensor]
    delta_shift: torch.Tensor
    metadata: Dict[str, Any] = field(default_factory=dict)


class SoftPromptGenerator(nn.Module):
    def __init__(self, config: SoftPromptGeneratorConfig):
        super().__init__()
        self.config = config
        gen_dim = config.generator_dim or config.hidden_dim
        if config.use_residual_base_prompt:
            self.base_prompt = nn.Parameter(torch.randn(config.num_virtual_tokens, config.hidden_dim) * 0.02)
        else:
            self.register_parameter("base_prompt", None)
        self.delta_mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, gen_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(gen_dim, config.num_virtual_tokens * config.hidden_dim),
        )
        self.delta_scale = nn.Parameter(torch.tensor(float(config.delta_scale_init)))
        if config.use_gating:
            self.gate_mlp = nn.Sequential(
                nn.Linear(config.hidden_dim, gen_dim),
                nn.GELU(),
                nn.Linear(gen_dim, config.num_virtual_tokens),
            )
        else:
            self.gate_mlp = None
        self.out_norm = nn.LayerNorm(config.hidden_dim) if config.use_layer_norm else nn.Identity()

    def forward(self, encoding: DeltaEncoding) -> SoftPromptOutput:
        delta_state = encoding.delta_state
        if delta_state.ndim != 1:
            raise ValueError("delta_state must be 1D")
        delta_shift = self.delta_mlp(delta_state).view(self.config.num_virtual_tokens, self.config.hidden_dim)
        delta_shift = self.delta_scale * delta_shift
        gate_values = None
        if self.gate_mlp is not None:
            gate_values = torch.sigmoid(self.gate_mlp(delta_state) + self.config.gate_bias)
            delta_shift = delta_shift * gate_values.unsqueeze(-1)
        prompt = delta_shift if self.base_prompt is None else self.base_prompt + delta_shift
        prompt = self.out_norm(prompt) * self.config.output_scale
        insertion_index = self._resolve_insertion_index(encoding)
        metadata = {
            "num_virtual_tokens": self.config.num_virtual_tokens,
            "delta_scale": float(self.delta_scale.detach().item()),
            "prompt_l2": float(prompt.norm(dim=-1).mean().detach().item()),
        }
        return SoftPromptOutput(prompt_embeddings=prompt, insertion_index=insertion_index, gate_values=gate_values, delta_shift=delta_shift, metadata=metadata)

    def _resolve_insertion_index(self, encoding: DeltaEncoding) -> int:
        if self.config.insertion_strategy == "prepend":
            return 0
        if self.config.insertion_strategy == "after_query_prefix":
            return min(self.config.query_prefix_len, encoding.target_embeddings.size(0))
        if self.config.insertion_strategy == "before_first_edit":
            return int(encoding.insertion_index)
        raise ValueError(f"Unsupported insertion_strategy: {self.config.insertion_strategy}")

    @staticmethod
    def compose_with_target(target_embeddings: torch.Tensor, soft_prompt: SoftPromptOutput) -> torch.Tensor:
        idx = max(0, min(soft_prompt.insertion_index, target_embeddings.size(0)))
        return torch.cat([target_embeddings[:idx], soft_prompt.prompt_embeddings, target_embeddings[idx:]], dim=0)
