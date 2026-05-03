from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .delta_encoder import DeltaEncoding
from .soft_prompt_generator import SoftPromptOutput


@dataclass
class DeltaPromptLossConfig:
    recon_weight: float = 1.0
    norm_weight: float = 0.10
    smoothness_weight: float = 0.05
    separation_weight: float = 0.10
    gate_entropy_weight: float = 0.01
    separation_margin: float = 0.20


class DeltaPromptLoss(nn.Module):
    def __init__(self, config: DeltaPromptLossConfig | None = None):
        super().__init__()
        self.config = config or DeltaPromptLossConfig()

    def forward(self, soft_prompt: SoftPromptOutput, encoding: DeltaEncoding) -> Dict[str, torch.Tensor]:
        prompt = soft_prompt.prompt_embeddings
        pooled_prompt = prompt.mean(dim=0)
        delta_target = self._match_dim(encoding.delta_target, pooled_prompt.size(0))
        reuse_target = self._match_dim(encoding.reuse_summary, pooled_prompt.size(0))
        recon = 1.0 - F.cosine_similarity(pooled_prompt.unsqueeze(0), delta_target.unsqueeze(0), dim=-1).mean()
        norm = prompt.pow(2).mean()
        smoothness = prompt.new_zeros(()) if prompt.size(0) <= 1 else (prompt[1:] - prompt[:-1]).pow(2).mean()
        sim_to_delta = F.cosine_similarity(pooled_prompt.unsqueeze(0), delta_target.unsqueeze(0), dim=-1).mean()
        sim_to_reuse = F.cosine_similarity(pooled_prompt.unsqueeze(0), reuse_target.unsqueeze(0), dim=-1).mean()
        separation = F.relu(sim_to_reuse - sim_to_delta + self.config.separation_margin)
        if soft_prompt.gate_values is None:
            gate_entropy = prompt.new_zeros(())
        else:
            g = soft_prompt.gate_values.clamp(1e-6, 1 - 1e-6)
            gate_entropy = -(g * torch.log(g) + (1 - g) * torch.log(1 - g)).mean()
        total = (self.config.recon_weight * recon + self.config.norm_weight * norm + self.config.smoothness_weight * smoothness + self.config.separation_weight * separation - self.config.gate_entropy_weight * gate_entropy)
        return {"total": total, "recon": recon, "norm": norm, "smoothness": smoothness, "separation": separation, "gate_entropy": gate_entropy}

    @staticmethod
    def _match_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
        if x.numel() == dim:
            return x
        if x.numel() > dim:
            return x[:dim]
        return torch.cat([x, x.new_zeros((dim - x.numel(),))], dim=0)
