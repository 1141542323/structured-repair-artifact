from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn


@dataclass
class DeltaEncoderConfig:
    hidden_dim: int
    encoder_dim: Optional[int] = None
    token_feature_dim: Optional[int] = None
    dropout: float = 0.10
    pooling: str = "mean"
    include_abs_diff: bool = True
    include_prod: bool = True
    include_scalar_features: bool = True
    use_layer_norm: bool = True
    low_confidence_threshold: float = 0.70
    use_low_confidence_as_edit: bool = True
    min_edit_tokens: int = 1


@dataclass
class DeltaEncoding:
    delta_state: torch.Tensor
    token_features: torch.Tensor
    edit_mask: torch.Tensor
    reuse_mask: torch.Tensor
    aligned_ref_embeddings: torch.Tensor
    target_embeddings: torch.Tensor
    edit_summary: torch.Tensor
    reuse_summary: torch.Tensor
    delta_target: torch.Tensor
    insertion_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class DeltaEncoder(nn.Module):
    def __init__(self, config: DeltaEncoderConfig):
        super().__init__()
        self.config = config
        base_feature_dim = config.hidden_dim * 2
        if config.include_abs_diff:
            base_feature_dim += config.hidden_dim
        if config.include_prod:
            base_feature_dim += config.hidden_dim
        scalar_dim = 4 if config.include_scalar_features else 0
        token_feature_dim = config.token_feature_dim or (base_feature_dim + scalar_dim)
        encoder_dim = config.encoder_dim or config.hidden_dim
        self.token_feature_dim = token_feature_dim

        layers = [nn.Linear(base_feature_dim + scalar_dim, token_feature_dim)]
        if config.use_layer_norm:
            layers.append(nn.LayerNorm(token_feature_dim))
        layers += [nn.GELU(), nn.Dropout(config.dropout)]
        self.token_projector = nn.Sequential(*layers)

        self.state_encoder = nn.Sequential(
            nn.Linear(token_feature_dim * 2 + config.hidden_dim, encoder_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(encoder_dim, config.hidden_dim),
        )
        self.state_norm = nn.LayerNorm(config.hidden_dim) if config.use_layer_norm else nn.Identity()

    def forward(self, ref_embeddings: torch.Tensor, target_embeddings: torch.Tensor, alignment_result: Any) -> DeltaEncoding:
        ref_embeddings = self._ensure_2d(ref_embeddings, "ref_embeddings")
        target_embeddings = self._ensure_2d(target_embeddings, "target_embeddings")
        if ref_embeddings.size(-1) != self.config.hidden_dim or target_embeddings.size(-1) != self.config.hidden_dim:
            raise ValueError("embedding dim must equal config.hidden_dim")

        match_map = self._get_attr(alignment_result, "match_map")
        match_scores = self._get_attr(alignment_result, "match_scores")
        mismatch_mask = self._get_attr(alignment_result, "mismatch_mask")
        match_types = self._get_attr(alignment_result, "match_types", default=None)

        aligned_ref = self._gather_aligned_ref(ref_embeddings, match_map, target_embeddings.device)
        scores = torch.as_tensor(match_scores, dtype=target_embeddings.dtype, device=target_embeddings.device)
        mismatch = torch.as_tensor(mismatch_mask, dtype=torch.bool, device=target_embeddings.device)
        low_confidence = scores < self.config.low_confidence_threshold

        edit_mask = mismatch.clone()
        if self.config.use_low_confidence_as_edit:
            edit_mask |= low_confidence
        edit_mask = self._guarantee_min_edit_tokens(edit_mask, scores)
        reuse_mask = ~edit_mask

        token_features = self._build_token_features(target_embeddings, aligned_ref, scores, mismatch, edit_mask)
        edit_summary = self._pool(token_features, edit_mask, mode=self.config.pooling)
        reuse_summary = self._pool(token_features, reuse_mask, mode=self.config.pooling)
        delta_target = self._pool(target_embeddings - aligned_ref, edit_mask, mode="mean")

        state_input = torch.cat([edit_summary, reuse_summary, delta_target], dim=-1)
        delta_state = self.state_norm(self.state_encoder(state_input))

        insertion_index = self._recommend_insertion_index(edit_mask, match_types)
        metadata = {
            "num_edit_tokens": int(edit_mask.sum().item()),
            "num_reuse_tokens": int(reuse_mask.sum().item()),
            "avg_match_score": float(scores[scores >= 0].mean().item()) if (scores >= 0).any() else 0.0,
            "low_confidence_tokens": int(low_confidence.sum().item()),
        }
        return DeltaEncoding(
            delta_state=delta_state,
            token_features=token_features,
            edit_mask=edit_mask,
            reuse_mask=reuse_mask,
            aligned_ref_embeddings=aligned_ref,
            target_embeddings=target_embeddings,
            edit_summary=edit_summary,
            reuse_summary=reuse_summary,
            delta_target=delta_target,
            insertion_index=insertion_index,
            metadata=metadata,
        )

    @staticmethod
    def _ensure_2d(x: torch.Tensor, name: str) -> torch.Tensor:
        if not torch.is_tensor(x):
            x = torch.as_tensor(x, dtype=torch.float32)
        if x.ndim != 2:
            raise ValueError(f"{name} must be 2D, got {tuple(x.shape)}")
        return x.float()

    @staticmethod
    def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
        if hasattr(obj, name):
            return getattr(obj, name)
        if isinstance(obj, dict):
            return obj.get(name, default)
        if default is not None:
            return default
        raise AttributeError(name)

    @staticmethod
    def _gather_aligned_ref(ref_embeddings: torch.Tensor, match_map: Sequence[int], device: torch.device) -> torch.Tensor:
        dim = ref_embeddings.size(-1)
        aligned = torch.zeros((len(match_map), dim), dtype=ref_embeddings.dtype, device=device)
        for t_idx, r_idx in enumerate(match_map):
            if 0 <= int(r_idx) < ref_embeddings.size(0):
                aligned[t_idx] = ref_embeddings[int(r_idx)].to(device)
        return aligned

    def _build_token_features(self, target_embeddings: torch.Tensor, aligned_ref_embeddings: torch.Tensor, scores: torch.Tensor, mismatch_mask: torch.Tensor, edit_mask: torch.Tensor) -> torch.Tensor:
        pieces = [target_embeddings, aligned_ref_embeddings]
        if self.config.include_abs_diff:
            pieces.append(torch.abs(target_embeddings - aligned_ref_embeddings))
        if self.config.include_prod:
            pieces.append(target_embeddings * aligned_ref_embeddings)
        if self.config.include_scalar_features:
            pieces.append(torch.stack([scores, mismatch_mask.float(), edit_mask.float(), torch.norm(target_embeddings - aligned_ref_embeddings, dim=-1)], dim=-1))
        return self.token_projector(torch.cat(pieces, dim=-1))

    @staticmethod
    def _pool(x: torch.Tensor, mask: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        if mask.sum() <= 0:
            return x.new_zeros((x.size(-1),))
        selected = x[mask]
        if mode == "max":
            return selected.max(dim=0).values
        return selected.mean(dim=0)

    def _guarantee_min_edit_tokens(self, edit_mask: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if edit_mask.sum().item() >= self.config.min_edit_tokens:
            return edit_mask
        k = min(self.config.min_edit_tokens, edit_mask.numel())
        worst = torch.argsort(scores)[:k]
        out = edit_mask.clone()
        out[worst] = True
        return out

    @staticmethod
    def _recommend_insertion_index(edit_mask: torch.Tensor, match_types: Optional[Sequence[Any]]) -> int:
        edit_positions = torch.nonzero(edit_mask, as_tuple=False).view(-1)
        if edit_positions.numel() == 0:
            return 0
        return int(edit_positions[0].item())
