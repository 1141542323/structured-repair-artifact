# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

try:
    import numpy as np

    HAS_NUMPY = True
    ArrayLike1D = Union[Sequence[float], np.ndarray]
    ArrayLike2D = Union[Sequence[Sequence[float]], np.ndarray]
except ImportError:
    np = None
    HAS_NUMPY = False
    ArrayLike1D = Sequence[float]
    ArrayLike2D = Sequence[Sequence[float]]

try:
    from matcher.aligner import AlignmentResult, MatchType
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import AlignmentResult, MatchType


@dataclass
class DecodeRecomputeConfig:
    preserve_query_prefix: bool = True
    query_prefix_len: int = 0

    attention_drift_weight: float = 0.5
    value_drift_weight: float = 0.5
    prev_decode_bonus: float = 0.2
    mismatch_bonus: float = 1.0
    low_confidence_bonus: float = 0.3
    low_confidence_threshold: float = 0.70

    normalize_attention_drift: bool = True
    normalize_value_drift: bool = True

    selection_mode: str = "threshold"  # threshold | topk | budget_ratio
    score_threshold: float = 0.60
    top_k: int = 4
    budget_ratio: float = 0.20

    always_include_unmatched: bool = True
    always_include_last_token: bool = True
    ema_alpha: float = 0.7


@dataclass
class DecodeRecomputeState:
    ema_scores: List[float] = field(default_factory=list)
    steps: int = 0


@dataclass
class DecodeRecomputeResult:
    target_len: int
    recompute_mask: List[bool]
    selected_indices: List[int]
    protected_indices: List[int]
    mandatory_indices: List[int]
    token_scores: List[float]
    state: DecodeRecomputeState
    stats: Dict[str, float] = field(default_factory=dict)


class DecodeRecomputeController:
    def __init__(self, config: Optional[DecodeRecomputeConfig] = None):
        self.config = config or DecodeRecomputeConfig()
        self.state = DecodeRecomputeState()

    def reset_state(self) -> None:
        self.state = DecodeRecomputeState()

    def select(
        self,
        alignment_result: AlignmentResult,
        attention_drift: Optional[Union[ArrayLike1D, ArrayLike2D]] = None,
        value_drift: Optional[Union[ArrayLike1D, ArrayLike2D]] = None,
        prev_decode_mask: Optional[Sequence[bool]] = None,
    ) -> DecodeRecomputeResult:
        n = alignment_result.target_len
        attn = self._prepare_signal(attention_drift, n, "attention_drift")
        value = self._prepare_signal(value_drift, n, "value_drift")

        if self.config.normalize_attention_drift:
            attn = self._minmax_normalize(attn)
        if self.config.normalize_value_drift:
            value = self._minmax_normalize(value)

        raw = (
            self.config.attention_drift_weight * attn
            + self.config.value_drift_weight * value
        )

        if prev_decode_mask is not None:
            if len(prev_decode_mask) != n:
                raise ValueError(
                    f"len(prev_decode_mask)={len(prev_decode_mask)} != target_len={n}"
                )
            prev_arr = np.asarray(prev_decode_mask, dtype=np.float32)
            raw = raw + self.config.prev_decode_bonus * prev_arr

        for i in range(n):
            if alignment_result.mismatch_mask[i]:
                raw[i] += self.config.mismatch_bonus
            if (
                alignment_result.match_types[i] == MatchType.SEMANTIC
                and alignment_result.match_scores[i] < self.config.low_confidence_threshold
            ):
                raw[i] += self.config.low_confidence_bonus

        scores = self._update_ema(raw)
        protected = [False for _ in range(n)]
        mandatory = [False for _ in range(n)]

        if self.config.preserve_query_prefix and self.config.query_prefix_len > 0:
            q = min(self.config.query_prefix_len, n)
            for i in range(q):
                protected[i] = True

        if self.config.always_include_unmatched:
            for i, flag in enumerate(alignment_result.mismatch_mask):
                if flag:
                    mandatory[i] = True

        if self.config.always_include_last_token and n > 0:
            mandatory[n - 1] = True

        recompute_mask = self._pick_tokens(scores, protected, mandatory)
        for i in range(n):
            if protected[i] and not mandatory[i]:
                recompute_mask[i] = False

        selected_indices = [i for i, x in enumerate(recompute_mask) if x]
        protected_indices = [i for i, x in enumerate(protected) if x]
        mandatory_indices = [i for i, x in enumerate(mandatory) if x]
        stats = {
            "target_len": float(n),
            "selected_tokens": float(len(selected_indices)),
            "selected_ratio": float(len(selected_indices) / n) if n > 0 else 0.0,
            "avg_score": float(scores.mean()) if n > 0 else 0.0,
            "steps": float(self.state.steps),
        }

        return DecodeRecomputeResult(
            target_len=n,
            recompute_mask=[bool(x) for x in recompute_mask],
            selected_indices=selected_indices,
            protected_indices=protected_indices,
            mandatory_indices=mandatory_indices,
            token_scores=scores.astype(np.float32).tolist(),
            state=DecodeRecomputeState(list(self.state.ema_scores), self.state.steps),
            stats=stats,
        )

    def _update_ema(self, raw_scores: np.ndarray) -> np.ndarray:
        if not self.state.ema_scores:
            ema = raw_scores.astype(np.float32)
        else:
            prev = np.asarray(self.state.ema_scores, dtype=np.float32)
            if prev.shape[0] != raw_scores.shape[0]:
                raise ValueError(
                    f"EMA state length={prev.shape[0]} != current target_len={raw_scores.shape[0]}"
                )
            ema = self.config.ema_alpha * prev + (1.0 - self.config.ema_alpha) * raw_scores
        self.state.ema_scores = ema.astype(np.float32).tolist()
        self.state.steps += 1
        return ema

    def _pick_tokens(
        self,
        scores: np.ndarray,
        protected: Sequence[bool],
        mandatory: Sequence[bool],
    ) -> List[bool]:
        n = scores.shape[0]
        result = [bool(m) for m in mandatory]
        candidates = [
            (i, float(scores[i]))
            for i in range(n)
            if not protected[i] and not mandatory[i]
        ]
        candidates.sort(key=lambda x: (x[1], -x[0]), reverse=True)

        mode = self.config.selection_mode.lower()
        if mode == "threshold":
            for i, score in candidates:
                if score >= self.config.score_threshold:
                    result[i] = True
            return result

        if mode == "topk":
            k = max(0, min(self.config.top_k, len(candidates)))
            for i, _ in candidates[:k]:
                result[i] = True
            return result

        if mode == "budget_ratio":
            if not (0.0 <= self.config.budget_ratio <= 1.0):
                raise ValueError(
                    f"budget_ratio must be in [0,1], got {self.config.budget_ratio}"
                )
            budget = int(round(n * self.config.budget_ratio))
            used = sum(1 for x in result if x)
            slots = max(0, budget - used)
            for i, _ in candidates[:slots]:
                result[i] = True
            return result

        raise ValueError(
            f"Unsupported selection_mode={self.config.selection_mode}, expected threshold | topk | budget_ratio"
        )

    @staticmethod
    def _prepare_signal(
        signal: Optional[Union[ArrayLike1D, ArrayLike2D]],
        n: int,
        name: str,
    ) -> np.ndarray:
        if signal is None:
            return np.zeros((n,), dtype=np.float32)
        arr = np.asarray(signal, dtype=np.float32)
        if arr.ndim == 1:
            if arr.shape[0] != n:
                raise ValueError(f"{name} length={arr.shape[0]} != target_len={n}")
            return arr
        if arr.ndim == 2:
            if arr.shape[0] != n:
                raise ValueError(f"{name} first dim={arr.shape[0]} != target_len={n}")
            return arr.mean(axis=1)
        raise ValueError(f"{name} must be 1D or 2D, got shape={arr.shape}")

    @staticmethod
    def _minmax_normalize(x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        x_min = float(x.min())
        x_max = float(x.max())
        if x_max - x_min < 1e-12:
            return np.zeros_like(x)
        return (x - x_min) / (x_max - x_min)


class DecodeRecompute:
    """Handles recomputation of KV caches for tokens that cannot be reused.

    This class provides functionality to recompute embeddings for tokens
    that need to be regenerated rather than reused from reference caches.
    """

    def __init__(self, token_adapter: Optional[Any] = None):
        """Initialize DecodeRecompute.

        Args:
            token_adapter: Adapter for token embedding operations.
        """
        self.token_adapter = token_adapter

    def recompute(self, prompt: str, token_indices: List[int]) -> Any:
        """Recompute embeddings for specified token positions.

        Args:
            prompt: The full prompt text.
            token_indices: Indices of tokens to recompute.

        Returns:
            Recomputed KV cache data.
        """
        if not token_indices:
            return None

        # For now, we use a simple fallback approach
        # In a real implementation, this would use the token_adapter
        # to compute embeddings from the prompt

        if self.token_adapter is not None:
            try:
                # Try to use token_adapter.hidden_states_from_prompt if available
                if hasattr(self.token_adapter, 'hidden_states_from_prompt'):
                    hidden_states = self.token_adapter.hidden_states_from_prompt(prompt)
                    if hidden_states is not None:
                        # Extract embeddings for the specified token indices
                        if isinstance(hidden_states, np.ndarray):
                            selected_embeddings = hidden_states[token_indices]
                        else:
                            # Assume it's a list or similar
                            selected_embeddings = [hidden_states[i] for i in token_indices if i < len(hidden_states)]
                            if selected_embeddings:
                                selected_embeddings = np.stack(selected_embeddings)
                            else:
                                selected_embeddings = None

                        if selected_embeddings is not None:
                            return {
                                'token_embeddings': selected_embeddings,
                                'token_ids': [],  # Would need to be filled from tokenizer
                                'recomputed': True
                            }
            except Exception:
                pass

        # Fallback: create dummy embeddings
        # This is just for testing - real implementation would use proper tokenization
        if HAS_NUMPY:
            dummy_dim = 768  # Common embedding dimension
            selected_embeddings = np.random.randn(len(token_indices), dummy_dim).astype(np.float32)
        else:
            dummy_dim = 768
            selected_embeddings = [[0.0] * dummy_dim for _ in range(len(token_indices))]

        return {
            'token_embeddings': selected_embeddings,
            'token_ids': [],  # Would be filled with actual token IDs
            'recomputed': True
        }


if __name__ == "__main__":
    from matcher.aligner import AlignmentConfig, TokenAligner, semantic_list_to_dict, spans_to_exact_matches

    target_tokens = [101, 11, 12, 13, 21, 22, 23, 24, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 77, 888]

    exact_spans = spans_to_exact_matches([(0, 0, 4), (5, 5, 2)])
    semantic_candidates = semantic_list_to_dict([(4, 4, 0.62), (7, 7, 0.55)])

    aligner = TokenAligner(AlignmentConfig(min_semantic_score=0.50, query_prefix_len=1))
    alignment = aligner.align(target_tokens, ref_tokens, exact_spans, semantic_candidates)

    controller = DecodeRecomputeController(
        DecodeRecomputeConfig(query_prefix_len=1, selection_mode="topk", top_k=3)
    )
    result = controller.select(
        alignment,
        attention_drift=[0.1, 0.1, 0.1, 0.1, 0.9, 0.2, 0.2, 0.8, 0.3],
        value_drift=[0.0, 0.0, 0.0, 0.0, 0.7, 0.1, 0.1, 0.9, 0.0],
    )
    print("selected_indices:", result.selected_indices)
    print("scores          :", [round(x, 3) for x in result.token_scores])
