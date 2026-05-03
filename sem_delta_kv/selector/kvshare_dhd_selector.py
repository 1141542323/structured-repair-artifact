from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from matcher.aligner import AlignmentResult, MatchType
    from selector.cacheblend_selector import SelectionResult
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import AlignmentResult, MatchType
    from .cacheblend_selector import SelectionResult

ArrayLike1D = Union[Sequence[float], np.ndarray]
ArrayLike2D = Union[Sequence[Sequence[float]], np.ndarray]


@dataclass
class KVShareDHDSelectorConfig:
    """
    KVShare / DHD 风格选择器原型。

    核心分数：
        score_i = w_attn * attn_i + w_value * value_dev_i + 其他偏置

    这里不强绑某个具体 attention/value 计算方式，
    只要求外部把“每个 target token 的注意力重要性”和“value deviation”传进来。
    """

    preserve_query_prefix: bool = True
    query_prefix_len: int = 0

    # 基础权重
    attention_weight: float = 0.5
    value_deviation_weight: float = 0.5

    # 附加偏置
    mismatch_bonus: float = 1.0
    low_semantic_bonus: float = 0.4
    low_semantic_threshold: float = 0.70

    # 归一化
    normalize_attention: bool = True
    normalize_value_deviation: bool = True

    # 选择策略
    selection_mode: str = "threshold"   # threshold | topk | budget_ratio
    score_threshold: float = 0.60
    top_k: int = 8
    budget_ratio: float = 0.25

    # mismatch token 是否强制保留进选择结果
    always_include_unmatched: bool = True


class KVShareDHDSelector:
    def __init__(self, config: Optional[KVShareDHDSelectorConfig] = None):
        self.config = config or KVShareDHDSelectorConfig()

    def select(
        self,
        alignment_result: AlignmentResult,
        attention_importance: Optional[Union[ArrayLike1D, ArrayLike2D]] = None,
        value_deviation: Optional[Union[ArrayLike1D, ArrayLike2D]] = None,
    ) -> SelectionResult:
        n = alignment_result.target_len
        attn = self._prepare_token_signal(attention_importance, n, name="attention_importance")
        value_dev = self._prepare_token_signal(value_deviation, n, name="value_deviation")

        if self.config.normalize_attention:
            attn = self._minmax_normalize(attn)
        if self.config.normalize_value_deviation:
            value_dev = self._minmax_normalize(value_dev)

        scores = [0.0 for _ in range(n)]
        selected = [False for _ in range(n)]
        protected = [False for _ in range(n)]
        mandatory = [False for _ in range(n)]

        if self.config.preserve_query_prefix and self.config.query_prefix_len > 0:
            q = min(self.config.query_prefix_len, n)
            for i in range(q):
                protected[i] = True

        for i in range(n):
            scores[i] = (
                self.config.attention_weight * float(attn[i])
                + self.config.value_deviation_weight * float(value_dev[i])
            )

            if alignment_result.mismatch_mask[i]:
                scores[i] += self.config.mismatch_bonus
                if self.config.always_include_unmatched:
                    mandatory[i] = True

            if (
                alignment_result.match_types[i] == MatchType.SEMANTIC
                and alignment_result.match_scores[i] < self.config.low_semantic_threshold
            ):
                scores[i] += self.config.low_semantic_bonus

        chosen = self._pick_tokens(scores, protected, mandatory)
        for i in range(n):
            selected[i] = chosen[i]

        # protected token 默认不重算；mandatory unmatched 优先级更高
        for i in range(n):
            if protected[i] and not mandatory[i]:
                selected[i] = False

        selected_indices = [i for i, x in enumerate(selected) if x]
        protected_indices = [i for i, x in enumerate(protected) if x]
        mandatory_indices = [i for i, x in enumerate(mandatory) if x]
        reuse_mask = [not x for x in selected]
        segments = self._mask_to_segments(selected)

        stats = {
            "target_len": float(n),
            "recompute_tokens": float(len(selected_indices)),
            "recompute_ratio": float(len(selected_indices) / n) if n > 0 else 0.0,
            "protected_tokens": float(len(protected_indices)),
            "mandatory_tokens": float(len(mandatory_indices)),
            "avg_score": float(sum(scores) / n) if n > 0 else 0.0,
            "num_recompute_segments": float(len(segments)),
        }

        return SelectionResult(
            target_len=n,
            recompute_mask=selected,
            reuse_mask=reuse_mask,
            selected_indices=selected_indices,
            protected_indices=protected_indices,
            token_scores=scores,
            recompute_segments=segments,
            mandatory_indices=mandatory_indices,
            stats=stats,
        )

    def _pick_tokens(
        self,
        scores: Sequence[float],
        protected: Sequence[bool],
        mandatory: Sequence[bool],
    ) -> List[bool]:
        n = len(scores)
        result = [False for _ in range(n)]

        for i, m in enumerate(mandatory):
            if m:
                result[i] = True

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
            for i, _score in candidates[:k]:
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
            for i, _score in candidates[:slots]:
                result[i] = True
            return result

        raise ValueError(
            f"Unsupported selection_mode={self.config.selection_mode}, "
            f"expected one of: threshold | topk | budget_ratio"
        )

    @staticmethod
    def _prepare_token_signal(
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
                raise ValueError(
                    f"{name} first dim={arr.shape[0]} != target_len={n}"
                )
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

    @staticmethod
    def _mask_to_segments(mask: Sequence[bool]) -> List[Tuple[int, int]]:
        segments: List[Tuple[int, int]] = []
        i = 0
        n = len(mask)
        while i < n:
            if not mask[i]:
                i += 1
                continue
            start = i
            j = i + 1
            while j < n and mask[j]:
                j += 1
            segments.append((start, j - start))
            i = j
        return segments


if __name__ == "__main__":
    from matcher.aligner import AlignmentConfig, TokenAligner, semantic_list_to_dict, spans_to_exact_matches

    target_tokens = [101, 11, 12, 13, 21, 22, 23, 24, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 77, 888]

    exact_spans = spans_to_exact_matches([(0, 0, 4), (5, 5, 2)])
    semantic_candidates = semantic_list_to_dict([
        (4, 4, 0.62),
        (7, 7, 0.55),
    ])

    aligner = TokenAligner(AlignmentConfig(min_semantic_score=0.50, query_prefix_len=1))
    result = aligner.align(target_tokens, ref_tokens, exact_spans, semantic_candidates)

    selector = KVShareDHDSelector(
        KVShareDHDSelectorConfig(
            preserve_query_prefix=True,
            query_prefix_len=1,
            selection_mode="topk",
            top_k=3,
        )
    )

    attention = [0.1, 0.1, 0.1, 0.1, 0.9, 0.2, 0.2, 0.8, 0.3]
    value_dev = [0.0, 0.0, 0.0, 0.0, 0.7, 0.1, 0.1, 0.9, 0.0]

    selected = selector.select(result, attention_importance=attention, value_deviation=value_dev)
    print("scores            :", [round(x, 3) for x in selected.token_scores])
    print("selected_indices  :", selected.selected_indices)
    print("recompute_segments:", selected.recompute_segments)
