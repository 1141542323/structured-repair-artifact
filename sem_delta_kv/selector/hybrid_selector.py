from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

try:
    from matcher.aligner import AlignmentResult
    from selector.cacheblend_selector import (
        CacheBlendSelector,
        CacheBlendSelectorConfig,
        SelectionResult,
    )
    from selector.kvshare_dhd_selector import (
        KVShareDHDSelector,
        KVShareDHDSelectorConfig,
    )
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import AlignmentResult
    from .cacheblend_selector import (
        CacheBlendSelector,
        CacheBlendSelectorConfig,
        SelectionResult,
    )
    from .kvshare_dhd_selector import (
        KVShareDHDSelector,
        KVShareDHDSelectorConfig,
    )


@dataclass
class HybridSelectorConfig:
    """
    混合选择器：
    先分别得到 CacheBlend 风格分数和 KVShare-DHD 风格分数，
    再做融合。
    """

    cacheblend_config: CacheBlendSelectorConfig = field(default_factory=CacheBlendSelectorConfig)
    kvshare_config: KVShareDHDSelectorConfig = field(default_factory=KVShareDHDSelectorConfig)

    combine_mode: str = "weighted_sum"   # union | intersection | weighted_sum
    cacheblend_weight: float = 0.5
    kvshare_weight: float = 0.5

    # weighted_sum 模式下的选取方式
    selection_mode: str = "threshold"    # threshold | topk | budget_ratio
    score_threshold: float = 0.75
    top_k: int = 8
    budget_ratio: float = 0.25

    # mismatch token 默认强制保留
    always_include_unmatched: bool = True


class HybridSelector:
    def __init__(self, config: Optional[HybridSelectorConfig] = None):
        self.config = config or HybridSelectorConfig()
        self.cacheblend_selector = CacheBlendSelector(self.config.cacheblend_config)
        self.kvshare_selector = KVShareDHDSelector(self.config.kvshare_config)

    def select(
        self,
        alignment_result: AlignmentResult,
        prev_layer_mask: Optional[Sequence[bool]] = None,
        attention_importance: Optional[Union[Sequence[float], Sequence[Sequence[float]]]] = None,
        value_deviation: Optional[Union[Sequence[float], Sequence[Sequence[float]]]] = None,
    ) -> SelectionResult:
        cb = self.cacheblend_selector.select(
            alignment_result=alignment_result,
            prev_layer_mask=prev_layer_mask,
        )
        kv = self.kvshare_selector.select(
            alignment_result=alignment_result,
            attention_importance=attention_importance,
            value_deviation=value_deviation,
        )

        mode = self.config.combine_mode.lower()
        if mode == "union":
            return self._combine_union(alignment_result, cb, kv)
        if mode == "intersection":
            return self._combine_intersection(alignment_result, cb, kv)
        if mode == "weighted_sum":
            return self._combine_weighted_sum(alignment_result, cb, kv)

        raise ValueError(
            f"Unsupported combine_mode={self.config.combine_mode}, expected union | intersection | weighted_sum"
        )

    def _combine_union(
        self,
        alignment_result: AlignmentResult,
        cb: SelectionResult,
        kv: SelectionResult,
    ) -> SelectionResult:
        n = alignment_result.target_len
        selected = [cb.recompute_mask[i] or kv.recompute_mask[i] for i in range(n)]
        protected_set = set(cb.protected_indices) | set(kv.protected_indices)
        mandatory_set = set(cb.mandatory_indices) | set(kv.mandatory_indices)
        protected = [i in protected_set for i in range(n)]
        mandatory = [i in mandatory_set for i in range(n)]
        scores = [cb.token_scores[i] + kv.token_scores[i] for i in range(n)]
        return self._finalize(alignment_result, selected, protected, mandatory, scores)

    def _combine_intersection(
        self,
        alignment_result: AlignmentResult,
        cb: SelectionResult,
        kv: SelectionResult,
    ) -> SelectionResult:
        n = alignment_result.target_len
        selected = [cb.recompute_mask[i] and kv.recompute_mask[i] for i in range(n)]
        protected_set = set(cb.protected_indices) | set(kv.protected_indices)
        mandatory_set = set(cb.mandatory_indices) | set(kv.mandatory_indices)
        protected = [i in protected_set for i in range(n)]
        mandatory = [i in mandatory_set for i in range(n)]
        for i, is_mismatch in enumerate(alignment_result.mismatch_mask):
            if self.config.always_include_unmatched and is_mismatch:
                selected[i] = True
                mandatory[i] = True
        scores = [cb.token_scores[i] + kv.token_scores[i] for i in range(n)]
        return self._finalize(alignment_result, selected, protected, mandatory, scores)

    def _combine_weighted_sum(
        self,
        alignment_result: AlignmentResult,
        cb: SelectionResult,
        kv: SelectionResult,
    ) -> SelectionResult:
        n = alignment_result.target_len
        scores = [
            self.config.cacheblend_weight * cb.token_scores[i]
            + self.config.kvshare_weight * kv.token_scores[i]
            for i in range(n)
        ]
        protected_set = set(cb.protected_indices) | set(kv.protected_indices)
        protected = [i in protected_set for i in range(n)]
        mandatory = [False for _ in range(n)]

        if self.config.always_include_unmatched:
            for i, is_mismatch in enumerate(alignment_result.mismatch_mask):
                if is_mismatch:
                    mandatory[i] = True

        selected = self._pick_by_mode(scores, protected, mandatory)
        return self._finalize(alignment_result, selected, protected, mandatory, scores)

    def _pick_by_mode(
        self,
        scores: Sequence[float],
        protected: Sequence[bool],
        mandatory: Sequence[bool],
    ) -> List[bool]:
        n = len(scores)
        selected = [bool(m) for m in mandatory]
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
                    selected[i] = True
            return selected

        if mode == "topk":
            k = max(0, min(self.config.top_k, len(candidates)))
            for i, _score in candidates[:k]:
                selected[i] = True
            return selected

        if mode == "budget_ratio":
            if not (0.0 <= self.config.budget_ratio <= 1.0):
                raise ValueError(
                    f"budget_ratio must be in [0,1], got {self.config.budget_ratio}"
                )
            budget = int(round(n * self.config.budget_ratio))
            used = sum(1 for x in selected if x)
            slots = max(0, budget - used)
            for i, _score in candidates[:slots]:
                selected[i] = True
            return selected

        raise ValueError(
            f"Unsupported selection_mode={self.config.selection_mode}, expected threshold | topk | budget_ratio"
        )

    def _finalize(
        self,
        alignment_result: AlignmentResult,
        selected: Sequence[bool],
        protected: Sequence[bool],
        mandatory: Sequence[bool],
        scores: Sequence[float],
    ) -> SelectionResult:
        n = alignment_result.target_len
        result = list(selected)
        for i in range(n):
            if protected[i] and not mandatory[i]:
                result[i] = False

        selected_indices = [i for i, x in enumerate(result) if x]
        protected_indices = [i for i, x in enumerate(protected) if x]
        mandatory_indices = [i for i, x in enumerate(mandatory) if x]
        reuse_mask = [not x for x in result]
        segments = self._mask_to_segments(result)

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
            recompute_mask=result,
            reuse_mask=reuse_mask,
            selected_indices=selected_indices,
            protected_indices=protected_indices,
            token_scores=list(scores),
            recompute_segments=segments,
            mandatory_indices=mandatory_indices,
            stats=stats,
        )

    @staticmethod
    def _mask_to_segments(mask: Sequence[bool]) -> List[Tuple[int, int]]:
        segments: List[Tuple[int, int]] = []
        n = len(mask)
        i = 0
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

    selector = HybridSelector(
        HybridSelectorConfig(
            combine_mode="weighted_sum",
            selection_mode="topk",
            top_k=4,
            cacheblend_weight=0.6,
            kvshare_weight=0.4,
            cacheblend_config=CacheBlendSelectorConfig(query_prefix_len=1),
            kvshare_config=KVShareDHDSelectorConfig(query_prefix_len=1),
        )
    )

    attention = [0.1, 0.1, 0.1, 0.1, 0.9, 0.2, 0.2, 0.8, 0.3]
    value_dev = [0.0, 0.0, 0.0, 0.0, 0.7, 0.1, 0.1, 0.9, 0.0]
    prev_layer = [False, False, False, False, True, False, False, True, False]

    selected = selector.select(
        alignment_result=result,
        prev_layer_mask=prev_layer,
        attention_importance=attention,
        value_deviation=value_dev,
    )

    print("scores            :", [round(x, 3) for x in selected.token_scores])
    print("selected_indices  :", selected.selected_indices)
    print("recompute_segments:", selected.recompute_segments)
