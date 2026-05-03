from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from matcher.aligner import AlignmentResult, MatchType
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import AlignmentResult, MatchType


@dataclass
class CacheBlendSelectorConfig:
    """
    面向 CacheBlend 风格的“选择性重算”选择器。

    当前实现偏工程原型：
    - mismatch token 必选重算
    - 低置信 semantic token 可重算
    - 上一层已经重算的 token，会在当前层做局部扩张（模拟 gradual filtering）
    - exact 段默认尽量复用
    """

    # query 前缀是否强制复用（一般系统 prompt / query token 不想被重排破坏）
    preserve_query_prefix: bool = True
    query_prefix_len: int = 0

    # mismatch 一定重算
    always_recompute_unmatched: bool = True

    # 低分 semantic token 也重算
    recompute_low_semantic: bool = True
    semantic_score_threshold: float = 0.70

    # 在 mismatch 周围额外扩张一些 token，提升稳健性
    expand_left: int = 1
    expand_right: int = 1

    # 上一层重算 token 在本层的传播半径（gradual filtering 的简化版）
    use_prev_layer_mask: bool = True
    prev_layer_expand_radius: int = 1

    # exact 段过短时也可以选择重算，避免碎片化复用
    recompute_short_exact_segments: bool = False
    short_exact_segment_len: int = 2

    # 可选预算：若 > 0，则总重算 token 不超过该比例
    # 注意 mandatory token（如 unmatched）不会被预算裁掉
    max_recompute_ratio: Optional[float] = None

    # 分数项
    unmatched_bonus: float = 1.0
    low_semantic_bonus: float = 0.8
    prev_layer_bonus: float = 0.6
    neighbor_bonus: float = 0.3
    short_exact_bonus: float = 0.2


@dataclass
class SelectionResult:
    target_len: int
    recompute_mask: List[bool]
    reuse_mask: List[bool]
    selected_indices: List[int]
    protected_indices: List[int]
    token_scores: List[float]
    recompute_segments: List[Tuple[int, int]]
    mandatory_indices: List[int]
    stats: Dict[str, float] = field(default_factory=dict)

    def recompute_ratio(self) -> float:
        if self.target_len == 0:
            return 0.0
        return len(self.selected_indices) / self.target_len


class CacheBlendSelector:
    def __init__(self, config: Optional[CacheBlendSelectorConfig] = None):
        self.config = config or CacheBlendSelectorConfig()

    def select(
        self,
        alignment_result: AlignmentResult,
        prev_layer_mask: Optional[Sequence[bool]] = None,
    ) -> SelectionResult:
        n = alignment_result.target_len
        scores = [0.0 for _ in range(n)]
        selected = [False for _ in range(n)]
        mandatory = [False for _ in range(n)]
        protected = [False for _ in range(n)]

        self._mark_query_prefix_protected(protected, selected, scores, alignment_result)
        self._mark_unmatched(selected, mandatory, scores, alignment_result)
        self._mark_low_semantic(selected, scores, alignment_result)
        self._expand_around_mismatches(selected, scores, protected, alignment_result)
        self._propagate_prev_layer(selected, scores, protected, prev_layer_mask, n)
        self._mark_short_exact_segments(selected, scores, protected, alignment_result)

        # protected token 不参与重算，除非它本身是 mandatory unmatched（一般不会发生）
        for i in range(n):
            if protected[i] and not mandatory[i]:
                selected[i] = False

        if self.config.max_recompute_ratio is not None:
            selected = self._apply_budget(
                selected=selected,
                mandatory=mandatory,
                protected=protected,
                scores=scores,
                max_ratio=self.config.max_recompute_ratio,
            )

        selected_indices = [i for i, flag in enumerate(selected) if flag]
        protected_indices = [i for i, flag in enumerate(protected) if flag]
        mandatory_indices = [i for i, flag in enumerate(mandatory) if flag]
        reuse_mask = [not x for x in selected]
        segments = self._mask_to_segments(selected)

        stats = {
            "target_len": float(n),
            "recompute_tokens": float(len(selected_indices)),
            "recompute_ratio": float(len(selected_indices) / n) if n > 0 else 0.0,
            "protected_tokens": float(len(protected_indices)),
            "mandatory_tokens": float(len(mandatory_indices)),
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

    def _mark_query_prefix_protected(
        self,
        protected: List[bool],
        selected: List[bool],
        scores: List[float],
        alignment_result: AlignmentResult,
    ) -> None:
        if not self.config.preserve_query_prefix or self.config.query_prefix_len <= 0:
            return

        q = min(self.config.query_prefix_len, alignment_result.target_len)
        for i in range(q):
            protected[i] = True
            selected[i] = False
            scores[i] = min(scores[i], 0.0)

    def _mark_unmatched(
        self,
        selected: List[bool],
        mandatory: List[bool],
        scores: List[float],
        alignment_result: AlignmentResult,
    ) -> None:
        if not self.config.always_recompute_unmatched:
            return

        for i, is_mismatch in enumerate(alignment_result.mismatch_mask):
            if is_mismatch:
                selected[i] = True
                mandatory[i] = True
                scores[i] += self.config.unmatched_bonus

    def _mark_low_semantic(
        self,
        selected: List[bool],
        scores: List[float],
        alignment_result: AlignmentResult,
    ) -> None:
        if not self.config.recompute_low_semantic:
            return

        for i, match_type in enumerate(alignment_result.match_types):
            if match_type != MatchType.SEMANTIC:
                continue
            if alignment_result.match_scores[i] < self.config.semantic_score_threshold:
                selected[i] = True
                scores[i] += self.config.low_semantic_bonus

    def _expand_around_mismatches(
        self,
        selected: List[bool],
        scores: List[float],
        protected: List[bool],
        alignment_result: AlignmentResult,
    ) -> None:
        mismatch_indices = [i for i, x in enumerate(alignment_result.mismatch_mask) if x]
        n = alignment_result.target_len

        for idx in mismatch_indices:
            left = max(0, idx - self.config.expand_left)
            right = min(n - 1, idx + self.config.expand_right)
            for j in range(left, right + 1):
                if protected[j]:
                    continue
                if j == idx:
                    continue
                selected[j] = True
                scores[j] += self.config.neighbor_bonus

    def _propagate_prev_layer(
        self,
        selected: List[bool],
        scores: List[float],
        protected: List[bool],
        prev_layer_mask: Optional[Sequence[bool]],
        n: int,
    ) -> None:
        if not self.config.use_prev_layer_mask or prev_layer_mask is None:
            return

        if len(prev_layer_mask) != n:
            raise ValueError(
                f"len(prev_layer_mask)={len(prev_layer_mask)} != target_len={n}"
            )

        radius = max(0, self.config.prev_layer_expand_radius)
        for i, flag in enumerate(prev_layer_mask):
            if not flag:
                continue
            left = max(0, i - radius)
            right = min(n - 1, i + radius)
            for j in range(left, right + 1):
                if protected[j]:
                    continue
                selected[j] = True
                scores[j] += self.config.prev_layer_bonus

    def _mark_short_exact_segments(
        self,
        selected: List[bool],
        scores: List[float],
        protected: List[bool],
        alignment_result: AlignmentResult,
    ) -> None:
        if not self.config.recompute_short_exact_segments:
            return

        for t_start, _r_start, length in alignment_result.segments:
            if length > self.config.short_exact_segment_len:
                continue
            ok = True
            for i in range(t_start, t_start + length):
                if alignment_result.match_types[i] != MatchType.EXACT:
                    ok = False
                    break
            if not ok:
                continue
            for i in range(t_start, t_start + length):
                if protected[i]:
                    continue
                selected[i] = True
                scores[i] += self.config.short_exact_bonus

    @staticmethod
    def _apply_budget(
        selected: List[bool],
        mandatory: List[bool],
        protected: List[bool],
        scores: List[float],
        max_ratio: float,
    ) -> List[bool]:
        if not (0.0 <= max_ratio <= 1.0):
            raise ValueError(f"max_recompute_ratio must be in [0,1], got {max_ratio}")

        n = len(selected)
        budget = int(round(n * max_ratio))
        mandatory_count = sum(1 for x in mandatory if x)
        if budget <= mandatory_count:
            return [bool(m) for m in mandatory]

        result = [bool(m) for m in mandatory]
        slots_left = budget - mandatory_count

        candidates = [
            (i, scores[i])
            for i in range(n)
            if selected[i] and not mandatory[i] and not protected[i]
        ]
        candidates.sort(key=lambda x: (x[1], -x[0]), reverse=True)

        for i, _score in candidates[:slots_left]:
            result[i] = True

        return result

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

    selector = CacheBlendSelector(
        CacheBlendSelectorConfig(
            preserve_query_prefix=True,
            query_prefix_len=1,
            semantic_score_threshold=0.70,
        )
    )
    selected = selector.select(result, prev_layer_mask=[False, False, False, False, True, False, False, False, False])

    print("recompute_mask    :", selected.recompute_mask)
    print("selected_indices  :", selected.selected_indices)
    print("recompute_segments:", selected.recompute_segments)
    print("stats             :", selected.stats)
