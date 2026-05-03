from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


class MatchType(str, Enum):
    EXACT = "exact"
    SEMANTIC = "semantic"
    QUERY_PRESERVE = "query_preserve"
    UNMATCHED = "unmatched"


@dataclass
class TokenMatch:
    target_idx: int
    ref_idx: int
    score: float
    match_type: MatchType
    source: str = ""


@dataclass
class ExactSpanMatch:
    target_start: int
    ref_start: int
    length: int
    score: float = 1.0


@dataclass
class AlignmentConfig:
    preserve_query_prefix: bool = True
    query_prefix_len: int = 0
    prefer_exact: bool = True
    allow_ref_reuse: bool = False
    monotonic_bias: float = 0.10
    locality_bias: float = 0.05
    min_semantic_score: float = 0.0
    max_ref_distance: Optional[int] = None
    unmatched_score: float = -1.0


@dataclass
class AlignmentResult:
    target_len: int
    ref_len: int
    match_map: List[int]
    match_scores: List[float]
    match_types: List[MatchType]
    mismatch_mask: List[bool]
    aligned_ref_mask: List[bool]
    matched_target_indices: List[int]
    unmatched_target_indices: List[int]
    segments: List[Tuple[int, int, int]]
    stats: Dict[str, float] = field(default_factory=dict)

    def matched_ratio(self) -> float:
        if self.target_len == 0:
            return 0.0
        return len(self.matched_target_indices) / self.target_len

    def build_reorder_index(self, fill_value: int = -1) -> List[int]:
        """
        给后续 KV fuser 用：
        reorder_index[t] = 应该从 reference 的哪个位置取 KV
        若为 fill_value，说明这个 target token 需要后续 fallback / recompute
        """
        return [idx if idx >= 0 else fill_value for idx in self.match_map]


class TokenAligner:
    """
    合并 exact matcher 和 semantic matcher 的结果，输出 target -> reference 的 token 对齐映射。

    设计目标：
    1. 融合 query prefix / exact span / semantic token 三路结果
    2. 尽量保持映射单调/局部连续，便于后续 KV 重排
    3. 显式标出 mismatch token，供 selector / delta_prompt 使用
    4. prefer_exact 配置应当真实生效：
       - True : exact 先占位，再用 semantic 补剩余 token
       - False: semantic 先占位，再用 exact 补剩余 token
    """

    def __init__(self, config: Optional[AlignmentConfig] = None):
        self.config = config or AlignmentConfig()

    def align(
        self,
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
        exact_spans: Optional[Sequence[ExactSpanMatch]] = None,
        semantic_candidates: Optional[Dict[int, Sequence[Tuple[int, float]]]] = None,
    ) -> AlignmentResult:
        target_len = len(target_tokens)
        ref_len = len(ref_tokens)

        match_map = [-1 for _ in range(target_len)]
        match_scores = [self.config.unmatched_score for _ in range(target_len)]
        match_types = [MatchType.UNMATCHED for _ in range(target_len)]
        used_ref = [False for _ in range(ref_len)]

        exact_spans = list(exact_spans or [])
        semantic_candidates = dict(semantic_candidates or {})

        # Step 1: 尽量保留 query 前缀原位匹配
        if self.config.preserve_query_prefix and self.config.query_prefix_len > 0:
            q = min(self.config.query_prefix_len, target_len, ref_len)
            for i in range(q):
                if target_tokens[i] == ref_tokens[i]:
                    self._assign(
                        match_map,
                        match_scores,
                        match_types,
                        used_ref,
                        target_idx=i,
                        ref_idx=i,
                        score=1.0,
                        match_type=MatchType.QUERY_PRESERVE,
                    )

        # exact span 按长度优先，长度相同按分数优先
        exact_spans.sort(key=lambda x: (x.length, x.score), reverse=True)

        # Step 2/3: exact 与 semantic 的优先级由 prefer_exact 控制
        if self.config.prefer_exact:
            self._apply_exact_spans(
                exact_spans=exact_spans,
                target_tokens=target_tokens,
                ref_tokens=ref_tokens,
                match_map=match_map,
                match_scores=match_scores,
                match_types=match_types,
                used_ref=used_ref,
            )
            self._apply_semantic_matches(
                semantic_candidates=semantic_candidates,
                match_map=match_map,
                match_scores=match_scores,
                match_types=match_types,
                used_ref=used_ref,
                ref_len=ref_len,
            )
        else:
            self._apply_semantic_matches(
                semantic_candidates=semantic_candidates,
                match_map=match_map,
                match_scores=match_scores,
                match_types=match_types,
                used_ref=used_ref,
                ref_len=ref_len,
            )
            self._apply_exact_spans(
                exact_spans=exact_spans,
                target_tokens=target_tokens,
                ref_tokens=ref_tokens,
                match_map=match_map,
                match_scores=match_scores,
                match_types=match_types,
                used_ref=used_ref,
            )

        # Step 4: 统计与分段
        mismatch_mask = [x < 0 for x in match_map]
        aligned_ref_mask = [False for _ in range(ref_len)]
        for r in match_map:
            if r >= 0:
                aligned_ref_mask[r] = True

        matched_target_indices = [i for i, r in enumerate(match_map) if r >= 0]
        unmatched_target_indices = [i for i, r in enumerate(match_map) if r < 0]
        segments = self._build_segments(match_map=match_map, match_types=match_types)

        stats = self._build_stats(
            match_map=match_map,
            match_scores=match_scores,
            match_types=match_types,
            segments=segments,
            target_len=target_len,
            ref_len=ref_len,
        )

        return AlignmentResult(
            target_len=target_len,
            ref_len=ref_len,
            match_map=match_map,
            match_scores=match_scores,
            match_types=match_types,
            mismatch_mask=mismatch_mask,
            aligned_ref_mask=aligned_ref_mask,
            matched_target_indices=matched_target_indices,
            unmatched_target_indices=unmatched_target_indices,
            segments=segments,
            stats=stats,
        )

    def _apply_exact_spans(
        self,
        exact_spans: Sequence[ExactSpanMatch],
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
        match_map: List[int],
        match_scores: List[float],
        match_types: List[MatchType],
        used_ref: List[bool],
    ) -> None:
        for span in exact_spans:
            self._apply_exact_span(
                span=span,
                target_tokens=target_tokens,
                ref_tokens=ref_tokens,
                match_map=match_map,
                match_scores=match_scores,
                match_types=match_types,
                used_ref=used_ref,
            )

    def _apply_semantic_matches(
        self,
        semantic_candidates: Dict[int, Sequence[Tuple[int, float]]],
        match_map: List[int],
        match_scores: List[float],
        match_types: List[MatchType],
        used_ref: List[bool],
        ref_len: int,
    ) -> None:
        prev_ref: Optional[int] = None
        for t_idx in range(len(match_map)):
            if match_map[t_idx] != -1:
                prev_ref = match_map[t_idx]
                continue

            candidates = semantic_candidates.get(t_idx, [])
            chosen = self._select_best_semantic_candidate(
                target_idx=t_idx,
                candidates=candidates,
                used_ref=used_ref,
                prev_ref=prev_ref,
                ref_len=ref_len,
            )

            if chosen is not None:
                ref_idx, score = chosen
                self._assign(
                    match_map,
                    match_scores,
                    match_types,
                    used_ref,
                    target_idx=t_idx,
                    ref_idx=ref_idx,
                    score=score,
                    match_type=MatchType.SEMANTIC,
                )
                prev_ref = ref_idx

    def _apply_exact_span(
        self,
        span: ExactSpanMatch,
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
        match_map: List[int],
        match_scores: List[float],
        match_types: List[MatchType],
        used_ref: List[bool],
    ) -> None:
        t0, r0, length = span.target_start, span.ref_start, span.length
        if length <= 0:
            return

        target_len = len(target_tokens)
        ref_len = len(ref_tokens)

        for offset in range(length):
            t_idx = t0 + offset
            r_idx = r0 + offset
            if t_idx >= target_len or r_idx >= ref_len:
                break
            if match_map[t_idx] != -1:
                continue
            if (not self.config.allow_ref_reuse) and used_ref[r_idx]:
                continue
            # 保守起见，exact span 上 token 必须真的相等
            if target_tokens[t_idx] != ref_tokens[r_idx]:
                continue

            self._assign(
                match_map,
                match_scores,
                match_types,
                used_ref,
                target_idx=t_idx,
                ref_idx=r_idx,
                score=span.score,
                match_type=MatchType.EXACT,
            )

    def _select_best_semantic_candidate(
        self,
        target_idx: int,
        candidates: Sequence[Tuple[int, float]],
        used_ref: Sequence[bool],
        prev_ref: Optional[int],
        ref_len: int,
    ) -> Optional[Tuple[int, float]]:
        """
        对 semantic candidates 做一个简单但稳的重排友好选择：
        - 先过滤低分
        - 尽量不重复用 ref token
        - 偏好与前一个 ref_idx 单调且局部连续
        """
        best_ref = None
        best_value = float("-inf")

        for ref_idx, raw_score in candidates:
            if ref_idx < 0 or ref_idx >= ref_len:
                continue
            if raw_score < self.config.min_semantic_score:
                continue
            if (not self.config.allow_ref_reuse) and used_ref[ref_idx]:
                continue

            value = raw_score

            if prev_ref is not None:
                if ref_idx >= prev_ref:
                    value += self.config.monotonic_bias
                else:
                    value -= self.config.monotonic_bias

                distance = abs(ref_idx - (prev_ref + 1))
                value -= self.config.locality_bias * distance

            if self.config.max_ref_distance is not None and prev_ref is not None:
                if abs(ref_idx - prev_ref) > self.config.max_ref_distance:
                    continue

            if value > best_value:
                best_value = value
                best_ref = (ref_idx, raw_score)

        return best_ref

    @staticmethod
    def _assign(
        match_map: List[int],
        match_scores: List[float],
        match_types: List[MatchType],
        used_ref: List[bool],
        target_idx: int,
        ref_idx: int,
        score: float,
        match_type: MatchType,
    ) -> None:
        match_map[target_idx] = ref_idx
        match_scores[target_idx] = score
        match_types[target_idx] = match_type
        if 0 <= ref_idx < len(used_ref):
            used_ref[ref_idx] = True

    @staticmethod
    def _segment_group(match_type: MatchType) -> str:
        if match_type in (MatchType.EXACT, MatchType.QUERY_PRESERVE):
            return "exact_like"
        if match_type == MatchType.SEMANTIC:
            return "semantic"
        return "other"

    @classmethod
    def _build_segments(
        cls,
        match_map: Sequence[int],
        match_types: Sequence[MatchType],
    ) -> List[Tuple[int, int, int]]:
        """
        输出连续映射段：
        (target_start, ref_start, length)

        条件：
        - target 连续
        - ref 连续递增
        - match_type 一致

        这样可以避免把一段 exact + semantic 混合映射错误地看成一段“完全可安全复用”的连续块。
        """
        segments: List[Tuple[int, int, int]] = []
        n = len(match_map)
        i = 0

        while i < n:
            if match_map[i] < 0:
                i += 1
                continue

            t0 = i
            r0 = match_map[i]
            current_group = cls._segment_group(match_types[i])
            length = 1
            j = i + 1

            while (
                j < n
                and match_map[j] >= 0
                and match_map[j] == match_map[j - 1] + 1
                and cls._segment_group(match_types[j]) == current_group
            ):
                length += 1
                j += 1

            segments.append((t0, r0, length))
            i = j

        return segments

    @staticmethod
    def _build_stats(
        match_map: Sequence[int],
        match_scores: Sequence[float],
        match_types: Sequence[MatchType],
        segments: Sequence[Tuple[int, int, int]],
        target_len: int,
        ref_len: int,
    ) -> Dict[str, float]:
        matched = sum(1 for x in match_map if x >= 0)
        unmatched = target_len - matched
        exact = sum(1 for x in match_types if x == MatchType.EXACT)
        semantic = sum(1 for x in match_types if x == MatchType.SEMANTIC)
        query_preserve = sum(1 for x in match_types if x == MatchType.QUERY_PRESERVE)

        valid_scores = [s for s in match_scores if s >= 0]
        avg_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0

        return {
            "target_len": float(target_len),
            "ref_len": float(ref_len),
            "matched_tokens": float(matched),
            "unmatched_tokens": float(unmatched),
            "matched_ratio": float(matched / target_len) if target_len > 0 else 0.0,
            "exact_matches": float(exact),
            "semantic_matches": float(semantic),
            "query_preserve_matches": float(query_preserve),
            "num_segments": float(len(segments)),
            "avg_match_score": float(avg_score),
        }


def spans_to_exact_matches(
    spans: Iterable[Tuple[int, int, int]],
    score: float = 1.0,
) -> List[ExactSpanMatch]:
    return [
        ExactSpanMatch(target_start=t, ref_start=r, length=l, score=score)
        for (t, r, l) in spans
    ]


def semantic_list_to_dict(
    pairs: Iterable[Tuple[int, int, float]],
) -> Dict[int, List[Tuple[int, float]]]:
    """
    把扁平三元组转成:
    {
        target_idx: [(ref_idx, score), ...]
    }
    """
    result: Dict[int, List[Tuple[int, float]]] = {}
    for t_idx, r_idx, score in pairs:
        result.setdefault(t_idx, []).append((r_idx, score))
    return result


if __name__ == "__main__":
    # 最小自测
    target_tokens = [101, 11, 12, 13, 21, 22, 23, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 888]

    exact_spans = spans_to_exact_matches([
        (0, 0, 4),  # 101,11,12,13
    ])

    semantic_candidates = semantic_list_to_dict([
        (4, 4, 0.62),
        (4, 5, 0.71),
        (5, 5, 0.95),
        (6, 6, 0.96),
    ])

    aligner = TokenAligner(
        AlignmentConfig(
            preserve_query_prefix=True,
            query_prefix_len=1,
            prefer_exact=True,
            allow_ref_reuse=False,
            monotonic_bias=0.05,
            locality_bias=0.01,
            min_semantic_score=0.60,
        )
    )

    result = aligner.align(
        target_tokens=target_tokens,
        ref_tokens=ref_tokens,
        exact_spans=exact_spans,
        semantic_candidates=semantic_candidates,
    )

    print("match_map       :", result.match_map)
    print("match_types     :", [x.value for x in result.match_types])
    print("mismatch_mask   :", result.mismatch_mask)
    print("segments        :", result.segments)
    print("stats           :", result.stats)
