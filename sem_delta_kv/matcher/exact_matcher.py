from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .aligner import ExactSpanMatch


def longest_exact_prefix_length(
    target_tokens: Sequence[int],
    ref_tokens: Sequence[int],
) -> int:
    """Return the longest shared exact prefix length."""

    length = 0
    limit = min(len(target_tokens), len(ref_tokens))
    while length < limit and target_tokens[length] == ref_tokens[length]:
        length += 1
    return length


@dataclass
class ExactMatcherConfig:
    # 一个 exact span 至少多长才保留
    min_span_len: int = 2

    # 同一个 target 起点最多尝试多少个 reference 候选位置
    max_ref_candidates_per_token: int = 32

    # 是否要求最终选出的 span 在 target/ref 两边都不重叠
    enforce_non_overlap: bool = True

    # 是否保留长度为 1 的 token match
    allow_single_token_match: bool = False

    # 给位置接近的 span 一点小奖励
    locality_bias: float = 0.01

    # 是否只保留“最大”span，避免短 span 被长 span 包含
    remove_contained_spans: bool = True


class ExactMatcher:
    """
    负责找 target_tokens 和 ref_tokens 之间的 exact span matches。

    输出：
        List[ExactSpanMatch]
    可直接喂给 aligner.py 的 TokenAligner.align(..., exact_spans=...)
    """

    def __init__(self, config: Optional[ExactMatcherConfig] = None):
        self.config = config or ExactMatcherConfig()

    def match(
        self,
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
    ) -> List[ExactSpanMatch]:
        if not target_tokens or not ref_tokens:
            return []

        raw_spans = self._find_all_candidate_spans(target_tokens, ref_tokens)

        if self.config.remove_contained_spans:
            raw_spans = self._remove_contained_spans(raw_spans)

        selected = self._select_spans(raw_spans)
        return selected

    def _find_all_candidate_spans(
        self,
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
    ) -> List[ExactSpanMatch]:
        """
        用 token -> positions 倒排表 + 向右扩展，找所有候选 exact span。
        第一版优先可读性和稳定性，不追求最极致性能。

        修正点：
        以前对重复 token 的 ref 候选位置直接截前 K 个，容易偏向 reference 前部。
        现在改成：按“距离当前 target 位置更近”优先挑候选，再做截断。
        """
        ref_pos_index: Dict[int, List[int]] = {}
        for r_idx, tok in enumerate(ref_tokens):
            ref_pos_index.setdefault(tok, []).append(r_idx)

        spans: List[ExactSpanMatch] = []
        seen = set()

        for t_idx, tok in enumerate(target_tokens):
            candidate_ref_positions = ref_pos_index.get(tok, [])
            if not candidate_ref_positions:
                continue

            candidate_ref_positions = self._prune_candidate_positions(
                target_tokens=target_tokens,
                ref_tokens=ref_tokens,
                target_idx=t_idx,
                candidate_ref_positions=candidate_ref_positions,
            )

            for r_idx in candidate_ref_positions:
                length = self._longest_common_prefix(
                    target_tokens,
                    ref_tokens,
                    t_idx,
                    r_idx,
                )

                if length <= 0:
                    continue

                if length == 1 and not self.config.allow_single_token_match:
                    continue

                if length < self.config.min_span_len:
                    continue

                key = (t_idx, r_idx, length)
                if key in seen:
                    continue
                seen.add(key)

                score = self._score_span(
                    target_start=t_idx,
                    ref_start=r_idx,
                    length=length,
                )

                spans.append(
                    ExactSpanMatch(
                        target_start=t_idx,
                        ref_start=r_idx,
                        length=length,
                        score=score,
                    )
                )

        return spans

    def _prune_candidate_positions(
        self,
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
        target_idx: int,
        candidate_ref_positions: Sequence[int],
    ) -> List[int]:
        max_k = self.config.max_ref_candidates_per_token
        if max_k <= 0 or len(candidate_ref_positions) <= max_k:
            return list(candidate_ref_positions)

        # 先用一个很便宜的 preview（最多看前 3 个 token）估计“这是不是一个长 span 的开头”，
        # 再用位置接近度做次级排序。这样能避免重复 token 时只盯着 reference 前部。
        def preview_len(r_idx: int, max_preview: int = 3) -> int:
            length = 0
            while (
                target_idx + length < len(target_tokens)
                and r_idx + length < len(ref_tokens)
                and length < max_preview
                and target_tokens[target_idx + length] == ref_tokens[r_idx + length]
            ):
                length += 1
            return length

        ranked = sorted(
            candidate_ref_positions,
            key=lambda r_idx: (-preview_len(r_idx), abs(r_idx - target_idx), r_idx),
        )
        return ranked[:max_k]

    @staticmethod
    def _longest_common_prefix(
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
        t_start: int,
        r_start: int,
    ) -> int:
        length = 0
        t_len = len(target_tokens)
        r_len = len(ref_tokens)

        while (
            t_start + length < t_len
            and r_start + length < r_len
            and target_tokens[t_start + length] == ref_tokens[r_start + length]
        ):
            length += 1

        return length

    def _score_span(self, target_start: int, ref_start: int, length: int) -> float:
        """
        给 exact span 一个简单分数：
        - 长度越长越好
        - 位置越接近略微更好
        """
        distance = abs(target_start - ref_start)
        return float(length) - self.config.locality_bias * distance

    def _remove_contained_spans(
        self,
        spans: List[ExactSpanMatch],
    ) -> List[ExactSpanMatch]:
        """
        去掉被更长 span 完全包含的 span，减少噪声。
        例如：
            A: target[10:20] <-> ref[30:40]
            B: target[12:15] <-> ref[32:35]
        那 B 会被去掉。
        """
        if not spans:
            return spans

        spans_sorted = sorted(
            spans,
            key=lambda s: (s.length, s.score),
            reverse=True,
        )

        kept: List[ExactSpanMatch] = []

        for span in spans_sorted:
            if not self._is_contained_by_any(span, kept):
                kept.append(span)

        kept.sort(key=lambda s: (s.target_start, s.ref_start))
        return kept

    @staticmethod
    def _is_contained_by_any(
        span: ExactSpanMatch,
        others: Sequence[ExactSpanMatch],
    ) -> bool:
        t0, t1 = span.target_start, span.target_start + span.length
        r0, r1 = span.ref_start, span.ref_start + span.length

        for other in others:
            ot0, ot1 = other.target_start, other.target_start + other.length
            or0, or1 = other.ref_start, other.ref_start + other.length

            target_contained = ot0 <= t0 and t1 <= ot1
            ref_contained = or0 <= r0 and r1 <= or1

            if target_contained and ref_contained:
                return True

        return False

    def _select_spans(
        self,
        spans: List[ExactSpanMatch],
    ) -> List[ExactSpanMatch]:
        """
        从候选 span 中选最终结果。
        默认策略：
        - 长 span 优先
        - 分数高优先
        - 若 enforce_non_overlap=True，则 target/ref 两侧都不允许重叠
        """
        if not spans:
            return []

        spans_sorted = sorted(
            spans,
            key=lambda s: (s.length, s.score),
            reverse=True,
        )

        selected: List[ExactSpanMatch] = []
        used_target = set()
        used_ref = set()

        for span in spans_sorted:
            t_indices = range(span.target_start, span.target_start + span.length)
            r_indices = range(span.ref_start, span.ref_start + span.length)

            if self.config.enforce_non_overlap:
                if any(i in used_target for i in t_indices):
                    continue
                if any(i in used_ref for i in r_indices):
                    continue

            selected.append(span)

            if self.config.enforce_non_overlap:
                used_target.update(t_indices)
                used_ref.update(r_indices)

        selected.sort(key=lambda s: (s.target_start, s.ref_start))
        return selected


def spans_to_tuples(spans: Sequence[ExactSpanMatch]) -> List[Tuple[int, int, int]]:
    return [(s.target_start, s.ref_start, s.length) for s in spans]


if __name__ == "__main__":
    # ===== 最小自测 =====
    target_tokens = [101, 11, 12, 13, 21, 22, 23, 31, 32, 33, 999]
    ref_tokens = [555, 11, 12, 13, 777, 22, 23, 31, 32, 33, 888]

    matcher = ExactMatcher(
        ExactMatcherConfig(
            min_span_len=2,
            max_ref_candidates_per_token=16,
            enforce_non_overlap=True,
            allow_single_token_match=False,
            locality_bias=0.01,
            remove_contained_spans=True,
        )
    )

    spans = matcher.match(target_tokens, ref_tokens)

    print("Exact spans:")
    for s in spans:
        print(
            f"target[{s.target_start}:{s.target_start+s.length}] "
            f"<-> ref[{s.ref_start}:{s.ref_start+s.length}], "
            f"len={s.length}, score={s.score:.3f}"
        )

    print("As tuples:", spans_to_tuples(spans))
