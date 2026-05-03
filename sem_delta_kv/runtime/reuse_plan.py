# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from matcher.aligner import AlignmentResult, MatchType
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import AlignmentResult, MatchType

SelectionResult = Any

TokenRange = Tuple[int, int]
TokenSegment = Tuple[int, int, int]
SemanticTokenSegment = Tuple[int, int, int, float]


@dataclass
class ReusePlan:
    """Unified plan for KV reuse execution.

    This dataclass consolidates outputs from matcher and selector modules
    to provide a fixed input format for the executor.

    Attributes:
        request_id: ID of the current request.
        ref_request_id: ID of the reference request whose cached states are reused.
        old_to_new_map: Mapping from reference token positions to current token positions.
        reuse_mask: Mask over current tokens; True means planner wants to reuse that token.
        recompute_mask: Mask over current tokens; True means planner wants to recompute it.
        confidence: Optional confidence score for the overall reuse plan.
        metadata: Optional additional metadata for debugging or advanced features.
    """

    request_id: Optional[str] = None
    ref_request_id: Optional[str] = None
    old_to_new_map: Dict[int, int] = field(default_factory=dict)
    reuse_mask: List[bool] = field(default_factory=list)
    recompute_mask: List[bool] = field(default_factory=list)
    confidence: float = 1.0
    metadata: Optional[Dict] = None

    def __post_init__(self) -> None:
        if len(self.reuse_mask) != len(self.recompute_mask):
            raise ValueError(
                "reuse_mask and recompute_mask must have the same length, got "
                f"{len(self.reuse_mask)} and {len(self.recompute_mask)}"
            )
        for new_idx, (reuse, recompute) in enumerate(
            zip(self.reuse_mask, self.recompute_mask, strict=False)
        ):
            if reuse and recompute:
                raise ValueError(
                    f"token index {new_idx} cannot be both reused and recomputed"
                )

    @property
    def target_length(self) -> int:
        """Return the number of tokens in the current request plan."""
        return len(self.reuse_mask)

    def reused_target_indices(self) -> List[int]:
        """Return current-token positions marked for reuse."""
        return [idx for idx, flag in enumerate(self.reuse_mask) if flag]

    def recomputed_target_indices(self) -> List[int]:
        """Return current-token positions marked for recomputation."""
        return [idx for idx, flag in enumerate(self.recompute_mask) if flag]

    def reused_source_indices(self) -> List[int]:
        """Return reference-token positions needed by this plan."""
        reused_targets = set(self.reused_target_indices())
        return [
            old_idx
            for old_idx, new_idx in sorted(self.old_to_new_map.items())
            if new_idx in reused_targets
        ]


@dataclass
class ReuseExecutionPlan:
    """Execution-friendly reuse plan for service-side KV gather and fuse.

    Args:
        request_id: Current request identifier.
        ref_request_id: Reference request identifier used for KV reuse.
        target_len: Number of target prompt tokens.
        exact_segments: Reusable exact-like segments as
            ``(target_start, ref_start, length)``.
        semantic_segments: Reusable semantic segments as
            ``(target_start, ref_start, length, score)``.
        planner_reuse_ranges: All target ranges the planner marks reusable.
        runtime_retrieve_ranges: Target ranges the current runtime can
            actually retrieve safely.
        recompute_indices: Target token indices that must be recomputed.
        reorder_index: ``target_pos -> ref_pos`` mapping, or ``-1`` for
            recomputed/unmapped target positions.
        confidence: Overall reuse confidence.
        layer_policy: Optional per-layer reuse/recompute policy.
        metadata: Additional debug or execution metadata.

    Returns:
        A dataclass instance consumed by future real KV executors. It also
        exposes legacy ``ReusePlan``-like properties for the current smoke
        executor path.
    """

    request_id: Optional[str] = None
    ref_request_id: Optional[str] = None
    target_len: int = 0
    exact_segments: List[TokenSegment] = field(default_factory=list)
    semantic_segments: List[SemanticTokenSegment] = field(default_factory=list)
    planner_reuse_ranges: List[TokenRange] = field(default_factory=list)
    runtime_retrieve_ranges: List[TokenRange] = field(default_factory=list)
    recompute_indices: List[int] = field(default_factory=list)
    reorder_index: List[int] = field(default_factory=list)
    confidence: float = 1.0
    layer_policy: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.target_len < 0:
            raise ValueError(f"target_len must be non-negative, got {self.target_len}")
        if not self.reorder_index:
            self.reorder_index = [-1] * self.target_len
        if len(self.reorder_index) != self.target_len:
            raise ValueError(
                "reorder_index length must equal target_len, got "
                f"{len(self.reorder_index)} and {self.target_len}"
            )
        self.recompute_indices = sorted(
            {int(idx) for idx in self.recompute_indices if 0 <= int(idx) < self.target_len}
        )
        self.exact_segments = _normalize_segments(self.exact_segments)
        self.semantic_segments = _normalize_semantic_segments(self.semantic_segments)
        self.planner_reuse_ranges = _normalize_ranges(self.planner_reuse_ranges)
        self.runtime_retrieve_ranges = _normalize_ranges(self.runtime_retrieve_ranges)

    @classmethod
    def from_alignment_and_selection(
        cls,
        alignment_result: AlignmentResult,
        selection_result: Optional[SelectionResult] = None,
        *,
        request_id: Optional[str] = None,
        ref_request_id: Optional[str] = None,
        min_segment_tokens: int = 1,
        runtime_prefix_only: bool = True,
        confidence: Optional[float] = None,
        layer_policy: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "ReuseExecutionPlan":
        """Build an execution plan from matcher and selector outputs.

        Args:
            alignment_result: Token alignment result produced by the matcher
                and aligner stack.
            selection_result: Optional selector result whose recompute mask
                decides which aligned tokens remain reusable.
            request_id: Current request identifier.
            ref_request_id: Reference request identifier.
            min_segment_tokens: Minimum range length retained for retrieve
                ranges.
            runtime_prefix_only: If true, limit runtime-retrievable ranges to
                the prefix-compatible subset currently supported by the safe
                LMCache load path.
            confidence: Optional explicit overall confidence.
            layer_policy: Optional layer-level execution policy.
            metadata: Optional metadata copied into the plan.

        Returns:
            A normalized ``ReuseExecutionPlan``.
        """
        target_len = int(alignment_result.target_len)
        recompute_mask = _extract_recompute_mask(selection_result, target_len)
        match_map = list(alignment_result.match_map)
        match_scores = list(alignment_result.match_scores)
        match_types = list(alignment_result.match_types)

        exact_segments: List[TokenSegment] = []
        semantic_segments: List[SemanticTokenSegment] = []
        for target_start, ref_start, length in alignment_result.segments:
            if length <= 0:
                continue
            for reusable_start, reusable_ref, reusable_length in (
                _split_segment_by_recompute(
                    int(target_start),
                    int(ref_start),
                    int(length),
                    recompute_mask,
                )
            ):
                segment_type = match_types[reusable_start]
                if segment_type in (MatchType.EXACT, MatchType.QUERY_PRESERVE):
                    exact_segments.append(
                        (reusable_start, reusable_ref, reusable_length)
                    )
                elif segment_type == MatchType.SEMANTIC:
                    avg_score = _average_segment_score(
                        match_scores,
                        reusable_start,
                        reusable_length,
                    )
                    semantic_segments.append(
                        (
                            reusable_start,
                            reusable_ref,
                            reusable_length,
                            avg_score,
                        )
                    )

        planner_reuse_ranges = _ranges_from_reuse_mask(
            _build_reuse_mask(match_map, recompute_mask),
            min_segment_tokens=min_segment_tokens,
        )
        runtime_retrieve_ranges = (
            _prefix_compatible_ranges(planner_reuse_ranges)
            if runtime_prefix_only
            else list(planner_reuse_ranges)
        )
        recompute_indices = [idx for idx, flag in enumerate(recompute_mask) if flag]
        reorder_index = [
            int(ref_idx) if int(ref_idx) >= 0 and not recompute_mask[idx] else -1
            for idx, ref_idx in enumerate(match_map[:target_len])
        ]

        if confidence is None:
            confidence = _average_valid_score(match_scores)

        return cls(
            request_id=request_id,
            ref_request_id=ref_request_id,
            target_len=target_len,
            exact_segments=exact_segments,
            semantic_segments=semantic_segments,
            planner_reuse_ranges=planner_reuse_ranges,
            runtime_retrieve_ranges=runtime_retrieve_ranges,
            recompute_indices=recompute_indices,
            reorder_index=reorder_index,
            confidence=float(confidence),
            layer_policy=layer_policy,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_reuse_plan(
        cls,
        plan: ReusePlan,
        *,
        min_segment_tokens: int = 1,
        runtime_prefix_only: bool = True,
    ) -> "ReuseExecutionPlan":
        """Build an execution plan from the legacy ``ReusePlan`` shape.

        Args:
            plan: Legacy reuse plan.
            min_segment_tokens: Minimum retained retrieve range length.
            runtime_prefix_only: Whether to keep only prefix-compatible
                runtime retrieve ranges.

        Returns:
            A ``ReuseExecutionPlan`` preserving the legacy masks and mapping.
        """
        target_len = plan.target_length
        recompute_indices = plan.recomputed_target_indices()
        reorder_index = [-1] * target_len
        for ref_idx, target_idx in plan.old_to_new_map.items():
            if 0 <= target_idx < target_len and plan.reuse_mask[target_idx]:
                reorder_index[target_idx] = int(ref_idx)

        planner_reuse_ranges = _ranges_from_reuse_mask(
            plan.reuse_mask,
            min_segment_tokens=min_segment_tokens,
        )
        runtime_retrieve_ranges = (
            _prefix_compatible_ranges(planner_reuse_ranges)
            if runtime_prefix_only
            else planner_reuse_ranges
        )
        return cls(
            request_id=plan.request_id,
            ref_request_id=plan.ref_request_id,
            target_len=target_len,
            planner_reuse_ranges=planner_reuse_ranges,
            runtime_retrieve_ranges=runtime_retrieve_ranges,
            recompute_indices=recompute_indices,
            reorder_index=reorder_index,
            confidence=plan.confidence,
            metadata=dict(plan.metadata or {}),
        )

    @property
    def target_length(self) -> int:
        """Return the number of tokens in the target request."""
        return self.target_len

    @property
    def old_to_new_map(self) -> Dict[int, int]:
        """Return a reference-position to target-position mapping."""
        return {
            int(ref_idx): target_idx
            for target_idx, ref_idx in enumerate(self.reorder_index)
            if int(ref_idx) >= 0
        }

    @property
    def reuse_mask(self) -> List[bool]:
        """Return a target-token mask for positions with reusable KV."""
        recompute = set(self.recompute_indices)
        return [
            ref_idx >= 0 and idx not in recompute
            for idx, ref_idx in enumerate(self.reorder_index)
        ]

    @property
    def recompute_mask(self) -> List[bool]:
        """Return a target-token mask for positions requiring recompute."""
        recompute = set(self.recompute_indices)
        return [idx in recompute for idx in range(self.target_len)]

    def reused_target_indices(self) -> List[int]:
        """Return current-token positions marked for reuse."""
        return [idx for idx, flag in enumerate(self.reuse_mask) if flag]

    def recomputed_target_indices(self) -> List[int]:
        """Return current-token positions marked for recomputation."""
        return list(self.recompute_indices)

    def reused_source_indices(self) -> List[int]:
        """Return reference-token positions needed by this execution plan."""
        return [
            int(ref_idx)
            for ref_idx in self.reorder_index
            if int(ref_idx) >= 0
        ]

    def recompute_ranges(self) -> List[TokenRange]:
        """Return contiguous target ranges that require recomputation."""
        recompute = set(self.recompute_indices)
        return _ranges_from_reuse_mask(
            [idx in recompute for idx in range(self.target_len)],
            min_segment_tokens=1,
        )

    def to_request_configs(self) -> Dict[str, Any]:
        """Return LMCache request-config fields represented by this plan."""
        configs: Dict[str, Any] = {}
        if self.exact_segments or self.semantic_segments:
            ranges = _merge_ranges(
                [(start, start + length) for start, _ref, length in self.exact_segments]
                + [
                    (start, start + length)
                    for start, _ref, length, _score in self.semantic_segments
                ]
            )
            configs["lmcache.segment_ranges"] = [[start, end] for start, end in ranges]
        if self.planner_reuse_ranges:
            configs["lmcache.planner_retrieve_ranges"] = [
                [start, end] for start, end in self.planner_reuse_ranges
            ]
        if self.runtime_retrieve_ranges:
            configs["lmcache.retrieve_ranges"] = [
                [start, end] for start, end in self.runtime_retrieve_ranges
            ]
        if self.recompute_indices:
            configs["lmcache.blend.recompute_indices"] = list(self.recompute_indices)
        if self.layer_policy:
            configs["lmcache.layer_policy"] = dict(self.layer_policy)
        return configs

    def build_request_ready_config(
        self,
        *,
        covered_prefix_tokens: int,
        fallback_reason: Optional[str],
        loaded_block_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Return a single-cut request config safe for the current server path."""

        return self.build_single_cut_fallback_config(
            covered_prefix_tokens=covered_prefix_tokens,
            fallback_reason=fallback_reason,
            loaded_block_ids=loaded_block_ids,
        )

    def build_single_cut_fallback_config(
        self,
        *,
        covered_prefix_tokens: int,
        fallback_reason: Optional[str],
        loaded_block_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Return the prefix-only fallback config for the current service path."""

        prefix_tokens = max(0, min(int(covered_prefix_tokens), self.target_len))
        request_configs = self.to_request_configs()
        if prefix_tokens > 0:
            request_configs["lmcache.retrieve_ranges"] = [[0, prefix_tokens]]
        else:
            request_configs.pop("lmcache.retrieve_ranges", None)
        request_configs["lmcache.covered_prefix_tokens"] = prefix_tokens
        request_configs["lmcache.missing_from_token"] = prefix_tokens
        request_configs["lmcache.fallback_reason"] = fallback_reason
        request_configs["lmcache.loaded_block_ids"] = [
            int(block_id) for block_id in (loaded_block_ids or [])
        ]
        return request_configs

    def build_multi_span_plan(
        self,
        *,
        covered_prefix_tokens: int,
        fallback_reason: Optional[str],
        loaded_block_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Return the full planner-level multi-span selective prefill plan."""

        prefix_tokens = max(0, min(int(covered_prefix_tokens), self.target_len))
        loaded_blocks = [int(block_id) for block_id in (loaded_block_ids or [])]
        reusable_spans = [[start, end] for start, end in self.planner_reuse_ranges]
        recompute_spans = [[start, end] for start, end in self.recompute_ranges()]
        return {
            "target_len": self.target_len,
            "reusable_spans": reusable_spans,
            "recompute_spans": recompute_spans,
            "planner_retrieve_ranges": reusable_spans,
            "runtime_retrieve_ranges": reusable_spans,
            "effective_runtime_retrieve_ranges": reusable_spans,
            "effective_runtime_recompute_ranges": recompute_spans,
            "multi_span_runtime_enabled": len(reusable_spans) > 1,
            "multi_span_fallback_reason": None,
            "multi_span_recompute_enabled": len(recompute_spans) > 0,
            "multi_span_recompute_fallback_reason": None,
            "covered_prefix_tokens": prefix_tokens,
            "missing_from_token": prefix_tokens,
            "fallback_reason": fallback_reason,
            "loaded_block_ids": loaded_blocks,
            "single_cut_runtime_retrieve_ranges": (
                [[0, prefix_tokens]] if prefix_tokens > 0 else []
            ),
        }

    def build_multi_span_request_config(
        self,
        *,
        covered_prefix_tokens: int,
        fallback_reason: Optional[str],
        loaded_block_ids: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Return a multi-span request config plus compatibility fields."""

        multi_span_plan = self.build_multi_span_plan(
            covered_prefix_tokens=covered_prefix_tokens,
            fallback_reason=fallback_reason,
            loaded_block_ids=loaded_block_ids,
        )
        request_configs = self.to_request_configs()
        request_configs["lmcache.retrieve_ranges"] = [
            list(span) for span in multi_span_plan["runtime_retrieve_ranges"]
        ]
        request_configs["lmcache.planner_retrieve_ranges"] = [
            list(span) for span in multi_span_plan["planner_retrieve_ranges"]
        ]
        request_configs["lmcache.reusable_spans"] = [
            list(span) for span in multi_span_plan["reusable_spans"]
        ]
        request_configs["lmcache.recompute_ranges"] = [
            list(span) for span in multi_span_plan["recompute_spans"]
        ]
        request_configs["lmcache.multi_span_plan"] = dict(multi_span_plan)
        request_configs["lmcache.effective_runtime_retrieve_ranges"] = [
            list(span) for span in multi_span_plan["effective_runtime_retrieve_ranges"]
        ]
        request_configs["lmcache.effective_runtime_recompute_ranges"] = [
            list(span) for span in multi_span_plan["effective_runtime_recompute_ranges"]
        ]
        request_configs["lmcache.multi_span_runtime_enabled"] = bool(
            multi_span_plan["multi_span_runtime_enabled"]
        )
        request_configs["lmcache.multi_span_fallback_reason"] = (
            multi_span_plan["multi_span_fallback_reason"]
        )
        request_configs["lmcache.multi_span_recompute_enabled"] = bool(
            multi_span_plan["multi_span_recompute_enabled"]
        )
        request_configs["lmcache.multi_span_recompute_fallback_reason"] = (
            multi_span_plan["multi_span_recompute_fallback_reason"]
        )
        request_configs["lmcache.covered_prefix_tokens"] = int(
            multi_span_plan["covered_prefix_tokens"]
        )
        request_configs["lmcache.missing_from_token"] = int(
            multi_span_plan["missing_from_token"]
        )
        request_configs["lmcache.fallback_reason"] = fallback_reason
        request_configs["lmcache.loaded_block_ids"] = list(
            multi_span_plan["loaded_block_ids"]
        )
        return request_configs


def _extract_recompute_mask(
    selection_result: Optional[SelectionResult],
    target_len: int,
) -> List[bool]:
    if selection_result is None:
        return [False] * target_len
    mask = list(getattr(selection_result, "recompute_mask", []) or [])
    normalized = [bool(flag) for flag in mask[:target_len]]
    if len(normalized) < target_len:
        normalized.extend([False] * (target_len - len(normalized)))
    return normalized


def _build_reuse_mask(
    match_map: Sequence[int],
    recompute_mask: Sequence[bool],
) -> List[bool]:
    return [
        idx < len(match_map) and int(match_map[idx]) >= 0 and not recompute_mask[idx]
        for idx in range(len(recompute_mask))
    ]


def _ranges_from_reuse_mask(
    reuse_mask: Sequence[bool],
    *,
    min_segment_tokens: int,
) -> List[TokenRange]:
    ranges: List[TokenRange] = []
    idx = 0
    while idx < len(reuse_mask):
        if not reuse_mask[idx]:
            idx += 1
            continue
        start = idx
        idx += 1
        while idx < len(reuse_mask) and reuse_mask[idx]:
            idx += 1
        if idx - start >= min_segment_tokens:
            ranges.append((start, idx))
    return ranges


def _split_segment_by_recompute(
    target_start: int,
    ref_start: int,
    length: int,
    recompute_mask: Sequence[bool],
) -> List[TokenSegment]:
    segments: List[TokenSegment] = []
    offset = 0
    while offset < length:
        target_idx = target_start + offset
        if target_idx >= len(recompute_mask):
            break
        if recompute_mask[target_idx]:
            offset += 1
            continue
        span_offset = offset
        offset += 1
        while (
            offset < length
            and target_start + offset < len(recompute_mask)
            and not recompute_mask[target_start + offset]
        ):
            offset += 1
        segments.append(
            (
                target_start + span_offset,
                ref_start + span_offset,
                offset - span_offset,
            )
        )
    return segments


def _prefix_compatible_ranges(ranges: Sequence[TokenRange]) -> List[TokenRange]:
    prefix_ranges: List[TokenRange] = []
    expected_start = 0
    for start, end in ranges:
        if int(start) != expected_start:
            break
        prefix_ranges.append((int(start), int(end)))
        expected_start = int(end)
    return prefix_ranges


def _average_segment_score(
    scores: Sequence[float],
    start: int,
    length: int,
) -> float:
    values = [float(score) for score in scores[start : start + length] if score >= 0]
    return sum(values) / len(values) if values else 0.0


def _average_valid_score(scores: Sequence[float]) -> float:
    values = [float(score) for score in scores if score >= 0]
    return sum(values) / len(values) if values else 1.0


def _normalize_segments(segments: Sequence[TokenSegment]) -> List[TokenSegment]:
    return [
        (int(target_start), int(ref_start), int(length))
        for target_start, ref_start, length in segments
        if int(length) > 0
    ]


def _normalize_semantic_segments(
    segments: Sequence[SemanticTokenSegment],
) -> List[SemanticTokenSegment]:
    return [
        (int(target_start), int(ref_start), int(length), float(score))
        for target_start, ref_start, length, score in segments
        if int(length) > 0
    ]


def _normalize_ranges(ranges: Sequence[TokenRange]) -> List[TokenRange]:
    return _merge_ranges(
        [
            (int(start), int(end))
            for start, end in ranges
            if int(end) > int(start)
        ]
    )


def _merge_ranges(ranges: Sequence[TokenRange]) -> List[TokenRange]:
    if not ranges:
        return []
    sorted_ranges = sorted((int(start), int(end)) for start, end in ranges)
    merged = [sorted_ranges[0]]
    for start, end in sorted_ranges[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged
