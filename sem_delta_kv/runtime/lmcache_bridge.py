# SPDX-License-Identifier: Apache-2.0

# Standard
from typing import Any, Dict, List, Optional, Sequence, Tuple

BLEND_SELECTION_MODE_FIXED = "fixed"
BLEND_SELECTION_MODE_LAYERWISE_REFINE = "layerwise_refine"

try:
    from matcher.aligner import MatchType
    from runtime.reuse_plan import ReuseExecutionPlan
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import MatchType
    from ..runtime.reuse_plan import ReuseExecutionPlan


def build_lmcache_segment_request_configs(
    alignment_result: Any,
    selection_result: Optional[Any] = None,
    *,
    execution_plan: Optional[ReuseExecutionPlan] = None,
    min_segment_tokens: int = 2,
    exact_like_only: bool = False,
    blend_selection_mode: Optional[str] = BLEND_SELECTION_MODE_FIXED,
) -> Optional[Dict[str, Any]]:
    """Build LMCache request configs from planner outputs.

    The returned config is safe to pass through
    ``sampling_params.extra_args["kv_transfer_params"]``.
    ``lmcache.segment_ranges`` keeps lookup/store keys aligned with planner
    segmentation. ``lmcache.planner_retrieve_ranges`` records all non-recompute
    spans suggested by the planner, while ``lmcache.retrieve_ranges`` keeps only
    the prefix-compatible subset that the current LMCache load path can safely
    consume.
    """
    if execution_plan is None and isinstance(alignment_result, ReuseExecutionPlan):
        execution_plan = alignment_result

    if execution_plan is not None:
        request_configs = execution_plan.to_request_configs()
        if (
            selection_result is not None
            and "lmcache.blend.recompute_indices" not in request_configs
        ):
            selected = getattr(selection_result, "selected_indices", None)
            if selected is None and isinstance(selection_result, dict):
                selected = selection_result.get("selected_indices")
            if selected is not None:
                request_configs["lmcache.blend.recompute_indices"] = [
                    int(idx) for idx in selected
                ]
        if "lmcache.blend.recompute_indices" in request_configs:
            request_configs["lmcache.blend.selection_mode"] = (
                _normalize_blend_selection_mode(blend_selection_mode)
            )
        return request_configs or None

    if alignment_result is None:
        return None

    target_len = int(getattr(alignment_result, "target_len", 0))
    if target_len <= 0:
        return None

    segments = list(getattr(alignment_result, "segments", []) or [])
    if not segments:
        return None

    recompute_mask = _extract_recompute_mask(selection_result, target_len)
    match_types = list(getattr(alignment_result, "match_types", []) or [])
    ranges = _build_partition_ranges(
        target_len=target_len,
        segments=segments,
        recompute_mask=recompute_mask,
        match_types=match_types,
        min_segment_tokens=min_segment_tokens,
        exact_like_only=exact_like_only,
    )
    if not ranges:
        return None

    request_configs: Dict[str, Any] = {
        "lmcache.segment_ranges": [[start, end] for start, end in ranges]
    }
    planner_retrieve_ranges = _extract_retrieve_ranges(ranges, recompute_mask)
    if planner_retrieve_ranges:
        request_configs["lmcache.planner_retrieve_ranges"] = [
            [start, end] for start, end in planner_retrieve_ranges
        ]
    retrieve_ranges = _extract_prefix_compatible_ranges(planner_retrieve_ranges)
    if retrieve_ranges:
        request_configs["lmcache.retrieve_ranges"] = [
            [start, end] for start, end in retrieve_ranges
        ]
    if selection_result is not None:
        selected = getattr(selection_result, "selected_indices", None)
        if selected is None and isinstance(selection_result, dict):
            selected = selection_result.get("selected_indices")
        if selected is not None:
            request_configs["lmcache.blend.recompute_indices"] = [
                int(idx) for idx in selected
            ]
            request_configs["lmcache.blend.selection_mode"] = (
                _normalize_blend_selection_mode(blend_selection_mode)
            )
    return request_configs


def _normalize_blend_selection_mode(selection_mode: Optional[str]) -> str:
    if selection_mode == BLEND_SELECTION_MODE_LAYERWISE_REFINE:
        return BLEND_SELECTION_MODE_LAYERWISE_REFINE
    return BLEND_SELECTION_MODE_FIXED


def _extract_retrieve_ranges(
    ranges: Sequence[Tuple[int, int]],
    recompute_mask: Sequence[bool],
) -> List[Tuple[int, int]]:
    retrieve_ranges: List[Tuple[int, int]] = []
    for start, end in ranges:
        if any(bool(recompute_mask[idx]) for idx in range(start, end)):
            continue
        retrieve_ranges.append((start, end))
    return retrieve_ranges


def _extract_prefix_compatible_ranges(
    ranges: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    prefix_ranges: List[Tuple[int, int]] = []
    expected_start = 0
    for start, end in ranges:
        if int(start) != expected_start:
            break
        prefix_ranges.append((int(start), int(end)))
        expected_start = int(end)
    return prefix_ranges


def _extract_recompute_mask(
    selection_result: Optional[Any],
    target_len: int,
) -> List[bool]:
    if selection_result is None:
        return [False] * target_len

    mask = getattr(selection_result, "recompute_mask", None)
    if mask is None and isinstance(selection_result, dict):
        mask = selection_result.get("recompute_mask")
    if mask is None:
        return [False] * target_len

    normalized = [bool(x) for x in list(mask)[:target_len]]
    if len(normalized) < target_len:
        normalized.extend([False] * (target_len - len(normalized)))
    return normalized


def _build_partition_ranges(
    *,
    target_len: int,
    segments: Sequence[Tuple[int, int, int]],
    recompute_mask: Sequence[bool],
    match_types: Sequence[Any],
    min_segment_tokens: int,
    exact_like_only: bool,
) -> List[Tuple[int, int]]:
    ranges: List[Tuple[int, int]] = []
    cursor = 0

    for target_start, _ref_start, length in segments:
        seg_start = int(target_start)
        seg_end = seg_start + int(length)
        if cursor < seg_start:
            ranges.extend(
                _split_by_recompute(cursor, seg_start, recompute_mask, min_segment_tokens)
            )

        segment_ranges = _split_by_recompute(
            seg_start,
            seg_end,
            recompute_mask,
            min_segment_tokens,
        )
        if exact_like_only:
            segment_ranges = [
                (start, end)
                for start, end in segment_ranges
                if _is_exact_like_range(start, end, match_types)
            ]
        ranges.extend(segment_ranges)
        cursor = max(cursor, seg_end)

    if cursor < target_len:
        ranges.extend(
            _split_by_recompute(cursor, target_len, recompute_mask, min_segment_tokens)
        )

    return _merge_adjacent_ranges(ranges)


def _split_by_recompute(
    start: int,
    end: int,
    recompute_mask: Sequence[bool],
    min_segment_tokens: int,
) -> List[Tuple[int, int]]:
    if start >= end:
        return []

    ranges: List[Tuple[int, int]] = []
    span_start = start
    current_flag = bool(recompute_mask[start])

    for idx in range(start + 1, end):
        flag = bool(recompute_mask[idx])
        if flag == current_flag:
            continue
        if idx - span_start >= min_segment_tokens:
            ranges.append((span_start, idx))
        span_start = idx
        current_flag = flag

    if end - span_start >= min_segment_tokens:
        ranges.append((span_start, end))

    if not ranges:
        ranges.append((start, end))
    return ranges


def _is_exact_like_range(
    start: int,
    end: int,
    match_types: Sequence[Any],
) -> bool:
    exact_like = {MatchType.EXACT, MatchType.QUERY_PRESERVE}
    for idx in range(start, end):
        if idx >= len(match_types) or match_types[idx] not in exact_like:
            return False
    return True


def _merge_adjacent_ranges(
    ranges: Sequence[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    if not ranges:
        return []

    merged: List[Tuple[int, int]] = [tuple(ranges[0])]
    for start, end in ranges[1:]:
        prev_start, prev_end = merged[-1]
        if start < prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged
