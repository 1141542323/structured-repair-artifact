# SPDX-License-Identifier: Apache-2.0

from ..matcher.aligner import (
    AlignmentConfig,
    TokenAligner,
    semantic_list_to_dict,
    spans_to_exact_matches,
)
from ..runtime.lmcache_bridge import (
    BLEND_SELECTION_MODE_LAYERWISE_REFINE,
    build_lmcache_segment_request_configs,
)
from ..runtime.reuse_plan import ReuseExecutionPlan
from ..selector.cacheblend_selector import CacheBlendSelector, CacheBlendSelectorConfig


def test_build_lmcache_segment_request_configs_includes_segments_and_indices():
    target_tokens = [101, 11, 12, 13, 21, 22, 23, 24, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 77, 888]
    exact_spans = spans_to_exact_matches([(0, 0, 4), (5, 5, 2)])
    semantic_candidates = semantic_list_to_dict([(4, 4, 0.62), (7, 7, 0.55)])

    alignment = TokenAligner(
        AlignmentConfig(min_semantic_score=0.50, query_prefix_len=1)
    ).align(target_tokens, ref_tokens, exact_spans, semantic_candidates)
    selection = CacheBlendSelector(
        CacheBlendSelectorConfig(query_prefix_len=1, semantic_score_threshold=0.70)
    ).select(alignment)

    request_configs = build_lmcache_segment_request_configs(
        alignment,
        selection,
        min_segment_tokens=1,
        blend_selection_mode=BLEND_SELECTION_MODE_LAYERWISE_REFINE,
    )

    assert request_configs is not None
    assert request_configs["lmcache.segment_ranges"] == [
        [0, 4],
        [4, 5],
        [5, 7],
        [7, 8],
        [8, 9],
    ]
    assert request_configs["lmcache.planner_retrieve_ranges"] == [[0, 4], [5, 7]]
    assert request_configs["lmcache.retrieve_ranges"] == [[0, 4]]
    assert request_configs["lmcache.blend.recompute_indices"] == [4, 7, 8]
    assert request_configs["lmcache.blend.selection_mode"] == (
        BLEND_SELECTION_MODE_LAYERWISE_REFINE
    )


def test_build_lmcache_segment_request_configs_from_execution_plan():
    target_tokens = [101, 11, 12, 13, 21, 22, 23, 24, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 77, 888]
    exact_spans = spans_to_exact_matches([(0, 0, 4), (5, 5, 2)])
    semantic_candidates = semantic_list_to_dict([(4, 4, 0.62), (7, 7, 0.55)])

    alignment = TokenAligner(
        AlignmentConfig(min_semantic_score=0.50, query_prefix_len=1)
    ).align(target_tokens, ref_tokens, exact_spans, semantic_candidates)
    selection = CacheBlendSelector(
        CacheBlendSelectorConfig(query_prefix_len=1, semantic_score_threshold=0.70)
    ).select(alignment)
    execution_plan = ReuseExecutionPlan.from_alignment_and_selection(
        alignment,
        selection,
        request_id="req",
        ref_request_id="ref",
    )

    request_configs = build_lmcache_segment_request_configs(
        alignment,
        selection,
        execution_plan=execution_plan,
        blend_selection_mode=BLEND_SELECTION_MODE_LAYERWISE_REFINE,
    )

    assert request_configs is not None
    assert request_configs["lmcache.planner_retrieve_ranges"] == [[0, 4], [5, 7]]
    assert request_configs["lmcache.retrieve_ranges"] == [[0, 4]]
    assert request_configs["lmcache.blend.recompute_indices"] == [4, 7, 8]
