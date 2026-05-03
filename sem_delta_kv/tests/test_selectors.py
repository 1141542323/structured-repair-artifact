from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcher.aligner import AlignmentConfig, TokenAligner, semantic_list_to_dict, spans_to_exact_matches
from selector.cacheblend_selector import CacheBlendSelector, CacheBlendSelectorConfig
from selector.kvshare_dhd_selector import KVShareDHDSelector, KVShareDHDSelectorConfig
from selector.hybrid_selector import HybridSelector, HybridSelectorConfig


def build_alignment():
    target_tokens = [101, 11, 12, 13, 21, 22, 23, 24, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 77, 888]

    exact_spans = spans_to_exact_matches([(0, 0, 4), (5, 5, 2)])
    semantic_candidates = semantic_list_to_dict([
        (4, 4, 0.62),
        (7, 7, 0.55),
    ])

    aligner = TokenAligner(
        AlignmentConfig(
            preserve_query_prefix=True,
            query_prefix_len=1,
            min_semantic_score=0.50,
        )
    )
    return aligner.align(target_tokens, ref_tokens, exact_spans, semantic_candidates)


def test_cacheblend_selector():
    alignment = build_alignment()
    selector = CacheBlendSelector(
        CacheBlendSelectorConfig(
            preserve_query_prefix=True,
            query_prefix_len=1,
            semantic_score_threshold=0.70,
            expand_left=1,
            expand_right=1,
        )
    )
    prev_layer = [False, False, False, False, True, False, False, True, False]
    result = selector.select(alignment, prev_layer_mask=prev_layer)

    # 4 和 7 是低分 semantic，8 是 unmatched，且 1 号位置 query prefix 被保护
    assert 4 in result.selected_indices
    assert 7 in result.selected_indices
    assert 8 in result.selected_indices
    assert 0 not in result.selected_indices


def test_kvshare_selector():
    alignment = build_alignment()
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
    result = selector.select(alignment, attention_importance=attention, value_deviation=value_dev)

    assert 4 in result.selected_indices
    assert 7 in result.selected_indices
    assert 8 in result.selected_indices  # unmatched mandatory
    assert 0 not in result.selected_indices


def test_hybrid_selector():
    alignment = build_alignment()
    selector = HybridSelector(
        HybridSelectorConfig(
            combine_mode="weighted_sum",
            selection_mode="topk",
            top_k=4,
        )
    )
    attention = [0.1, 0.1, 0.1, 0.1, 0.9, 0.2, 0.2, 0.8, 0.3]
    value_dev = [0.0, 0.0, 0.0, 0.0, 0.7, 0.1, 0.1, 0.9, 0.0]
    prev_layer = [False, False, False, False, True, False, False, True, False]
    result = selector.select(
        alignment,
        prev_layer_mask=prev_layer,
        attention_importance=attention,
        value_deviation=value_dev,
    )

    assert 8 in result.selected_indices
    assert len(result.selected_indices) >= 3


if __name__ == "__main__":
    test_cacheblend_selector()
    test_kvshare_selector()
    test_hybrid_selector()
    print("All selector tests passed.")
