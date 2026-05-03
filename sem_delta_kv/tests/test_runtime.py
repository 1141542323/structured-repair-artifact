from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcher.aligner import AlignmentConfig, TokenAligner, semantic_list_to_dict, spans_to_exact_matches
from runtime.decode_recompute import DecodeRecomputeConfig, DecodeRecomputeController
from runtime.kv_fuser import KVFuser
from runtime.reuse_plan import ReuseExecutionPlan
from runtime.scheduler import RuntimeScheduler, RuntimeSchedulerConfig
from selector.cacheblend_selector import CacheBlendSelector, CacheBlendSelectorConfig
from selector.hybrid_selector import HybridSelector, HybridSelectorConfig


def build_alignment_and_selection():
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
    alignment = aligner.align(target_tokens, ref_tokens, exact_spans, semantic_candidates)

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
    selection = selector.select(alignment, prev_layer_mask=prev_layer)
    return alignment, selection


def test_kv_fuser_basic():
    alignment, selection = build_alignment_and_selection()
    fuser = KVFuser()

    ref_k = np.arange(alignment.ref_len * 2, dtype=np.float32).reshape(alignment.ref_len, 2)
    ref_v = ref_k + 100.0

    recompute_n = len(selection.selected_indices)
    recomputed_k = np.full((recompute_n, 2), -1.0, dtype=np.float32)
    recomputed_v = np.full((recompute_n, 2), -2.0, dtype=np.float32)

    fused = fuser.fuse(ref_k, ref_v, alignment, selection, recomputed_k, recomputed_v)

    copied_indices = [i for i, flag in enumerate(fused.plan.copy_mask) if flag]
    for idx in copied_indices:
        assert np.allclose(fused.target_keys[idx], ref_k[alignment.match_map[idx]])
        assert np.allclose(fused.target_values[idx], ref_v[alignment.match_map[idx]])

    for idx in selection.selected_indices:
        assert np.allclose(fused.target_keys[idx], np.array([-1.0, -1.0], dtype=np.float32))
        assert np.allclose(fused.target_values[idx], np.array([-2.0, -2.0], dtype=np.float32))

    assert fused.plan.reusable_segments[0] == (0, 0, 3)


def test_scheduler_multilayer():
    alignment, _selection = build_alignment_and_selection()
    selector = HybridSelector(
        HybridSelectorConfig(combine_mode="weighted_sum", selection_mode="topk", top_k=4)
    )
    scheduler = RuntimeScheduler(RuntimeSchedulerConfig(num_layers=3))

    attention = [
        [0.1, 0.1, 0.1, 0.1, 0.9, 0.2, 0.2, 0.8, 0.3],
        [0.1, 0.1, 0.1, 0.1, 0.8, 0.2, 0.2, 0.9, 0.3],
        [0.1, 0.1, 0.1, 0.1, 0.7, 0.2, 0.2, 1.0, 0.3],
    ]
    value_dev = [
        [0.0, 0.0, 0.0, 0.0, 0.7, 0.1, 0.1, 0.9, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.8, 0.1, 0.1, 0.8, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.9, 0.1, 0.1, 0.7, 0.0],
    ]

    schedule = scheduler.schedule(alignment, selector, attention_importance=attention, value_deviation=value_dev)
    assert len(schedule.layers) == 3
    assert len(schedule.final_recompute_mask) == alignment.target_len
    assert any(schedule.final_recompute_mask)
    assert schedule.execution_plan is not None
    assert schedule.execution_plan.target_len == alignment.target_len
    assert schedule.execution_plan.layer_policy["num_layers"] == 3
    assert schedule.execution_plan.recompute_indices == [
        idx for idx, flag in enumerate(schedule.final_recompute_mask) if flag
    ]


def test_kv_fuser_execution_plan_clips_to_runtime_ranges():
    execution_plan = ReuseExecutionPlan(
        request_id="req",
        ref_request_id="ref",
        target_len=4,
        planner_reuse_ranges=[(0, 1), (3, 4)],
        runtime_retrieve_ranges=[(0, 1)],
        recompute_indices=[2],
        reorder_index=[0, -1, -1, 3],
    )
    ref_k = np.arange(8, dtype=np.float32).reshape(4, 2)
    ref_v = ref_k + 100.0
    recomputed_k = np.array([[-1.0, -1.0]], dtype=np.float32)
    recomputed_v = np.array([[-2.0, -2.0]], dtype=np.float32)

    fused = KVFuser().fuse_from_execution_plan(
        ref_k,
        ref_v,
        execution_plan,
        recomputed_k,
        recomputed_v,
    )

    assert fused.copied_indices == [0]
    assert fused.recomputed_indices == [2]
    assert 3 in fused.unresolved_indices
    assert np.allclose(fused.target_keys[0], ref_k[0])
    assert np.allclose(fused.target_values[2], np.array([-2.0, -2.0], dtype=np.float32))


def test_decode_recompute_controller():
    alignment, _selection = build_alignment_and_selection()
    controller = DecodeRecomputeController(
        DecodeRecomputeConfig(
            preserve_query_prefix=True,
            query_prefix_len=1,
            selection_mode="topk",
            top_k=2,
        )
    )

    result = controller.select(
        alignment_result=alignment,
        attention_drift=[0.1, 0.1, 0.1, 0.1, 0.9, 0.2, 0.2, 0.8, 0.3],
        value_drift=[0.0, 0.0, 0.0, 0.0, 0.7, 0.1, 0.1, 0.9, 0.0],
    )

    assert 8 in result.selected_indices  # last token + unmatched mandatory
    assert 0 not in result.selected_indices
    assert len(result.token_scores) == alignment.target_len


if __name__ == "__main__":
    test_kv_fuser_basic()
    test_scheduler_multilayer()
    test_decode_recompute_controller()
    print("All runtime tests passed.")
