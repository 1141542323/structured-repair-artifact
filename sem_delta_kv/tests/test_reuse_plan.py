# SPDX-License-Identifier: Apache-2.0

import pytest
from ..matcher.aligner import (
    AlignmentConfig,
    TokenAligner,
    semantic_list_to_dict,
    spans_to_exact_matches,
)
from ..selector.cacheblend_selector import SelectionResult
from ..runtime.reuse_plan import ReuseExecutionPlan, ReusePlan


class TestReusePlan:
    """Test cases for ReusePlan dataclass."""

    def test_reuse_plan_creation(self):
        """Test basic ReusePlan creation and attribute access."""
        plan = ReusePlan(
            request_id="req_789",
            ref_request_id="ref_123",
            old_to_new_map={0: 0, 1: 1, 2: 2},
            reuse_mask=[True, True, False],
            recompute_mask=[False, False, True],
            confidence=0.85,
            metadata={"source": "test"}
        )

        assert plan.request_id == "req_789"
        assert plan.ref_request_id == "ref_123"
        assert plan.old_to_new_map == {0: 0, 1: 1, 2: 2}
        assert plan.reuse_mask == [True, True, False]
        assert plan.recompute_mask == [False, False, True]
        assert plan.confidence == 0.85
        assert plan.metadata == {"source": "test"}
        assert plan.reused_source_indices() == [0, 1]
        assert plan.recomputed_target_indices() == [2]

    def test_reuse_plan_defaults(self):
        """Test ReusePlan with default values."""
        plan = ReusePlan(
            ref_request_id="ref_456",
            old_to_new_map={},
            reuse_mask=[],
            recompute_mask=[],
            confidence=0.9
        )

        assert plan.metadata is None

    def test_reuse_plan_validation(self):
        """Test that ReusePlan validates input types."""
        # This would be tested if we add validation, but for now just ensure creation works
        plan = ReusePlan(
            ref_request_id="test",
            old_to_new_map={0: 1},
            reuse_mask=[True],
            recompute_mask=[False],
            confidence=1.0
        )
        assert plan is not None


def test_execution_plan_from_alignment_and_selection():
    """Test that planner outputs become an execution-friendly reuse plan."""
    target_tokens = [101, 11, 12, 13, 21, 22, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 888]
    alignment = TokenAligner(
        AlignmentConfig(query_prefix_len=1, min_semantic_score=0.5)
    ).align(
        target_tokens=target_tokens,
        ref_tokens=ref_tokens,
        exact_spans=spans_to_exact_matches([(0, 0, 4)]),
        semantic_candidates=semantic_list_to_dict([(4, 4, 0.75), (5, 5, 0.80)]),
    )
    selection = SelectionResult(
        target_len=alignment.target_len,
        recompute_mask=[False, False, False, False, True, False, True],
        reuse_mask=[True, True, True, True, False, True, False],
        selected_indices=[4, 6],
        protected_indices=[],
        token_scores=[0.0] * alignment.target_len,
        recompute_segments=[(4, 1), (6, 1)],
        mandatory_indices=[6],
    )

    plan = ReuseExecutionPlan.from_alignment_and_selection(
        alignment_result=alignment,
        selection_result=selection,
        request_id="req",
        ref_request_id="ref",
    )

    assert plan.request_id == "req"
    assert plan.ref_request_id == "ref"
    assert plan.target_len == alignment.target_len
    assert plan.exact_segments == [(0, 0, 4)]
    assert plan.semantic_segments == [(5, 5, 1, 0.8)]
    assert plan.recompute_indices == [4, 6]
    assert plan.reorder_index == [0, 1, 2, 3, -1, 5, -1]
    assert plan.planner_reuse_ranges == [(0, 4), (5, 6)]
    assert plan.runtime_retrieve_ranges == [(0, 4)]
    assert plan.old_to_new_map == {0: 0, 1: 1, 2: 2, 3: 3, 5: 5}
    assert plan.to_request_configs()["lmcache.retrieve_ranges"] == [[0, 4]]


def test_execution_plan_from_legacy_reuse_plan():
    """Test that ReusePlan can be promoted without breaking executor callers."""
    legacy = ReusePlan(
        request_id="req",
        ref_request_id="ref",
        old_to_new_map={0: 0, 1: 1, 4: 3},
        reuse_mask=[True, True, False, True],
        recompute_mask=[False, False, True, False],
    )

    plan = ReuseExecutionPlan.from_reuse_plan(legacy)

    assert plan.target_length == 4
    assert plan.reused_target_indices() == [0, 1, 3]
    assert plan.recomputed_target_indices() == [2]
    assert plan.reorder_index == [0, 1, -1, 4]
