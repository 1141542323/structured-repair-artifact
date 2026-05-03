# SPDX-License-Identifier: Apache-2.0

from ..runtime.selective_prefill_planner import (
    SelectivePrefillPlanner,
    SelectivePrefillPlannerConfig,
)
from ..selective_prefill_client import build_request_ready_kv_transfer_params


def test_planner_builds_request_ready_single_cut_config() -> None:
    planner = SelectivePrefillPlanner(
        SelectivePrefillPlannerConfig(tokenizer_name_or_path=None)
    )
    reference_prompt = "alpha beta gamma delta epsilon zeta eta theta."
    target_prompt = "alpha beta changed delta epsilon shifted eta theta."

    plan = planner.plan(
        reference_prompt=reference_prompt,
        target_prompt=target_prompt,
    )

    assert plan.covered_prefix_tokens > 0
    assert plan.fallback_reason is None
    assert len(plan.reusable_spans) >= 2
    assert len(plan.recompute_spans) >= 2
    assert len(plan.request_ready_config["lmcache.retrieve_ranges"]) >= 2
    assert plan.multi_span_runtime_enabled
    assert plan.effective_runtime_retrieve_ranges == plan.reusable_spans
    assert plan.multi_span_recompute_enabled
    assert plan.effective_runtime_recompute_ranges == plan.recompute_spans
    assert plan.request_ready_config["lmcache.planner_retrieve_ranges"]
    assert plan.request_ready_config["lmcache.covered_prefix_tokens"] == (
        plan.covered_prefix_tokens
    )
    assert plan.request_ready_config["lmcache.missing_from_token"] == (
        plan.covered_prefix_tokens
    )
    assert plan.request_ready_config["lmcache.loaded_block_ids"] == []
    assert plan.request_ready_config["lmcache.multi_span_plan"]["reusable_spans"]
    assert plan.request_ready_config["lmcache.multi_span_runtime_enabled"]
    assert plan.request_ready_config["lmcache.effective_runtime_recompute_ranges"]
    assert plan.request_ready_config["lmcache.multi_span_recompute_enabled"]
    assert plan.single_cut_fallback_plan["lmcache.retrieve_ranges"] == [
        [0, plan.covered_prefix_tokens]
    ]


def test_client_builds_request_ready_params_without_manual_covered_tokens() -> None:
    params = build_request_ready_kv_transfer_params(
        reference_prompt="shared alpha beta gamma. Reference suffix.",
        target_prompt="shared alpha beta shifted. Target suffix.",
        tokenizer_name_or_path=None,
    )

    assert params["lmcache.covered_prefix_tokens"] > 0
    assert params["lmcache.retrieve_ranges"] == [
        [0, params["lmcache.covered_prefix_tokens"]]
    ]
    assert params["lmcache.fallback_reason"] is None

    multi_span_params = build_request_ready_kv_transfer_params(
        reference_prompt="alpha beta gamma delta epsilon.",
        target_prompt="alpha beta changed delta shifted.",
        tokenizer_name_or_path=None,
        use_multi_span=True,
    )
    assert "lmcache.multi_span_plan" in multi_span_params
    assert len(multi_span_params["lmcache.retrieve_ranges"]) >= 2
    assert multi_span_params["lmcache.effective_runtime_recompute_ranges"]


def test_planner_preserves_semantic_matches_as_non_runtime_spans() -> None:
    planner = SelectivePrefillPlanner(
        SelectivePrefillPlannerConfig(tokenizer_name_or_path=None)
    )

    plan = planner.plan(
        reference_prompt="alpha cache reuse prefix remains stable.",
        target_prompt="alpha cached reuse prefix remains stable.",
    )

    assert plan.metadata["semantic_candidate_count"] > 0
    assert plan.request_ready_config["lmcache.covered_prefix_tokens"] == (
        plan.covered_prefix_tokens
    )
    assert plan.request_ready_config["lmcache.reusable_spans"]
    assert plan.single_cut_fallback_plan["lmcache.retrieve_ranges"] == (
        [[0, plan.covered_prefix_tokens]] if plan.covered_prefix_tokens > 0 else []
    )
