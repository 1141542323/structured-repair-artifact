# SPDX-License-Identifier: Apache-2.0

from ..selective_prefill_client import (
    build_kv_transfer_params,
    parse_selective_prefill_records,
    select_primary_prefill_records,
)


def test_build_kv_transfer_params_includes_prefix_state() -> None:
    params = build_kv_transfer_params(128)

    assert params == {
        "lmcache.retrieve_ranges": [[0, 128]],
        "lmcache.planner_retrieve_ranges": [[0, 128]],
        "lmcache.covered_prefix_tokens": 128,
        "lmcache.missing_from_token": 128,
        "lmcache.fallback_reason": None,
        "lmcache.loaded_block_ids": [],
    }


def test_parse_selective_prefill_records_extracts_latest_state() -> None:
    log_text = (
        "[req_id=req-1] External selective prefill: total_prompt_tokens=256, "
        "covered_prefix_tokens=128, actual_prefill_tokens=128, "
        "fallback_reason=None, loaded_block_ids=[]\n"
    )

    records = parse_selective_prefill_records(log_text)

    assert len(records) == 1
    assert records[0].req_id == "req-1"
    assert records[0].total_prompt_tokens == 256
    assert records[0].covered_prefix_tokens == 128
    assert records[0].actual_prefill_tokens == 128
    assert records[0].fallback_reason == "None"
    assert records[0].reduction_ok
    assert records[0].entered_selective_prefill


def test_select_primary_prefill_records_keeps_first_valid_record_per_request() -> None:
    log_text = (
        "[req_id=req-1] External selective prefill: total_prompt_tokens=1792, "
        "covered_prefix_tokens=128, actual_prefill_tokens=1664, "
        "fallback_reason=None, loaded_block_ids=[]\n"
        "[req_id=req-1] External selective prefill: total_prompt_tokens=1792, "
        "covered_prefix_tokens=128, actual_prefill_tokens=99, "
        "fallback_reason=None, loaded_block_ids=[]\n"
        "[req_id=req-1] External selective prefill: total_prompt_tokens=1792, "
        "covered_prefix_tokens=128, actual_prefill_tokens=0, "
        "fallback_reason=None, loaded_block_ids=[]\n"
        "[req_id=req-2] External selective prefill: total_prompt_tokens=2048, "
        "covered_prefix_tokens=256, actual_prefill_tokens=1792, "
        "fallback_reason=None, loaded_block_ids=[]\n"
    )

    records = parse_selective_prefill_records(log_text)
    primary_records = select_primary_prefill_records(records)

    assert len(records) == 4
    assert len(primary_records) == 2
    assert primary_records[0].req_id == "req-1"
    assert primary_records[0].actual_prefill_tokens == 1664
    assert primary_records[1].req_id == "req-2"
    assert primary_records[1].actual_prefill_tokens == 1792
    assert records[2].is_zero_prefill_followup
