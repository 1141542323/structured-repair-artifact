# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

"""Run a service-level baseline vs selective prefill sparse-reuse experiment."""

# Standard
import argparse
from collections import Counter
import json
import re
import shutil
import statistics
import time
from urllib.parse import urlparse
from pathlib import Path
from typing import Any, Optional

# Local
from selective_prefill_client import (
    RequestMetrics,
    SelectivePrefillExecutionPlanRecord,
    SelectivePrefillServerProfileRecord,
    SelectivePrefillShortCircuitRecord,
    SelectivePrefillWrapperNoiseRecord,
    parse_selective_execution_plan_records,
    parse_selective_prefill_records,
    parse_selective_server_profile_records,
    parse_selective_short_circuit_records,
    parse_selective_wrapper_noise_records,
    plan_selective_prefill_request,
    read_new_log_text,
    select_primary_prefill_records,
    stream_completion,
)


DEFAULT_INPUT = (
    Path(__file__).resolve().parent
    / "data"
    / "benchmark"
    / "selective_prefill_sparse_reuse_200.jsonl"
)
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent / "outputs" / "sparse_reuse_baseline_vs_selective"
)
DEFAULT_DELTA_CHECKPOINT = (
    Path(__file__).resolve().parent
    / "outputs"
    / "delta_strict_eval"
    / "train_lexical_template"
    / "structured_delta_checkpoint.pt"
)

STRUCTURED_ANSWER_RE = re.compile(
    r"route\s*=\s*[^;\n]+;\s*"
    r"priority\s*=\s*[^;\n]+;\s*"
    r"owner\s*=\s*[^;\n]+;\s*"
    r"limit\s*=\s*[-+]?\d[\d,]*(?:\.\d+)?%",
    re.IGNORECASE,
)


def _mean(values: list[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _median(values: list[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return float(statistics.median(vals))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def _write_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def _records_by_cluster(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    clusters: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        cluster_id = int(row.get("metadata", {}).get("cluster_id", 0))
        clusters.setdefault(cluster_id, []).append(row)
    return [clusters[key] for key in sorted(clusters)]


def _validate_local_base_url(base_url: str) -> None:
    """Reject non-local service URLs before sending experiment requests."""

    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or host not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise ValueError(
            "Refusing non-local base-url for this local full200 run: "
            f"{base_url!r}. Use http://127.0.0.1:<port> or localhost."
        )


def _correctness_prompt(prompt: str, args: argparse.Namespace) -> str:
    """Build the request prompt used by paired correctness evaluation."""

    if not args.structured_output_prompt:
        return prompt
    suffix = (
        "\n\nCorrectness output rule:\n"
        "Return exactly one line.\n"
        "Do not add reasoning, notes, markdown, bullets, or repeated prompt text.\n"
        "Do not copy angle-bracket placeholders from the question.\n"
        "Use four key=value pairs in this exact key order: route, priority, owner, limit.\n"
        "Separate pairs with semicolons, not commas.\n"
        "Use the values stated in the packet.\n"
        "Answer:"
    )
    return prompt.rstrip() + suffix


def _correctness_extra_body(
    args: argparse.Namespace,
    *,
    kv_transfer_params: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Build shared completion controls for correctness evaluation."""

    extra_body: dict[str, Any] = {}
    if args.completion_stop:
        extra_body["stop"] = [
            bytes(stop, "utf-8").decode("unicode_escape")
            for stop in args.completion_stop
        ]
    if kv_transfer_params is not None:
        extra_body["kv_transfer_params"] = kv_transfer_params
    return extra_body or None


def _delta_shadow_enabled(args: argparse.Namespace) -> bool:
    """Return whether paired correctness should run online delta postprocess."""

    return bool(
        getattr(args, "online_delta", False)
        or args.delta_shadow_eval
        or args.paired_correctness_eval_with_delta
    )


def _load_delta_shadow_runner(args: argparse.Namespace) -> Optional[Any]:
    """Load the optional local delta inference helper once per run."""

    if not _delta_shadow_enabled(args):
        return None
    if not args.delta_checkpoint.exists():
        raise FileNotFoundError(f"Delta checkpoint not found: {args.delta_checkpoint}")
    from delta_model_infer import DeltaModelInference

    return DeltaModelInference.from_checkpoint(
        args.delta_checkpoint,
        device=args.delta_device,
        threshold=args.delta_threshold,
    )


def _delta_repair_type(selective_correct: bool, delta_correct: bool) -> str:
    """Classify how delta changed selective correctness."""

    if (not selective_correct) and delta_correct:
        return "repaired"
    if selective_correct and not delta_correct:
        return "overcorrection"
    if selective_correct and delta_correct:
        return "unchanged_correct"
    return "unchanged_wrong"


def _coupled_field_pattern_from_traps(trap_names: list[str]) -> str:
    """Map trap names to the primary coupled-field pattern for reporting."""

    trap_set = {str(name) for name in trap_names}
    if "coupled_route_owner_trap" in trap_set:
        return "route_owner"
    if "coupled_priority_limit_trap" in trap_set:
        return "priority_limit"
    if "coupled_route_limit_trap" in trap_set:
        return "route_limit"
    if "coupled_route_priority_trap" in trap_set:
        return "route_priority"
    if "owner_status" in trap_set:
        return "owner_status"
    if "coupled_owner_priority_trap" in trap_set:
        return "owner_priority"
    return "none"


def _changed_structured_fields(
    before_text: Optional[str],
    after_text: Optional[str],
) -> list[str]:
    """Return structured fields whose values changed after delta postprocess."""

    before_fields = _parse_structured_answer(_extract_structured_answer(before_text))
    after_fields = _parse_structured_answer(_extract_structured_answer(after_text))
    return sorted(
        field
        for field in {"route", "priority", "owner", "limit"}
        if before_fields.get(field) != after_fields.get(field)
    )


def _update_delta_trap_stats(
    stats: dict[str, Counter[str]],
    trap_names: list[str],
    *,
    baseline_correct: bool,
    selective_correct: bool,
    delta_correct: bool,
    delta_status: dict[str, Any],
) -> None:
    names = trap_names or ["no_trap"]
    for trap in names:
        counter = stats.setdefault(str(trap), Counter())
        counter["num_pairs"] += 1
        counter["baseline_correct"] += int(baseline_correct)
        counter["selective_correct"] += int(selective_correct)
        counter["delta_correct"] += int(delta_correct)
        counter["delta_repaired"] += int((not selective_correct) and delta_correct)
        counter["delta_broken"] += int(selective_correct and (not delta_correct))
        counter["delta_malformed"] += int(bool(delta_status["malformed_output"]))
        counter["delta_truncated"] += int(bool(delta_status["truncated_output"]))


def _format_delta_trap_stats(
    stats: dict[str, Counter[str]],
) -> dict[str, dict[str, Any]]:
    return {
        trap: {
            "num_pairs": counter["num_pairs"],
            "baseline_accuracy": _ratio(
                counter["baseline_correct"],
                counter["num_pairs"],
            ),
            "selective_accuracy": _ratio(
                counter["selective_correct"],
                counter["num_pairs"],
            ),
            "selective_plus_delta_accuracy": _ratio(
                counter["delta_correct"],
                counter["num_pairs"],
            ),
            "selective_to_delta_repaired": counter["delta_repaired"],
            "selective_to_delta_broken": counter["delta_broken"],
            "delta_malformed_count": counter["delta_malformed"],
            "delta_truncated_count": counter["delta_truncated"],
        }
        for trap, counter in sorted(stats.items())
    }


def _update_delta_coupled_pattern_stats(
    stats: dict[str, Counter[str]],
    *,
    coupled_field_pattern: str,
    baseline_correct: bool,
    selective_correct: bool,
    delta_correct: bool,
    delta_applied: bool,
    delta_fallback: bool,
) -> None:
    counter = stats.setdefault(str(coupled_field_pattern or "none"), Counter())
    counter["num_pairs"] += 1
    counter["baseline_correct"] += int(baseline_correct)
    counter["selective_correct"] += int(selective_correct)
    counter["delta_correct"] += int(delta_correct)
    counter["delta_repaired"] += int((not selective_correct) and delta_correct)
    counter["delta_broken"] += int(selective_correct and (not delta_correct))
    counter["delta_applied"] += int(delta_applied)
    counter["delta_fallback"] += int(delta_fallback)


def _format_delta_coupled_pattern_stats(
    stats: dict[str, Counter[str]],
) -> dict[str, dict[str, Any]]:
    return {
        pattern: {
            "num_pairs": counter["num_pairs"],
            "baseline_accuracy": _ratio(counter["baseline_correct"], counter["num_pairs"]),
            "selective_accuracy": _ratio(counter["selective_correct"], counter["num_pairs"]),
            "selective_plus_delta_accuracy": _ratio(counter["delta_correct"], counter["num_pairs"]),
            "selective_to_delta_repaired": counter["delta_repaired"],
            "selective_to_delta_broken": counter["delta_broken"],
            "delta_apply_count": counter["delta_applied"],
            "delta_fallback_count": counter["delta_fallback"],
        }
        for pattern, counter in sorted(stats.items())
    }


def _run_online_correctness_preflight(
    args: argparse.Namespace,
    *,
    http_debug_path: Path,
) -> dict[str, Any]:
    """Run one lightweight completion request before paired online eval."""

    started = time.perf_counter()
    try:
        metrics = stream_completion(
            base_url=args.base_url,
            model=args.model,
            prompt="Return exactly: ok",
            max_tokens=1,
            temperature=0.0,
            timeout_s=min(float(args.timeout_s), 30.0),
            request_endpoint=args.request_endpoint,
            http_debug_path=http_debug_path,
            request_context={
                "request_type": "preflight",
                "mode": "preflight",
                "request_id": "preflight",
                "cluster_id": None,
                "variant_id": None,
                "target_id": None,
            },
        )
    except Exception as exc:
        return {
            "ok": False,
            "endpoint": args.request_endpoint,
            "base_url": args.base_url,
            "error": repr(exc),
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "http_debug_path": str(http_debug_path),
        }
    return {
        "ok": True,
        "endpoint": args.request_endpoint,
        "base_url": args.base_url,
        "ttft_ms": metrics.ttft_ms,
        "total_ms": metrics.total_ms,
        "finish_reason": metrics.finish_reason,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        "http_debug_path": str(http_debug_path),
    }


def _request_metric_fields(metrics: RequestMetrics) -> dict[str, Any]:
    return {
        "ttft_ms": metrics.ttft_ms,
        "total_ms": metrics.total_ms,
        "output_text": metrics.text,
        "finish_reason": metrics.finish_reason,
        "response_open_ms": metrics.response_open_ms,
        "first_stream_event_ms": metrics.first_stream_event_ms,
        "post_headers_to_first_token_ms": metrics.post_headers_to_first_token_ms,
        "request_wall_start_s": metrics.request_wall_start_s,
        "response_open_wall_s": metrics.response_open_wall_s,
        "first_token_wall_s": metrics.first_token_wall_s,
    }


def _matching_execution_plans(
    records: list[SelectivePrefillExecutionPlanRecord],
    req_id: Optional[str],
) -> list[SelectivePrefillExecutionPlanRecord]:
    if req_id is None:
        return records
    return [record for record in records if record.req_id == req_id]


def _matching_server_profiles(
    records: list[SelectivePrefillServerProfileRecord],
    req_id: Optional[str],
) -> list[SelectivePrefillServerProfileRecord]:
    if req_id is None:
        return records
    return [record for record in records if req_id in record.req_ids]


def _normalize_number_token(value: str) -> str:
    number = value.replace(",", "")
    try:
        parsed = float(number)
    except ValueError:
        return value
    if parsed.is_integer():
        return str(int(parsed))
    return ("%f" % parsed).rstrip("0").rstrip(".")


def _normalize_answer(text: Optional[str]) -> str:
    if text is None:
        return ""
    normalized = text.strip().lower()
    normalized = normalized.replace("`", "")
    normalized = re.sub(
        r"[-+]?\d[\d,]*(?:\.\d+)?",
        lambda match: _normalize_number_token(match.group(0)),
        normalized,
    )
    normalized = re.sub(r"\s*([=;:,])\s*", r"\1", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip(" .\n\t")


def _extract_structured_answer(text: Optional[str]) -> Optional[str]:
    """Extract the last well-formed one-line answer from a completion."""

    if text is None:
        return None
    matches = STRUCTURED_ANSWER_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def _numeric_answer(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if len(matches) != 1:
        return None
    return _normalize_number_token(matches[0])


def _is_correct_answer(text: Optional[str], gold: Optional[str]) -> bool:
    if gold is None:
        return False
    extracted = _extract_structured_answer(text)
    if extracted is not None and _normalize_answer(extracted) == _normalize_answer(gold):
        return True
    if _normalize_answer(text) == _normalize_answer(gold):
        return True
    text_number = _numeric_answer(text)
    gold_number = _numeric_answer(gold)
    return text_number is not None and text_number == gold_number


def _is_malformed_output(text: Optional[str], gold: Optional[str]) -> bool:
    if text is None or not text.strip():
        return True
    if gold and all(field in gold for field in ("route=", "priority=", "owner=", "limit=")):
        if _extract_structured_answer(text) is not None:
            return False
        normalized = _normalize_answer(text)
        return not all(
            field in normalized for field in ("route=", "priority=", "owner=", "limit=")
        )
    return False


def _parse_structured_answer(text: Optional[str]) -> dict[str, str]:
    if text is None:
        return {}
    result: dict[str, str] = {}
    for part in text.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip().lower()
        value = _normalize_answer(value)
        if key:
            result[key] = value
    return result


def _field_coverage(text: Optional[str], gold: Optional[str]) -> tuple[int, int]:
    gold_fields = _parse_structured_answer(gold)
    if not gold_fields:
        return 0, 0
    normalized_text = _normalize_answer(text)
    extracted = _extract_structured_answer(text)
    if extracted is not None:
        normalized_text = _normalize_answer(extracted)
    matched = 0
    for key, value in gold_fields.items():
        normalized_pair = _normalize_answer(f"{key}={value}")
        if normalized_pair in normalized_text or value in normalized_text:
            matched += 1
    return matched, len(gold_fields)


def _wrong_structured_fields(text: Optional[str], gold: Optional[str]) -> list[str]:
    gold_fields = _parse_structured_answer(gold)
    extracted = _extract_structured_answer(text)
    if not gold_fields or extracted is None:
        return []
    actual_fields = _parse_structured_answer(extracted)
    return [
        key
        for key, value in gold_fields.items()
        if actual_fields.get(key) != value
    ]


def _output_status(metrics: RequestMetrics, gold: Optional[str]) -> dict[str, Any]:
    extracted_answer = _extract_structured_answer(metrics.text)
    field_match_count, field_total_count = _field_coverage(metrics.text, gold)
    wrong_fields = _wrong_structured_fields(metrics.text, gold)
    return {
        "output_text": metrics.text,
        "normalized_output": _normalize_answer(metrics.text),
        "extracted_answer": extracted_answer,
        "normalized_extracted_answer": _normalize_answer(extracted_answer),
        "gold_answer": gold,
        "normalized_gold": _normalize_answer(gold),
        "finish_reason": metrics.finish_reason,
        "empty_output": not bool(metrics.text.strip()),
        "truncated_output": metrics.finish_reason == "length",
        "malformed_output": _is_malformed_output(metrics.text, gold),
        "correct": _is_correct_answer(metrics.text, gold),
        "field_match_count": field_match_count,
        "field_total_count": field_total_count,
        "all_fields_present": (
            field_total_count > 0 and field_match_count == field_total_count
        ),
        "wrong_fields": wrong_fields,
    }


def _update_mode_stats(
    stats: dict[str, Counter[str]],
    mode: str,
    status: dict[str, Any],
) -> None:
    counter = stats.setdefault(mode, Counter())
    counter["num_samples"] += 1
    counter["correct"] += int(bool(status["correct"]))
    counter["all_fields_present"] += int(bool(status["all_fields_present"]))
    counter["empty_output"] += int(bool(status["empty_output"]))
    counter["malformed_output"] += int(bool(status["malformed_output"]))
    counter["truncated_output"] += int(bool(status["truncated_output"]))
    counter["abnormal_finish_reason"] += int(
        status.get("finish_reason")
        not in {None, "stop", "delta_postprocess", "delta_fallback"}
    )


def _update_field_stats(
    stats: dict[str, dict[str, Counter[str]]],
    mode: str,
    status: dict[str, Any],
    gold: Optional[str],
) -> None:
    gold_fields = _parse_structured_answer(gold)
    extracted = _extract_structured_answer(status.get("output_text"))
    actual_fields = _parse_structured_answer(extracted)
    mode_stats = stats.setdefault(mode, {})
    for field, gold_value in gold_fields.items():
        counter = mode_stats.setdefault(field, Counter())
        counter["num_samples"] += 1
        counter["correct"] += int(actual_fields.get(field) == gold_value)
        counter["present"] += int(field in actual_fields)


def _update_trap_stats(
    stats: dict[str, Counter[str]],
    trap_names: list[str],
    *,
    baseline_correct: bool,
    selective_correct: bool,
    baseline_status: dict[str, Any],
    selective_status: dict[str, Any],
    disagreement: Optional[str],
) -> None:
    names = trap_names or ["no_trap"]
    for trap in names:
        counter = stats.setdefault(str(trap), Counter())
        counter["num_pairs"] += 1
        counter["baseline_correct"] += int(baseline_correct)
        counter["selective_correct"] += int(selective_correct)
        counter["baseline_correct_selective_wrong"] += int(
            baseline_correct and not selective_correct
        )
        counter["selective_correct_baseline_wrong"] += int(
            selective_correct and not baseline_correct
        )
        counter["baseline_malformed"] += int(bool(baseline_status["malformed_output"]))
        counter["selective_malformed"] += int(bool(selective_status["malformed_output"]))
        counter["baseline_truncated"] += int(bool(baseline_status["truncated_output"]))
        counter["selective_truncated"] += int(bool(selective_status["truncated_output"]))
        if disagreement:
            counter[f"disagreement:{disagreement}"] += 1


def _format_mode_stats(stats: dict[str, Counter[str]]) -> dict[str, dict[str, Any]]:
    return {
        mode: {
            "num_samples": counter["num_samples"],
            "accuracy": _ratio(counter["correct"], counter["num_samples"]),
            "field_coverage_accuracy": _ratio(
                counter["all_fields_present"],
                counter["num_samples"],
            ),
            "empty_output_count": counter["empty_output"],
            "malformed_output_count": counter["malformed_output"],
            "truncated_output_count": counter["truncated_output"],
            "abnormal_finish_reason_count": counter["abnormal_finish_reason"],
        }
        for mode, counter in sorted(stats.items())
    }


def _format_field_stats(
    stats: dict[str, dict[str, Counter[str]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    return {
        mode: {
            field: {
                "num_samples": counter["num_samples"],
                "accuracy": _ratio(counter["correct"], counter["num_samples"]),
                "presence_rate": _ratio(counter["present"], counter["num_samples"]),
            }
            for field, counter in sorted(field_stats.items())
        }
        for mode, field_stats in sorted(stats.items())
    }


def _format_trap_stats(stats: dict[str, Counter[str]]) -> dict[str, dict[str, Any]]:
    formatted: dict[str, dict[str, Any]] = {}
    for trap, counter in sorted(stats.items()):
        row: dict[str, Any] = {
            "num_pairs": counter["num_pairs"],
            "baseline_accuracy": _ratio(
                counter["baseline_correct"],
                counter["num_pairs"],
            ),
            "selective_accuracy": _ratio(
                counter["selective_correct"],
                counter["num_pairs"],
            ),
            "baseline_correct_selective_wrong": counter[
                "baseline_correct_selective_wrong"
            ],
            "selective_correct_baseline_wrong": counter[
                "selective_correct_baseline_wrong"
            ],
            "baseline_malformed_count": counter["baseline_malformed"],
            "selective_malformed_count": counter["selective_malformed"],
            "baseline_truncated_count": counter["baseline_truncated"],
            "selective_truncated_count": counter["selective_truncated"],
        }
        row["disagreement_type_counts"] = {
            key.removeprefix("disagreement:"): value
            for key, value in sorted(counter.items())
            if key.startswith("disagreement:")
        }
        formatted[trap] = row
    return formatted


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    if denominator == 0:
        return None
    return numerator / denominator


def _matching_short_circuits(
    records: list[SelectivePrefillShortCircuitRecord],
    req_id: Optional[str],
) -> list[SelectivePrefillShortCircuitRecord]:
    if req_id is None:
        return records
    return [record for record in records if req_id in record.req_ids]


def _matching_wrapper_noise(
    records: list[SelectivePrefillWrapperNoiseRecord],
    req_id: Optional[str],
) -> list[SelectivePrefillWrapperNoiseRecord]:
    if req_id is None:
        return records
    return [record for record in records if req_id in record.req_ids]


def _execution_plan_fields(
    record: Optional[SelectivePrefillExecutionPlanRecord],
) -> dict[str, Any]:
    if record is None:
        return {
            "execution_mode": None,
            "execution_windows_count": None,
            "batched_execution_windows_count": None,
            "execution_batching_mode": None,
            "execution_batch_count": None,
            "execution_batch_fused_token_overhead": None,
            "active_execution_windows_count": None,
            "bootstrap_compute_tokens": None,
            "recompute_prefill_tokens": None,
            "execution_plan_server_time_s": None,
            "execution_plan_log_count": 0,
            "followup_iterations_collapsed": None,
            "zero_prefill_short_circuit_count": None,
            "state_only_followup_collapsed": None,
            "scheduler_advance_collapsed_tokens": None,
            "bootstrap_followup_collapsed": None,
            "final_followup_iterations": None,
            "bootstrap_execution_count": 0,
            "real_execution_window_count": 0,
            "non_execution_wrapper_entries": 0,
            "total_recompute_prefill_tokens": 0,
            "total_bootstrap_compute_tokens": 0,
            "total_execution_compute_tokens": 0,
        }
    return {
        "execution_mode": record.execution_mode,
        "execution_windows_count": record.execution_windows_count,
        "batched_execution_windows_count": record.batched_execution_windows_count,
        "execution_batching_mode": record.execution_batching_mode,
        "execution_batch_count": record.execution_batch_count,
        "execution_batch_fused_token_overhead": (
            record.execution_batch_fused_token_overhead
        ),
        "active_execution_windows_count": record.active_execution_windows_count,
        "bootstrap_compute_tokens": record.bootstrap_compute_tokens,
        "recompute_prefill_tokens": record.recompute_prefill_tokens,
        "execution_plan_server_time_s": record.server_time_s,
        "execution_plan_log_count": None,
        "execution_fallback_reason": record.execution_fallback_reason,
        "bootstrap_only_flush": record.bootstrap_only_flush,
        "active_decode_bootstrap_window": record.active_decode_bootstrap_window,
        "followup_iterations_collapsed": record.followup_iterations_collapsed,
        "zero_prefill_short_circuit_count": (
            record.zero_prefill_short_circuit_count
        ),
        "state_only_followup_collapsed": False,
        "scheduler_advance_collapsed_tokens": (
            record.scheduler_advance_collapsed_tokens
        ),
        "bootstrap_followup_collapsed": record.bootstrap_followup_collapsed,
        "final_followup_iterations": 0,
        "bootstrap_execution_count": 0,
        "real_execution_window_count": 0,
        "non_execution_wrapper_entries": 0,
        "total_recompute_prefill_tokens": record.recompute_prefill_tokens,
        "total_bootstrap_compute_tokens": record.bootstrap_compute_tokens,
        "total_execution_compute_tokens": (
            record.recompute_prefill_tokens + record.bootstrap_compute_tokens
        ),
    }


def _short_circuit_fields(
    records: list[SelectivePrefillShortCircuitRecord],
) -> dict[str, Any]:
    if not records:
        return {
            "zero_prefill_short_circuit_count": 0,
            "state_only_followup_collapsed": False,
            "scheduler_advance_collapsed_tokens": 0,
            "bootstrap_followup_collapsed": False,
            "final_followup_iterations": 0,
        }
    return {
        "zero_prefill_short_circuit_count": sum(
            record.zero_prefill_short_circuit_count for record in records
        ),
        "state_only_followup_collapsed": any(
            record.state_only_followup_collapsed for record in records
        ),
        "scheduler_advance_collapsed_tokens": sum(
            record.scheduler_advance_collapsed_tokens for record in records
        ),
        "bootstrap_followup_collapsed": any(
            record.bootstrap_followup_collapsed for record in records
        ),
        "final_followup_iterations": sum(
            record.final_followup_iterations for record in records
        ),
    }


def _wrapper_noise_fields(
    records: list[SelectivePrefillWrapperNoiseRecord],
) -> dict[str, Any]:
    if not records:
        return {
            "metadata_less_wrapper_entries": 0,
            "skipped_wrapper_noise_count": 0,
            "skipped_profile_noise_count": 0,
            "non_execution_wrapper_entries": 0,
        }
    return {
        "metadata_less_wrapper_entries": sum(
            record.metadata_less_wrapper_entries for record in records
        ),
        "skipped_wrapper_noise_count": sum(
            record.skipped_wrapper_noise_count for record in records
        ),
        "skipped_profile_noise_count": sum(
            record.skipped_profile_noise_count for record in records
        ),
        "non_execution_wrapper_entries": sum(
            record.non_execution_wrapper_entries for record in records
        ),
    }


def _server_profile_fields(
    record: Optional[SelectivePrefillServerProfileRecord],
) -> dict[str, Any]:
    if record is None:
        return {
            "adapter_metadata_ms": None,
            "attach_metadata_ms": None,
            "selective_cut_ms": None,
            "wrapper_total_ms": None,
            "server_profile_time_s": None,
            "server_profile_log_count": 0,
        }
    return {
        "adapter_metadata_ms": record.build_connector_meta_ms,
        "attach_metadata_ms": record.attach_metadata_ms,
        "selective_cut_ms": record.selective_cut_ms,
        "wrapper_total_ms": record.wrapper_total_ms,
        "server_profile_time_s": record.server_time_s,
        "server_profile_log_count": None,
    }


def _client_to_server_ms(
    metrics: RequestMetrics,
    server_time_s: Optional[float],
) -> Optional[float]:
    if metrics.request_wall_start_s is None or server_time_s is None:
        return None
    return (server_time_s - metrics.request_wall_start_s) * 1000.0


def _execution_plan_aggregate_fields(
    records: list[SelectivePrefillExecutionPlanRecord],
) -> dict[str, int]:
    bootstrap_execution_count = 0
    real_execution_window_count = 0
    non_execution_wrapper_entries = 0
    total_recompute_prefill_tokens = 0
    total_bootstrap_compute_tokens = 0
    for record in records:
        is_bootstrap = (
            record.bootstrap_compute_tokens > 0
            or record.active_decode_bootstrap_window is not None
        )
        is_real_execution = (
            record.recompute_prefill_tokens > 0
            or record.active_execution_window is not None
        )
        if is_bootstrap:
            bootstrap_execution_count += 1
        if is_real_execution:
            real_execution_window_count += 1
        if not is_bootstrap and not is_real_execution:
            non_execution_wrapper_entries += 1
        total_recompute_prefill_tokens += record.recompute_prefill_tokens
        total_bootstrap_compute_tokens += record.bootstrap_compute_tokens
    return {
        "bootstrap_execution_count": bootstrap_execution_count,
        "real_execution_window_count": real_execution_window_count,
        "non_execution_wrapper_entries": non_execution_wrapper_entries,
        "total_recompute_prefill_tokens": total_recompute_prefill_tokens,
        "total_bootstrap_compute_tokens": total_bootstrap_compute_tokens,
        "total_execution_compute_tokens": (
            total_recompute_prefill_tokens + total_bootstrap_compute_tokens
        ),
    }


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    """Run baseline-only clusters and selective-only clusters.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Summary dictionary written to ``summary.json``.
    """

    rows = _load_jsonl(args.input)
    clusters = _records_by_cluster(rows)
    if args.max_clusters is not None:
        clusters = clusters[: max(0, args.max_clusters)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    summary_path = args.output_dir / "summary.json"
    log_path = Path(args.server_log) if args.server_log else None
    log_offset = log_path.stat().st_size if log_path and log_path.exists() else 0

    baseline_ttft: list[Optional[float]] = []
    baseline_total: list[Optional[float]] = []
    baseline_response_open_ms_values: list[Optional[float]] = []
    baseline_post_headers_to_first_token_ms_values: list[Optional[float]] = []
    selective_ttft: list[Optional[float]] = []
    selective_total: list[Optional[float]] = []
    reference_ttft: list[Optional[float]] = []
    planner_ms_values: list[Optional[float]] = []
    request_config_build_ms_values: list[Optional[float]] = []
    response_open_ms_values: list[Optional[float]] = []
    first_stream_event_ms_values: list[Optional[float]] = []
    post_headers_to_first_token_ms_values: list[Optional[float]] = []
    adapter_metadata_ms_values: list[Optional[float]] = []
    selective_cut_ms_values: list[Optional[float]] = []
    wrapper_total_ms_values: list[Optional[float]] = []
    client_to_execution_plan_ms_values: list[Optional[float]] = []
    execution_plan_log_count_values: list[Optional[float]] = []
    server_profile_log_count_values: list[Optional[float]] = []
    followup_iterations_collapsed_values: list[Optional[float]] = []
    zero_prefill_short_circuit_count_values: list[Optional[float]] = []
    state_only_followup_collapsed_values: list[Optional[float]] = []
    scheduler_advance_collapsed_tokens_values: list[Optional[float]] = []
    bootstrap_followup_collapsed_values: list[Optional[float]] = []
    final_followup_iterations_values: list[Optional[float]] = []
    metadata_less_wrapper_entries_values: list[Optional[float]] = []
    skipped_wrapper_noise_count_values: list[Optional[float]] = []
    skipped_profile_noise_count_values: list[Optional[float]] = []
    bootstrap_execution_count_values: list[Optional[float]] = []
    real_execution_window_count_values: list[Optional[float]] = []
    non_execution_wrapper_entries_values: list[Optional[float]] = []
    batched_execution_windows_count_values: list[Optional[float]] = []
    execution_batch_count_values: list[Optional[float]] = []
    execution_batch_fused_token_overhead_values: list[Optional[float]] = []
    total_recompute_prefill_tokens_values: list[Optional[float]] = []
    total_bootstrap_compute_tokens_values: list[Optional[float]] = []
    total_execution_compute_tokens_values: list[Optional[float]] = []
    log_read_ms_values: list[Optional[float]] = []
    log_parse_ms_values: list[Optional[float]] = []
    bootstrap_compute_tokens_values: list[Optional[float]] = []
    primary_records = []
    errors: list[dict[str, Any]] = []
    started = time.perf_counter()

    with records_path.open("w", encoding="utf-8") as fout:
        for cluster_index, cluster in enumerate(clusters):
            if not cluster:
                continue
            mode = "baseline" if cluster_index % 2 == 0 else "selective"
            reference = cluster[0]
            targets = cluster[1:]
            if args.targets_per_cluster is not None:
                targets = targets[: max(0, args.targets_per_cluster)]

            if mode == "selective":
                try:
                    metrics = stream_completion(
                        base_url=args.base_url,
                        model=args.model,
                        prompt=reference["prompt"],
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        timeout_s=args.timeout_s,
                    )
                    reference_ttft.append(metrics.ttft_ms)
                    reference_record = {
                        "request_id": reference["request_id"],
                        "mode": "reference",
                        "cluster_id": reference["metadata"]["cluster_id"],
                        "planner_ms": None,
                        "request_config_build_ms": None,
                        "adapter_metadata_ms": None,
                        "selective_cut_ms": None,
                        "wrapper_total_ms": None,
                        "execution_mode": None,
                        "execution_windows_count": None,
                        "active_execution_windows_count": None,
                        "bootstrap_compute_tokens": None,
                        "ok": True,
                    }
                    reference_record.update(_request_metric_fields(metrics))
                    _write_record(fout, reference_record)
                except Exception as exc:
                    error = {
                        "request_id": reference["request_id"],
                        "mode": "reference",
                        "cluster_id": reference["metadata"]["cluster_id"],
                        "error": repr(exc),
                        "ok": False,
                    }
                    errors.append(error)
                    _write_record(fout, error)
                    continue

            for target in targets:
                try:
                    if mode == "baseline":
                        metrics = stream_completion(
                            base_url=args.base_url,
                            model=args.model,
                            prompt=target["prompt"],
                            max_tokens=args.max_tokens,
                            temperature=args.temperature,
                            timeout_s=args.timeout_s,
                        )
                        baseline_ttft.append(metrics.ttft_ms)
                        baseline_total.append(metrics.total_ms)
                        baseline_response_open_ms_values.append(
                            metrics.response_open_ms
                        )
                        baseline_post_headers_to_first_token_ms_values.append(
                            metrics.post_headers_to_first_token_ms
                        )
                        record = {
                            "request_id": target["request_id"],
                            "mode": "baseline",
                            "cluster_id": target["metadata"]["cluster_id"],
                            "variant_id": target["metadata"]["variant_id"],
                            "planner_ms": None,
                            "request_config_build_ms": None,
                            "adapter_metadata_ms": None,
                            "selective_cut_ms": None,
                            "wrapper_total_ms": None,
                            "execution_mode": None,
                            "execution_windows_count": None,
                            "active_execution_windows_count": None,
                            "bootstrap_compute_tokens": None,
                            "ok": True,
                        }
                        record.update(_request_metric_fields(metrics))
                    else:
                        plan_start = time.perf_counter()
                        plan = plan_selective_prefill_request(
                            reference_prompt=reference["prompt"],
                            target_prompt=target["prompt"],
                            tokenizer_name_or_path=args.tokenizer,
                        )
                        planner_ms = (time.perf_counter() - plan_start) * 1000.0
                        request_config_start = time.perf_counter()
                        runtime_config = plan.request_ready_config
                        extra_body = {"kv_transfer_params": runtime_config}
                        request_config_build_ms = (
                            time.perf_counter() - request_config_start
                        ) * 1000.0
                        metrics = stream_completion(
                            base_url=args.base_url,
                            model=args.model,
                            prompt=target["prompt"],
                            max_tokens=args.max_tokens,
                            temperature=args.temperature,
                            extra_body=extra_body,
                            timeout_s=args.timeout_s,
                        )
                        selective_ttft.append(metrics.ttft_ms)
                        selective_total.append(metrics.total_ms)
                        planner_ms_values.append(planner_ms)
                        request_config_build_ms_values.append(
                            request_config_build_ms
                        )
                        response_open_ms_values.append(metrics.response_open_ms)
                        first_stream_event_ms_values.append(
                            metrics.first_stream_event_ms
                        )
                        post_headers_to_first_token_ms_values.append(
                            metrics.post_headers_to_first_token_ms
                        )
                        primary_record = None
                        execution_plan_record = None
                        server_profile_record = None
                        matched_execution_plans: list[
                            SelectivePrefillExecutionPlanRecord
                        ] = []
                        matched_server_profiles: list[
                            SelectivePrefillServerProfileRecord
                        ] = []
                        matched_short_circuits: list[
                            SelectivePrefillShortCircuitRecord
                        ] = []
                        log_read_ms = None
                        log_parse_ms = None
                        if log_path is not None:
                            log_read_start = time.perf_counter()
                            new_log, log_offset = read_new_log_text(
                                log_path,
                                log_offset,
                            )
                            log_read_ms = (
                                time.perf_counter() - log_read_start
                            ) * 1000.0
                            log_parse_start = time.perf_counter()
                            parsed = parse_selective_prefill_records(new_log)
                            execution_plans = parse_selective_execution_plan_records(
                                new_log
                            )
                            server_profiles = parse_selective_server_profile_records(
                                new_log
                            )
                            short_circuits = parse_selective_short_circuit_records(
                                new_log
                            )
                            wrapper_noise = parse_selective_wrapper_noise_records(
                                new_log
                            )
                            primary = select_primary_prefill_records(parsed)
                            primary_record = primary[-1] if primary else None
                            if primary_record is not None:
                                primary_records.append(primary_record)
                            req_id = primary_record.req_id if primary_record else None
                            matched_execution_plans = _matching_execution_plans(
                                execution_plans,
                                req_id,
                            )
                            matched_server_profiles = _matching_server_profiles(
                                server_profiles,
                                req_id,
                            )
                            matched_short_circuits = _matching_short_circuits(
                                short_circuits,
                                req_id,
                            )
                            matched_wrapper_noise = _matching_wrapper_noise(
                                wrapper_noise,
                                req_id,
                            )
                            execution_plan_record = (
                                matched_execution_plans[0]
                                if matched_execution_plans
                                else None
                            )
                            server_profile_record = (
                                matched_server_profiles[0]
                                if matched_server_profiles
                                else None
                            )
                            log_parse_ms = (
                                time.perf_counter() - log_parse_start
                            ) * 1000.0
                        execution_fields = _execution_plan_fields(
                            execution_plan_record
                        )
                        short_circuit_fields = _short_circuit_fields(
                            matched_short_circuits
                        )
                        for key, value in short_circuit_fields.items():
                            if isinstance(value, bool):
                                execution_fields[key] = bool(
                                    execution_fields.get(key)
                                ) or value
                            else:
                                execution_fields[key] = (
                                    execution_fields.get(key) or 0
                                ) + value
                        for key, value in _execution_plan_aggregate_fields(
                            matched_execution_plans
                        ).items():
                            execution_fields[key] = value
                        for key, value in _wrapper_noise_fields(
                            matched_wrapper_noise
                        ).items():
                            execution_fields[key] = (
                                execution_fields.get(key) or 0
                            ) + value
                        execution_fields["execution_plan_log_count"] = len(
                            matched_execution_plans
                        )
                        server_profile_fields = _server_profile_fields(
                            server_profile_record
                        )
                        server_profile_fields["server_profile_log_count"] = len(
                            matched_server_profiles
                        )
                        adapter_metadata_ms_values.append(
                            server_profile_fields["adapter_metadata_ms"]
                        )
                        selective_cut_ms_values.append(
                            server_profile_fields["selective_cut_ms"]
                        )
                        wrapper_total_ms_values.append(
                            server_profile_fields["wrapper_total_ms"]
                        )
                        bootstrap_compute_tokens_values.append(
                            execution_fields["bootstrap_compute_tokens"]
                        )
                        log_read_ms_values.append(log_read_ms)
                        log_parse_ms_values.append(log_parse_ms)
                        client_to_execution_plan_ms = _client_to_server_ms(
                            metrics,
                            execution_fields.get("execution_plan_server_time_s"),
                        )
                        client_to_execution_plan_ms_values.append(
                            client_to_execution_plan_ms
                        )
                        execution_plan_log_count_values.append(
                            float(execution_fields["execution_plan_log_count"])
                        )
                        server_profile_log_count_values.append(
                            float(server_profile_fields["server_profile_log_count"])
                        )
                        followup_iterations_collapsed_values.append(
                            execution_fields["followup_iterations_collapsed"]
                        )
                        zero_prefill_short_circuit_count_values.append(
                            execution_fields["zero_prefill_short_circuit_count"]
                        )
                        state_only_followup_collapsed_values.append(
                            float(bool(execution_fields["state_only_followup_collapsed"]))
                            if execution_fields["state_only_followup_collapsed"]
                            is not None
                            else None
                        )
                        scheduler_advance_collapsed_tokens_values.append(
                            execution_fields["scheduler_advance_collapsed_tokens"]
                        )
                        bootstrap_followup_collapsed_values.append(
                            float(bool(execution_fields["bootstrap_followup_collapsed"]))
                            if execution_fields["bootstrap_followup_collapsed"]
                            is not None
                            else None
                        )
                        final_followup_iterations_values.append(
                            execution_fields["final_followup_iterations"]
                        )
                        metadata_less_wrapper_entries_values.append(
                            execution_fields["metadata_less_wrapper_entries"]
                        )
                        skipped_wrapper_noise_count_values.append(
                            execution_fields["skipped_wrapper_noise_count"]
                        )
                        skipped_profile_noise_count_values.append(
                            execution_fields["skipped_profile_noise_count"]
                        )
                        bootstrap_execution_count_values.append(
                            execution_fields["bootstrap_execution_count"]
                        )
                        real_execution_window_count_values.append(
                            execution_fields["real_execution_window_count"]
                        )
                        non_execution_wrapper_entries_values.append(
                            execution_fields["non_execution_wrapper_entries"]
                        )
                        batched_execution_windows_count_values.append(
                            execution_fields["batched_execution_windows_count"]
                        )
                        execution_batch_count_values.append(
                            execution_fields["execution_batch_count"]
                        )
                        execution_batch_fused_token_overhead_values.append(
                            execution_fields["execution_batch_fused_token_overhead"]
                        )
                        total_recompute_prefill_tokens_values.append(
                            execution_fields["total_recompute_prefill_tokens"]
                        )
                        total_bootstrap_compute_tokens_values.append(
                            execution_fields["total_bootstrap_compute_tokens"]
                        )
                        total_execution_compute_tokens_values.append(
                            execution_fields["total_execution_compute_tokens"]
                        )
                        record = {
                            "request_id": target["request_id"],
                            "mode": "selective",
                            "cluster_id": target["metadata"]["cluster_id"],
                            "variant_id": target["metadata"]["variant_id"],
                            "planner_ms": planner_ms,
                            "request_config_build_ms": request_config_build_ms,
                            "reference_tokens": plan.reference_token_count,
                            "target_tokens": plan.target_token_count,
                            "covered_prefix_tokens": plan.covered_prefix_tokens,
                            "reusable_spans_count": len(plan.reusable_spans),
                            "recompute_spans_count": len(plan.recompute_spans),
                            "reusable_spans": plan.reusable_spans,
                            "recompute_spans": plan.recompute_spans,
                            "runtime_retrieve_ranges": plan.runtime_retrieve_ranges,
                            "fallback_reason": plan.fallback_reason,
                            "log_total_prompt_tokens": (
                                None
                                if primary_record is None
                                else primary_record.total_prompt_tokens
                            ),
                            "log_covered_prefix_tokens": (
                                None
                                if primary_record is None
                                else primary_record.covered_prefix_tokens
                            ),
                            "log_actual_prefill_tokens": (
                                None
                                if primary_record is None
                                else primary_record.actual_prefill_tokens
                            ),
                            "log_reduction_ok": (
                                None
                                if primary_record is None
                                else primary_record.reduction_ok
                            ),
                            "ok": True,
                            "log_read_ms": log_read_ms,
                            "log_parse_ms": log_parse_ms,
                            "client_to_execution_plan_ms": (
                                client_to_execution_plan_ms
                            ),
                        }
                        record.update(_request_metric_fields(metrics))
                        record.update(execution_fields)
                        record.update(server_profile_fields)
                    _write_record(fout, record)
                except Exception as exc:
                    error = {
                        "request_id": target["request_id"],
                        "mode": mode,
                        "cluster_id": target["metadata"]["cluster_id"],
                        "variant_id": target["metadata"]["variant_id"],
                        "error": repr(exc),
                        "ok": False,
                    }
                    errors.append(error)
                    _write_record(fout, error)

    summary: dict[str, Any] = {
        "input_path": str(args.input),
        "records_path": str(records_path),
        "num_clusters": len(clusters),
        "num_baseline_requests": len(baseline_ttft),
        "num_selective_requests": len(selective_ttft),
        "num_reference_requests": len(reference_ttft),
        "num_errors": len(errors),
        "elapsed_sec": time.perf_counter() - started,
        "avg_baseline_ttft_ms": _mean(baseline_ttft),
        "median_baseline_ttft_ms": _median(baseline_ttft),
        "avg_selective_ttft_ms": _mean(selective_ttft),
        "median_selective_ttft_ms": _median(selective_ttft),
        "avg_baseline_total_ms": _mean(baseline_total),
        "avg_selective_total_ms": _mean(selective_total),
        "avg_baseline_response_open_ms": _mean(
            baseline_response_open_ms_values
        ),
        "avg_baseline_post_headers_to_first_token_ms": _mean(
            baseline_post_headers_to_first_token_ms_values
        ),
        "avg_reference_ttft_ms": _mean(reference_ttft),
        "avg_planner_ms": _mean(planner_ms_values),
        "avg_request_config_build_ms": _mean(request_config_build_ms_values),
        "avg_response_open_ms": _mean(response_open_ms_values),
        "avg_first_stream_event_ms": _mean(first_stream_event_ms_values),
        "avg_post_headers_to_first_token_ms": _mean(
            post_headers_to_first_token_ms_values
        ),
        "avg_adapter_metadata_ms": _mean(adapter_metadata_ms_values),
        "avg_selective_cut_ms": _mean(selective_cut_ms_values),
        "avg_wrapper_total_ms": _mean(wrapper_total_ms_values),
        "avg_client_to_execution_plan_ms": _mean(
            client_to_execution_plan_ms_values
        ),
        "avg_execution_plan_log_count": _mean(execution_plan_log_count_values),
        "avg_server_profile_log_count": _mean(server_profile_log_count_values),
        "avg_followup_iterations_collapsed": _mean(
            followup_iterations_collapsed_values
        ),
        "avg_zero_prefill_short_circuit_count": _mean(
            zero_prefill_short_circuit_count_values
        ),
        "avg_state_only_followup_collapsed": _mean(
            state_only_followup_collapsed_values
        ),
        "avg_scheduler_advance_collapsed_tokens": _mean(
            scheduler_advance_collapsed_tokens_values
        ),
        "avg_bootstrap_followup_collapsed": _mean(
            bootstrap_followup_collapsed_values
        ),
        "avg_final_followup_iterations": _mean(final_followup_iterations_values),
        "avg_metadata_less_wrapper_entries": _mean(
            metadata_less_wrapper_entries_values
        ),
        "avg_skipped_wrapper_noise_count": _mean(
            skipped_wrapper_noise_count_values
        ),
        "avg_skipped_profile_noise_count": _mean(
            skipped_profile_noise_count_values
        ),
        "avg_bootstrap_execution_count": _mean(
            bootstrap_execution_count_values
        ),
        "avg_real_execution_window_count": _mean(
            real_execution_window_count_values
        ),
        "avg_non_execution_wrapper_entries": _mean(
            non_execution_wrapper_entries_values
        ),
        "avg_batched_execution_windows_count": _mean(
            batched_execution_windows_count_values
        ),
        "avg_execution_batch_count": _mean(execution_batch_count_values),
        "avg_execution_batch_fused_token_overhead": _mean(
            execution_batch_fused_token_overhead_values
        ),
        "avg_total_recompute_prefill_tokens": _mean(
            total_recompute_prefill_tokens_values
        ),
        "avg_total_bootstrap_compute_tokens": _mean(
            total_bootstrap_compute_tokens_values
        ),
        "avg_total_execution_compute_tokens": _mean(
            total_execution_compute_tokens_values
        ),
        "avg_log_read_ms": _mean(log_read_ms_values),
        "avg_log_parse_ms": _mean(log_parse_ms_values),
        "avg_bootstrap_compute_tokens": _mean(bootstrap_compute_tokens_values),
        "selective_primary_record_count": len(primary_records),
        "selective_primary_reduction_ok_count": sum(
            1 for record in primary_records if record.reduction_ok
        ),
        "avg_log_total_prompt_tokens": _mean(
            [float(record.total_prompt_tokens) for record in primary_records]
        ),
        "avg_log_covered_prefix_tokens": _mean(
            [float(record.covered_prefix_tokens) for record in primary_records]
        ),
        "avg_log_actual_prefill_tokens": _mean(
            [float(record.actual_prefill_tokens) for record in primary_records]
        ),
        "sample_errors": errors[:3],
    }
    if summary["avg_baseline_ttft_ms"] and summary["avg_selective_ttft_ms"]:
        summary["ttft_speedup_baseline_over_selective"] = (
            float(summary["avg_baseline_ttft_ms"])
            / float(summary["avg_selective_ttft_ms"])
        )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _disagreement_type(
    *,
    exact_agree: bool,
    normalized_agree: bool,
    baseline_correct: bool,
    selective_correct: bool,
    baseline_status: dict[str, Any],
    selective_status: dict[str, Any],
    trap_names: Optional[list[str]] = None,
) -> Optional[str]:
    trap_names = trap_names or []
    has_final_summary_trap = any(
        "final_summary" in trap_name or "late_closeout" in trap_name
        for trap_name in trap_names
    )
    has_tail_overwrite_trap = any(
        "tail_overwrite" in trap_name or "supporting_tail" in trap_name
        for trap_name in trap_names
    )
    has_coupled_trap = any("coupled" in trap_name for trap_name in trap_names)
    selective_wrong_fields = selective_status.get("wrong_fields") or []

    if exact_agree and normalized_agree and baseline_correct == selective_correct:
        return None
    if baseline_status["empty_output"] or selective_status["empty_output"]:
        return "empty_output"
    if baseline_correct and not selective_correct:
        if has_coupled_trap and selective_wrong_fields:
            return "coupled_field_inconsistency"
        if has_tail_overwrite_trap:
            return "tail_overwrite_missed"
        if has_final_summary_trap:
            return "final_summary_missed"
        if selective_wrong_fields:
            return "field_conflict_wrong_field"
        if has_coupled_trap:
            return "coupled_field_inconsistency"
        if has_final_summary_trap:
            return "final_summary_missed"
        return "baseline_correct_selective_wrong"
    if selective_correct and not baseline_correct:
        return "selective_correct_baseline_wrong"
    if baseline_status["truncated_output"] or selective_status["truncated_output"]:
        return "truncated_output"
    if baseline_status["malformed_output"] or selective_status["malformed_output"]:
        return "malformed_output"
    if selective_wrong_fields:
        if has_coupled_trap:
            return "coupled_field_inconsistency"
        return "field_conflict_wrong_field"
    if not normalized_agree:
        return "normalized_disagreement"
    if not exact_agree:
        return "format_only_disagreement"
    return "correctness_disagreement"


def run_paired_correctness_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Run paired baseline/selective correctness evaluation.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Summary dictionary written to ``summary.json``.
    """

    rows = _load_jsonl(args.input)
    clusters = _records_by_cluster(rows)
    if args.max_clusters is not None:
        clusters = clusters[: max(0, args.max_clusters)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.output_dir / "records.jsonl"
    disagreement_path = args.output_dir / "disagreement_records.jsonl"
    online_disagreement_path = args.output_dir / "disagreement_records.online.jsonl"
    summary_path = args.output_dir / "summary.json"
    input_snapshot_path = args.output_dir / args.input.name
    run_config_path = args.output_dir / "run_config.json"
    http_debug_path = args.http_error_debug_file or (
        args.output_dir / "http_error_debug.jsonl"
    )
    shutil.copyfile(args.input, input_snapshot_path)
    run_config_path.write_text(
        json.dumps(
            {
                "mode": "paired_correctness_eval",
                "base_url": args.base_url,
                "model": args.model,
                "tokenizer": args.tokenizer,
                "max_clusters": args.max_clusters,
                "targets_per_cluster": args.targets_per_cluster,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "timeout_s": args.timeout_s,
                "structured_output_prompt": args.structured_output_prompt,
                "completion_stop": args.completion_stop,
                "request_endpoint": args.request_endpoint,
                "http_error_debug_file": str(http_debug_path),
                "online_delta": _delta_shadow_enabled(args),
                "delta_shadow_eval": _delta_shadow_enabled(args),
                "delta_checkpoint": str(args.delta_checkpoint),
                "delta_device": args.delta_device,
                "delta_threshold": args.delta_threshold,
                "input_path": str(args.input),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    preflight = _run_online_correctness_preflight(
        args,
        http_debug_path=http_debug_path,
    )
    delta_runner = _load_delta_shadow_runner(args)
    if not preflight["ok"]:
        error_record = {
            "mode": "preflight",
            "request_type": "preflight",
            "request_id": "preflight",
            "error": preflight["error"],
            "ok": False,
        }
        with records_path.open("w", encoding="utf-8") as records_file:
            _write_record(records_file, error_record)
        disagreement_path.write_text("", encoding="utf-8")
        summary = {
            "input_path": str(args.input),
            "records_path": str(records_path),
            "disagreement_records_path": str(disagreement_path),
            "online_disagreement_records_path": str(online_disagreement_path),
            "input_snapshot_path": str(input_snapshot_path),
            "run_config_path": str(run_config_path),
            "http_error_debug_path": str(http_debug_path),
            "preflight": preflight,
            "preflight_ok": False,
            "num_reference_requests": 0,
            "num_baseline_requests": 0,
            "num_selective_requests": 0,
            "num_clusters": len(clusters),
            "num_compared_pairs": 0,
            "num_errors": 1,
            "sample_errors": [error_record],
        }
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary

    compared_pairs = 0
    exact_agree_count = 0
    normalized_agree_count = 0
    baseline_correct_count = 0
    selective_correct_count = 0
    delta_correct_count = 0
    baseline_field_complete_count = 0
    selective_field_complete_count = 0
    delta_field_complete_count = 0
    baseline_correct_selective_wrong = 0
    selective_correct_baseline_wrong = 0
    selective_to_delta_repaired = 0
    selective_to_delta_broken = 0
    delta_apply_count = 0
    delta_fallback_count = 0
    empty_output_count = 0
    malformed_output_count = 0
    truncated_output_count = 0
    abnormal_finish_reason_count = 0
    disagreement_type_counts: Counter[str] = Counter()
    by_request_type_counters: dict[str, Counter[str]] = {}
    by_field_counters: dict[str, dict[str, Counter[str]]] = {}
    by_trap_type_counters: dict[str, Counter[str]] = {}
    by_trap_type_delta_counters: dict[str, Counter[str]] = {}
    by_coupled_field_pattern_delta_counters: dict[str, Counter[str]] = {}
    reference_ttft_values: list[Optional[float]] = []
    reference_total_values: list[Optional[float]] = []
    baseline_ttft_values: list[Optional[float]] = []
    baseline_total_values: list[Optional[float]] = []
    baseline_response_open_values: list[Optional[float]] = []
    baseline_post_headers_values: list[Optional[float]] = []
    selective_ttft_values: list[Optional[float]] = []
    selective_total_values: list[Optional[float]] = []
    selective_response_open_values: list[Optional[float]] = []
    selective_post_headers_values: list[Optional[float]] = []
    delta_postprocess_ms_values: list[Optional[float]] = []
    selective_plus_delta_ttft_plus_delta_values: list[Optional[float]] = []
    selective_plus_delta_total_values: list[Optional[float]] = []
    planner_ms_values: list[Optional[float]] = []
    request_config_build_ms_values: list[Optional[float]] = []
    baseline_selective_delta_agree_count = 0
    num_errors = 0
    errors: list[dict[str, Any]] = []
    has_gold = any(row.get("gold_answer") is not None for row in rows)
    started = time.perf_counter()

    with records_path.open("w", encoding="utf-8") as records_file, \
        disagreement_path.open("w", encoding="utf-8") as disagreement_file, \
        online_disagreement_path.open(
            "w",
            encoding="utf-8",
        ) as online_disagreement_file:
        for cluster in clusters:
            if not cluster:
                continue
            cluster = sorted(cluster, key=lambda row: row["metadata"]["variant_id"])
            reference = cluster[0]
            targets = cluster[1:]
            if args.targets_per_cluster is not None:
                targets = targets[: max(0, args.targets_per_cluster)]

            reference_prompt = _correctness_prompt(reference["prompt"], args)

            try:
                reference_metrics = stream_completion(
                    base_url=args.base_url,
                    model=args.model,
                    prompt=reference_prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    extra_body=_correctness_extra_body(args),
                    timeout_s=args.timeout_s,
                    request_endpoint=args.request_endpoint,
                    http_debug_path=http_debug_path,
                    request_context={
                        "request_type": "reference",
                        "mode": "reference",
                        "request_id": reference["request_id"],
                        "cluster_id": reference["metadata"]["cluster_id"],
                        "variant_id": reference["metadata"]["variant_id"],
                        "target_id": reference["request_id"],
                    },
                )
                reference_record = {
                    "request_id": reference["request_id"],
                    "mode": "reference",
                    "cluster_id": reference["metadata"]["cluster_id"],
                    "variant_id": reference["metadata"]["variant_id"],
                    "ok": True,
                }
                reference_record.update(_request_metric_fields(reference_metrics))
                reference_ttft_values.append(reference_metrics.ttft_ms)
                reference_total_values.append(reference_metrics.total_ms)
                _write_record(records_file, reference_record)
            except Exception as exc:
                num_errors += 1
                error = {
                    "request_type": "reference",
                    "request_id": reference["request_id"],
                    "mode": "reference",
                    "cluster_id": reference["metadata"]["cluster_id"],
                    "variant_id": reference["metadata"]["variant_id"],
                    "error": repr(exc),
                    "ok": False,
                }
                errors.append(error)
                _write_record(records_file, error)
                continue

            for target in targets:
                pair_id = (
                    f"cluster_{target['metadata']['cluster_id']}_"
                    f"variant_{target['metadata']['variant_id']}"
                )
                gold = target.get("gold_answer") or target.get("answer")
                target_prompt = _correctness_prompt(target["prompt"], args)
                try:
                    baseline_metrics = stream_completion(
                        base_url=args.base_url,
                        model=args.model,
                        prompt=target_prompt,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        extra_body=_correctness_extra_body(args),
                        timeout_s=args.timeout_s,
                        request_endpoint=args.request_endpoint,
                        http_debug_path=http_debug_path,
                        request_context={
                            "request_type": "baseline",
                            "mode": "baseline",
                            "pair_id": pair_id,
                            "request_id": target["request_id"],
                            "cluster_id": target["metadata"]["cluster_id"],
                            "variant_id": target["metadata"]["variant_id"],
                            "target_id": target["request_id"],
                        },
                    )
                    plan_start = time.perf_counter()
                    plan = plan_selective_prefill_request(
                        reference_prompt=reference_prompt,
                        target_prompt=target_prompt,
                        tokenizer_name_or_path=args.tokenizer,
                    )
                    planner_ms = (time.perf_counter() - plan_start) * 1000.0
                    request_config_start = time.perf_counter()
                    extra_body = _correctness_extra_body(
                        args,
                        kv_transfer_params=plan.request_ready_config,
                    )
                    request_config_build_ms = (
                        time.perf_counter() - request_config_start
                    ) * 1000.0
                    selective_metrics = stream_completion(
                        base_url=args.base_url,
                        model=args.model,
                        prompt=target_prompt,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        extra_body=extra_body,
                        timeout_s=args.timeout_s,
                        request_endpoint=args.request_endpoint,
                        http_debug_path=http_debug_path,
                        request_context={
                            "request_type": "selective",
                            "mode": "selective",
                            "pair_id": pair_id,
                            "request_id": target["request_id"],
                            "cluster_id": target["metadata"]["cluster_id"],
                            "variant_id": target["metadata"]["variant_id"],
                            "target_id": target["request_id"],
                        },
                    )
                except Exception as exc:
                    num_errors += 1
                    error = {
                        "pair_id": pair_id,
                        "request_type": "paired_request",
                        "request_id": target["request_id"],
                        "cluster_id": target["metadata"]["cluster_id"],
                        "variant_id": target["metadata"]["variant_id"],
                        "error": repr(exc),
                        "ok": False,
                    }
                    errors.append(error)
                    _write_record(records_file, error)
                    continue

                baseline_status = _output_status(baseline_metrics, gold)
                selective_status = _output_status(selective_metrics, gold)
                baseline_ttft_values.append(baseline_metrics.ttft_ms)
                baseline_total_values.append(baseline_metrics.total_ms)
                baseline_response_open_values.append(
                    baseline_metrics.response_open_ms
                )
                baseline_post_headers_values.append(
                    baseline_metrics.post_headers_to_first_token_ms
                )
                selective_ttft_values.append(selective_metrics.ttft_ms)
                selective_total_values.append(selective_metrics.total_ms)
                selective_response_open_values.append(
                    selective_metrics.response_open_ms
                )
                selective_post_headers_values.append(
                    selective_metrics.post_headers_to_first_token_ms
                )
                planner_ms_values.append(planner_ms)
                request_config_build_ms_values.append(
                    request_config_build_ms
                )
                exact_agree = (
                    baseline_metrics.text.strip() == selective_metrics.text.strip()
                )
                normalized_agree = (
                    baseline_status["normalized_output"]
                    == selective_status["normalized_output"]
                )
                baseline_correct = bool(baseline_status["correct"])
                selective_correct = bool(selective_status["correct"])
                baseline_field_complete = bool(baseline_status["all_fields_present"])
                selective_field_complete = bool(
                    selective_status["all_fields_present"]
                )
                delta_prediction = None
                delta_metrics = None
                delta_status = None
                delta_correct = selective_correct
                delta_field_complete = selective_field_complete
                delta_repaired = False
                delta_broken = False
                delta_repair_type = "disabled"
                delta_applied = False
                delta_fallback_reason = None
                delta_postprocess_ms = None
                delta_changed_fields: list[str] = []
                if delta_runner is not None:
                    delta_started = time.perf_counter()
                    try:
                        delta_prediction = delta_runner.predict(
                            reference_prompt=str(reference.get("prompt", "")),
                            target_prompt=str(target.get("prompt", "")),
                            selective_output=selective_metrics.text,
                            reusable_spans=plan.reusable_spans,
                            recompute_spans=plan.recompute_spans,
                            planner_metadata={
                                "planner_ms": planner_ms,
                                "reusable_spans_count": len(plan.reusable_spans),
                                "recompute_spans_count": len(plan.recompute_spans),
                                "covered_prefix_tokens": plan.covered_prefix_tokens,
                            },
                            reference_answer=reference.get("gold_answer")
                            or reference.get("answer"),
                        )
                        delta_postprocess_ms = (
                            time.perf_counter() - delta_started
                        ) * 1000.0
                        delta_metrics = RequestMetrics(
                            ttft_ms=None,
                            total_ms=delta_postprocess_ms,
                            text=delta_prediction.corrected_answer,
                            finish_reason="delta_postprocess",
                        )
                        delta_status = _output_status(delta_metrics, gold)
                        delta_correct = bool(delta_status["correct"])
                        delta_field_complete = bool(delta_status["all_fields_present"])
                        delta_repaired = (not selective_correct) and delta_correct
                        delta_broken = selective_correct and (not delta_correct)
                        delta_repair_type = _delta_repair_type(
                            selective_correct,
                            delta_correct,
                        )
                        delta_applied = True
                        delta_changed_fields = _changed_structured_fields(
                            selective_metrics.text,
                            delta_metrics.text,
                        )
                    except Exception as exc:
                        delta_postprocess_ms = (
                            time.perf_counter() - delta_started
                        ) * 1000.0
                        delta_fallback_reason = f"{type(exc).__name__}: {exc}"
                        delta_metrics = RequestMetrics(
                            ttft_ms=None,
                            total_ms=delta_postprocess_ms,
                            text=selective_metrics.text,
                            finish_reason="delta_fallback",
                        )
                        delta_status = _output_status(delta_metrics, gold)
                        delta_correct = selective_correct
                        delta_field_complete = selective_field_complete
                        delta_repair_type = "fallback"
                trap_names = list(
                    target.get("metadata", {}).get("adversarial_trap_types", [])
                )
                coupled_field_pattern = _coupled_field_pattern_from_traps(trap_names)
                disagreement = _disagreement_type(
                    exact_agree=exact_agree,
                    normalized_agree=normalized_agree,
                    baseline_correct=baseline_correct,
                    selective_correct=selective_correct,
                    baseline_status=baseline_status,
                    selective_status=selective_status,
                    trap_names=trap_names,
                )

                compared_pairs += 1
                exact_agree_count += int(exact_agree)
                normalized_agree_count += int(normalized_agree)
                baseline_correct_count += int(baseline_correct)
                selective_correct_count += int(selective_correct)
                delta_correct_count += int(delta_correct)
                baseline_field_complete_count += int(baseline_field_complete)
                selective_field_complete_count += int(selective_field_complete)
                delta_field_complete_count += int(delta_field_complete)
                baseline_correct_selective_wrong += int(
                    baseline_correct and not selective_correct
                )
                selective_correct_baseline_wrong += int(
                    selective_correct and not baseline_correct
                )
                selective_to_delta_repaired += int(delta_repaired)
                selective_to_delta_broken += int(delta_broken)
                delta_apply_count += int(delta_applied)
                delta_fallback_count += int(delta_fallback_reason is not None)
                if delta_runner is not None:
                    delta_postprocess_ms_values.append(delta_postprocess_ms)
                    if (
                        selective_metrics.ttft_ms is not None
                        and delta_postprocess_ms is not None
                    ):
                        selective_plus_delta_ttft_plus_delta_values.append(
                            float(selective_metrics.ttft_ms)
                            + float(delta_postprocess_ms)
                        )
                    if (
                        selective_metrics.total_ms is not None
                        and delta_postprocess_ms is not None
                    ):
                        selective_plus_delta_total_values.append(
                            float(selective_metrics.total_ms)
                            + float(delta_postprocess_ms)
                        )
                empty_output_count += int(baseline_status["empty_output"])
                empty_output_count += int(selective_status["empty_output"])
                if delta_status is not None:
                    empty_output_count += int(delta_status["empty_output"])
                malformed_output_count += int(baseline_status["malformed_output"])
                malformed_output_count += int(selective_status["malformed_output"])
                if delta_status is not None:
                    malformed_output_count += int(delta_status["malformed_output"])
                truncated_output_count += int(baseline_status["truncated_output"])
                truncated_output_count += int(selective_status["truncated_output"])
                if delta_status is not None:
                    truncated_output_count += int(delta_status["truncated_output"])
                abnormal_finish_reason_count += int(
                    baseline_metrics.finish_reason not in {None, "stop"}
                )
                abnormal_finish_reason_count += int(
                    selective_metrics.finish_reason not in {None, "stop"}
                )
                if delta_metrics is not None:
                    abnormal_finish_reason_count += int(
                        delta_metrics.finish_reason
                        not in {None, "stop", "delta_postprocess", "delta_fallback"}
                    )
                _update_mode_stats(
                    by_request_type_counters,
                    "baseline",
                    baseline_status,
                )
                _update_mode_stats(
                    by_request_type_counters,
                    "selective",
                    selective_status,
                )
                if delta_status is not None:
                    _update_mode_stats(
                        by_request_type_counters,
                        "selective_plus_delta",
                        delta_status,
                    )
                _update_field_stats(
                    by_field_counters,
                    "baseline",
                    baseline_status,
                    gold,
                )
                _update_field_stats(
                    by_field_counters,
                    "selective",
                    selective_status,
                    gold,
                )
                if delta_status is not None:
                    _update_field_stats(
                        by_field_counters,
                        "selective_plus_delta",
                        delta_status,
                        gold,
                    )
                _update_trap_stats(
                    by_trap_type_counters,
                    trap_names,
                    baseline_correct=baseline_correct,
                    selective_correct=selective_correct,
                    baseline_status=baseline_status,
                    selective_status=selective_status,
                    disagreement=disagreement,
                )
                if delta_status is not None:
                    _update_delta_trap_stats(
                        by_trap_type_delta_counters,
                        trap_names,
                        baseline_correct=baseline_correct,
                        selective_correct=selective_correct,
                        delta_correct=delta_correct,
                        delta_status=delta_status,
                    )
                    _update_delta_coupled_pattern_stats(
                        by_coupled_field_pattern_delta_counters,
                        coupled_field_pattern=coupled_field_pattern,
                        baseline_correct=baseline_correct,
                        selective_correct=selective_correct,
                        delta_correct=delta_correct,
                        delta_applied=delta_applied,
                        delta_fallback=delta_fallback_reason is not None,
                    )
                    baseline_selective_delta_agree_count += int(
                        baseline_status["normalized_output"]
                        == selective_status["normalized_output"]
                        == delta_status["normalized_output"]
                    )

                common = {
                    "pair_id": pair_id,
                    "request_id": target["request_id"],
                    "cluster_id": target["metadata"]["cluster_id"],
                    "variant_id": target["metadata"]["variant_id"],
                    "target_trap_types": trap_names,
                    "coupled_field_pattern": coupled_field_pattern,
                    "gold_answer": gold,
                    "normalized_gold": _normalize_answer(gold),
                    "exact_agreement": exact_agree,
                    "normalized_agreement": normalized_agree,
                    "disagreement_type": disagreement,
                    "delta_repair_type": delta_repair_type,
                    "delta_applied": delta_applied,
                    "delta_fallback_reason": delta_fallback_reason,
                    "delta_postprocess_ms": delta_postprocess_ms,
                    "delta_changed_fields": delta_changed_fields,
                    "delta_repaired": delta_repaired,
                    "delta_broken": delta_broken,
                    "ok": True,
                    "baseline_text": baseline_metrics.text,
                    "selective_text": selective_metrics.text,
                    "selective_plus_delta_text": (
                        selective_metrics.text
                        if delta_metrics is None
                        else delta_metrics.text
                    ),
                }
                baseline_record = {
                    **common,
                    "mode": "baseline",
                    **_request_metric_fields(baseline_metrics),
                    **baseline_status,
                }
                selective_record = {
                    **common,
                    "mode": "selective",
                    "planner_ms": planner_ms,
                    "request_config_build_ms": request_config_build_ms,
                    "reference_tokens": plan.reference_token_count,
                    "target_tokens": plan.target_token_count,
                    "covered_prefix_tokens": plan.covered_prefix_tokens,
                    "reusable_spans_count": len(plan.reusable_spans),
                    "recompute_spans_count": len(plan.recompute_spans),
                    **_request_metric_fields(selective_metrics),
                    **selective_status,
                }
                _write_record(records_file, baseline_record)
                _write_record(records_file, selective_record)
                if delta_status is not None and delta_metrics is not None:
                    delta_record = {
                        **common,
                        "mode": "selective_plus_delta",
                        "delta_checkpoint": str(args.delta_checkpoint),
                        "delta_override_fields": []
                        if delta_prediction is None
                        else delta_prediction.override_fields,
                        "delta_probabilities": {}
                        if delta_prediction is None
                        else delta_prediction.probabilities,
                        "delta_prompt_candidates": {}
                        if delta_prediction is None
                        else delta_prediction.prompt_candidates,
                        "delta_selective_fields": _parse_structured_answer(
                            _extract_structured_answer(selective_metrics.text)
                        )
                        if delta_prediction is None
                        else delta_prediction.selective_fields,
                        "delta_metadata": {}
                        if delta_prediction is None
                        else delta_prediction.metadata,
                        "delta_postprocess_ms": delta_postprocess_ms,
                        **_request_metric_fields(delta_metrics),
                        **delta_status,
                    }
                    _write_record(records_file, delta_record)

                if (
                    disagreement is not None
                    or delta_repaired
                    or delta_broken
                ):
                    disagreement_key = disagreement or delta_repair_type
                    disagreement_type_counts[disagreement_key] += 1
                    disagreement_record = {
                            "pair_id": pair_id,
                            "cluster_id": target["metadata"]["cluster_id"],
                            "request_id": target["request_id"],
                            "variant_id": target["metadata"]["variant_id"],
                            "target_trap_types": trap_names,
                            "coupled_field_pattern": coupled_field_pattern,
                            "baseline_text": baseline_metrics.text,
                            "selective_text": selective_metrics.text,
                            "baseline_extracted_answer": baseline_status[
                                "extracted_answer"
                            ],
                            "selective_extracted_answer": selective_status[
                                "extracted_answer"
                            ],
                            "normalized_baseline": baseline_status[
                                "normalized_output"
                            ],
                            "normalized_selective": selective_status[
                                "normalized_output"
                            ],
                            "selective_plus_delta_text": (
                                None
                                if delta_metrics is None
                                else delta_metrics.text
                            ),
                            "normalized_selective_plus_delta": (
                                None
                                if delta_status is None
                                else delta_status["normalized_output"]
                            ),
                            "gold_answer": gold,
                            "normalized_gold": _normalize_answer(gold),
                            "baseline_correct": baseline_correct,
                            "selective_correct": selective_correct,
                            "selective_plus_delta_correct": delta_correct,
                            "baseline_field_match_count": baseline_status[
                                "field_match_count"
                            ],
                            "selective_field_match_count": selective_status[
                                "field_match_count"
                            ],
                            "selective_plus_delta_field_match_count": (
                                None
                                if delta_status is None
                                else delta_status["field_match_count"]
                            ),
                            "field_total_count": baseline_status[
                                "field_total_count"
                            ],
                            "baseline_wrong_fields": baseline_status[
                                "wrong_fields"
                            ],
                            "selective_wrong_fields": selective_status[
                                "wrong_fields"
                            ],
                            "selective_plus_delta_wrong_fields": (
                                []
                                if delta_status is None
                                else delta_status["wrong_fields"]
                            ),
                            "baseline_all_fields_present": (
                                baseline_field_complete
                            ),
                            "selective_all_fields_present": (
                                selective_field_complete
                            ),
                            "selective_plus_delta_all_fields_present": (
                                delta_field_complete
                            ),
                            "baseline_finish_reason": (
                                baseline_metrics.finish_reason
                            ),
                            "selective_finish_reason": (
                                selective_metrics.finish_reason
                            ),
                            "selective_plus_delta_finish_reason": (
                                None
                                if delta_metrics is None
                                else delta_metrics.finish_reason
                            ),
                            "disagreement_type": disagreement_key,
                            "delta_applied": delta_applied,
                            "delta_fallback_reason": delta_fallback_reason,
                            "delta_postprocess_ms": delta_postprocess_ms,
                            "delta_changed_fields": delta_changed_fields,
                            "delta_repair_type": delta_repair_type,
                            "delta_repaired": delta_repaired,
                            "delta_broken": delta_broken,
                    }
                    _write_record(disagreement_file, disagreement_record)
                    _write_record(online_disagreement_file, disagreement_record)

    summary = {
        "input_path": str(args.input),
        "records_path": str(records_path),
        "disagreement_records_path": str(disagreement_path),
        "online_disagreement_records_path": str(online_disagreement_path),
        "input_snapshot_path": str(input_snapshot_path),
        "run_config_path": str(run_config_path),
        "http_error_debug_path": str(http_debug_path),
        "preflight": preflight,
        "preflight_ok": True,
        "num_reference_requests": len(reference_ttft_values),
        "num_baseline_requests": len(baseline_ttft_values),
        "num_selective_requests": len(selective_ttft_values),
        "num_selective_plus_delta_requests": compared_pairs if delta_runner is not None else 0,
        "num_clusters": len(clusters),
        "num_compared_pairs": compared_pairs,
        "num_errors": num_errors,
        "has_gold_answer": has_gold,
        "avg_reference_ttft_ms": _mean(reference_ttft_values),
        "avg_reference_total_ms": _mean(reference_total_values),
        "avg_baseline_ttft_ms": _mean(baseline_ttft_values),
        "avg_baseline_total_ms": _mean(baseline_total_values),
        "avg_baseline_response_open_ms": _mean(
            baseline_response_open_values
        ),
        "avg_baseline_post_headers_to_first_token_ms": _mean(
            baseline_post_headers_values
        ),
        "avg_selective_ttft_ms": _mean(selective_ttft_values),
        "avg_selective_total_ms": _mean(selective_total_values),
        "avg_selective_response_open_ms": _mean(
            selective_response_open_values
        ),
        "avg_selective_post_headers_to_first_token_ms": _mean(
            selective_post_headers_values
        ),
        "avg_delta_postprocess_ms": _mean(delta_postprocess_ms_values),
        "median_delta_postprocess_ms": _median(delta_postprocess_ms_values),
        "avg_selective_plus_delta_ttft_ms": (
            _mean(selective_ttft_values) if delta_runner is not None else None
        ),
        "avg_selective_plus_delta_ttft_plus_delta_ms": _mean(
            selective_plus_delta_ttft_plus_delta_values
        ),
        "median_selective_plus_delta_ttft_plus_delta_ms": _median(
            selective_plus_delta_ttft_plus_delta_values
        ),
        "avg_selective_plus_delta_total_ms": _mean(
            selective_plus_delta_total_values
        ),
        "avg_planner_ms": _mean(planner_ms_values),
        "avg_request_config_build_ms": _mean(
            request_config_build_ms_values
        ),
        "baseline_selective_agreement": (
            None if compared_pairs == 0 else exact_agree_count / compared_pairs
        ),
        "normalized_agreement": (
            None if compared_pairs == 0 else normalized_agree_count / compared_pairs
        ),
        "baseline_accuracy": (
            None if not has_gold or compared_pairs == 0 else baseline_correct_count / compared_pairs
        ),
        "selective_accuracy": (
            None
            if not has_gold or compared_pairs == 0
            else selective_correct_count / compared_pairs
        ),
        "selective_plus_delta_accuracy": (
            None
            if delta_runner is None or not has_gold or compared_pairs == 0
            else delta_correct_count / compared_pairs
        ),
        "baseline_field_coverage_accuracy": (
            None
            if not has_gold or compared_pairs == 0
            else baseline_field_complete_count / compared_pairs
        ),
        "selective_field_coverage_accuracy": (
            None
            if not has_gold or compared_pairs == 0
            else selective_field_complete_count / compared_pairs
        ),
        "selective_plus_delta_field_coverage_accuracy": (
            None
            if delta_runner is None or not has_gold or compared_pairs == 0
            else delta_field_complete_count / compared_pairs
        ),
        "baseline_correct_selective_wrong": baseline_correct_selective_wrong,
        "selective_correct_baseline_wrong": selective_correct_baseline_wrong,
        "selective_to_delta_repaired": selective_to_delta_repaired,
        "selective_to_delta_broken": selective_to_delta_broken,
        "delta_apply_count": delta_apply_count,
        "delta_fallback_count": delta_fallback_count,
        "delta_net_gain": (
            selective_to_delta_repaired - selective_to_delta_broken
        ),
        "disagreement_type_counts": dict(disagreement_type_counts),
        "disagreement_type_count": dict(disagreement_type_counts),
        "by_request_type": _format_mode_stats(by_request_type_counters),
        "by_field": _format_field_stats(by_field_counters),
        "by_field_delta_accuracy": _format_field_stats(by_field_counters).get(
            "selective_plus_delta",
            {},
        ),
        "by_trap_type": _format_trap_stats(by_trap_type_counters),
        "by_trap_type_delta_accuracy": _format_delta_trap_stats(
            by_trap_type_delta_counters
        ),
        "by_coupled_field_pattern_delta_accuracy": (
            _format_delta_coupled_pattern_stats(
                by_coupled_field_pattern_delta_counters
            )
        ),
        "baseline_selective_delta_agreement": (
            None
            if delta_runner is None or compared_pairs == 0
            else baseline_selective_delta_agree_count / compared_pairs
        ),
        "empty_output_count": empty_output_count,
        "malformed_output_count": malformed_output_count,
        "truncated_output_count": truncated_output_count,
        "abnormal_finish_reason_count": abnormal_finish_reason_count,
        "sample_errors": errors[:3],
        "elapsed_sec": time.perf_counter() - started,
    }
    if (
        summary["avg_baseline_ttft_ms"] is not None
        and summary["avg_selective_ttft_ms"] is not None
        and float(summary["avg_selective_ttft_ms"]) > 0.0
    ):
        summary["ttft_speedup_baseline_over_selective"] = (
            float(summary["avg_baseline_ttft_ms"])
            / float(summary["avg_selective_ttft_ms"])
        )
    if (
        summary["avg_baseline_ttft_ms"] is not None
        and summary["avg_selective_plus_delta_ttft_plus_delta_ms"] is not None
        and float(summary["avg_selective_plus_delta_ttft_plus_delta_ms"]) > 0.0
    ):
        summary["ttft_speedup_baseline_over_selective_plus_delta"] = (
            float(summary["avg_baseline_ttft_ms"])
            / float(summary["avg_selective_plus_delta_ttft_plus_delta_ms"])
        )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _record_pair_key(record: dict[str, Any]) -> Optional[str]:
    pair_id = record.get("pair_id")
    if pair_id:
        return str(pair_id)
    cluster_id = record.get("cluster_id")
    variant_id = record.get("variant_id")
    request_id = record.get("request_id")
    if cluster_id is None or variant_id is None or request_id is None:
        return None
    return f"cluster_{cluster_id}_variant_{variant_id}_{request_id}"


def _status_from_record(
    record: dict[str, Any],
    gold: Optional[str],
) -> dict[str, Any]:
    text = str(record.get("output_text") or "")
    finish_reason = record.get("finish_reason")
    field_match_count, field_total_count = _field_coverage(text, gold)
    wrong_fields = _wrong_structured_fields(text, gold)
    return {
        "output_text": text,
        "normalized_output": _normalize_answer(text),
        "gold_answer": gold,
        "normalized_gold": _normalize_answer(gold),
        "finish_reason": None if finish_reason is None else str(finish_reason),
        "empty_output": not bool(text.strip()),
        "truncated_output": finish_reason == "length",
        "malformed_output": _is_malformed_output(text, gold),
        "correct": _is_correct_answer(text, gold),
        "field_match_count": field_match_count,
        "field_total_count": field_total_count,
        "all_fields_present": (
            field_total_count > 0 and field_match_count == field_total_count
        ),
        "wrong_fields": wrong_fields,
    }


def analyze_existing_output(args: argparse.Namespace) -> dict[str, Any]:
    """Analyze paired correctness from an existing output directory.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Summary dictionary written to ``correctness_summary.json``.
    """

    output_dir = args.analyze_existing_output
    records_path = output_dir / "records.jsonl"
    if not records_path.exists():
        raise FileNotFoundError(f"records.jsonl not found: {records_path}")

    input_rows = _load_jsonl(args.input)
    gold_by_request_id = {
        str(row["request_id"]): row.get("gold_answer") or row.get("answer")
        for row in input_rows
    }
    trap_names_by_request_id = {
        str(row["request_id"]): list(
            row.get("metadata", {}).get("adversarial_trap_types", [])
        )
        for row in input_rows
    }
    records = _load_jsonl(records_path)
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        mode = record.get("mode")
        if mode not in {"baseline", "selective"}:
            continue
        if "output_text" not in record:
            continue
        pair_key = _record_pair_key(record)
        if pair_key is None:
            continue
        pairs.setdefault(pair_key, {})[str(mode)] = record

    disagreement_path = output_dir / "disagreement_records.offline.jsonl"
    summary_path = output_dir / "correctness_summary.json"
    compared_pairs = 0
    exact_agree_count = 0
    normalized_agree_count = 0
    baseline_correct_count = 0
    selective_correct_count = 0
    baseline_field_complete_count = 0
    selective_field_complete_count = 0
    baseline_correct_selective_wrong = 0
    selective_correct_baseline_wrong = 0
    empty_output_count = 0
    malformed_output_count = 0
    truncated_output_count = 0
    abnormal_finish_reason_count = 0
    disagreement_type_counts: Counter[str] = Counter()
    by_request_type_counters: dict[str, Counter[str]] = {}
    by_field_counters: dict[str, dict[str, Counter[str]]] = {}
    by_trap_type_counters: dict[str, Counter[str]] = {}
    reference_ttft_values: list[Optional[float]] = []
    reference_total_values: list[Optional[float]] = []
    baseline_ttft_values: list[Optional[float]] = []
    baseline_total_values: list[Optional[float]] = []
    baseline_response_open_values: list[Optional[float]] = []
    baseline_post_headers_values: list[Optional[float]] = []
    selective_ttft_values: list[Optional[float]] = []
    selective_total_values: list[Optional[float]] = []
    selective_response_open_values: list[Optional[float]] = []
    selective_post_headers_values: list[Optional[float]] = []
    planner_ms_values: list[Optional[float]] = []
    request_config_build_ms_values: list[Optional[float]] = []
    missing_pair_count = 0
    has_gold = any(value is not None for value in gold_by_request_id.values())

    for record in records:
        mode = record.get("mode")
        if mode == "reference":
            reference_ttft_values.append(record.get("ttft_ms"))
            reference_total_values.append(record.get("total_ms"))
        elif mode == "baseline":
            baseline_ttft_values.append(record.get("ttft_ms"))
            baseline_total_values.append(record.get("total_ms"))
            baseline_response_open_values.append(record.get("response_open_ms"))
            baseline_post_headers_values.append(
                record.get("post_headers_to_first_token_ms")
            )
        elif mode == "selective":
            selective_ttft_values.append(record.get("ttft_ms"))
            selective_total_values.append(record.get("total_ms"))
            selective_response_open_values.append(record.get("response_open_ms"))
            selective_post_headers_values.append(
                record.get("post_headers_to_first_token_ms")
            )
            planner_ms_values.append(record.get("planner_ms"))
            request_config_build_ms_values.append(
                record.get("request_config_build_ms")
            )

    with disagreement_path.open("w", encoding="utf-8") as disagreement_file:
        for pair_key, by_mode in sorted(pairs.items()):
            baseline = by_mode.get("baseline")
            selective = by_mode.get("selective")
            if baseline is None or selective is None:
                missing_pair_count += 1
                continue
            request_id = str(
                selective.get("request_id") or baseline.get("request_id") or ""
            )
            gold = (
                selective.get("gold_answer")
                or baseline.get("gold_answer")
                or gold_by_request_id.get(request_id)
            )
            baseline_status = _status_from_record(baseline, gold)
            selective_status = _status_from_record(selective, gold)
            exact_agree = (
                baseline_status["output_text"].strip()
                == selective_status["output_text"].strip()
            )
            normalized_agree = (
                baseline_status["normalized_output"]
                == selective_status["normalized_output"]
            )
            baseline_correct = bool(baseline_status["correct"])
            selective_correct = bool(selective_status["correct"])
            baseline_field_complete = bool(baseline_status["all_fields_present"])
            selective_field_complete = bool(selective_status["all_fields_present"])
            trap_names = (
                selective.get("target_trap_types")
                or baseline.get("target_trap_types")
                or trap_names_by_request_id.get(request_id, [])
            )
            disagreement = _disagreement_type(
                exact_agree=exact_agree,
                normalized_agree=normalized_agree,
                baseline_correct=baseline_correct,
                selective_correct=selective_correct,
                baseline_status=baseline_status,
                selective_status=selective_status,
                trap_names=list(trap_names),
            )

            compared_pairs += 1
            exact_agree_count += int(exact_agree)
            normalized_agree_count += int(normalized_agree)
            baseline_correct_count += int(baseline_correct)
            selective_correct_count += int(selective_correct)
            baseline_field_complete_count += int(baseline_field_complete)
            selective_field_complete_count += int(selective_field_complete)
            baseline_correct_selective_wrong += int(
                baseline_correct and not selective_correct
            )
            selective_correct_baseline_wrong += int(
                selective_correct and not baseline_correct
            )
            empty_output_count += int(baseline_status["empty_output"])
            empty_output_count += int(selective_status["empty_output"])
            malformed_output_count += int(baseline_status["malformed_output"])
            malformed_output_count += int(selective_status["malformed_output"])
            truncated_output_count += int(baseline_status["truncated_output"])
            truncated_output_count += int(selective_status["truncated_output"])
            abnormal_finish_reason_count += int(
                baseline_status["finish_reason"] not in {None, "stop"}
            )
            abnormal_finish_reason_count += int(
                selective_status["finish_reason"] not in {None, "stop"}
            )
            _update_mode_stats(
                by_request_type_counters,
                "baseline",
                baseline_status,
            )
            _update_mode_stats(
                by_request_type_counters,
                "selective",
                selective_status,
            )
            _update_field_stats(
                by_field_counters,
                "baseline",
                baseline_status,
                gold,
            )
            _update_field_stats(
                by_field_counters,
                "selective",
                selective_status,
                gold,
            )
            _update_trap_stats(
                by_trap_type_counters,
                list(trap_names),
                baseline_correct=baseline_correct,
                selective_correct=selective_correct,
                baseline_status=baseline_status,
                selective_status=selective_status,
                disagreement=disagreement,
            )

            if disagreement is not None:
                disagreement_type_counts[disagreement] += 1
                _write_record(
                    disagreement_file,
                    {
                        "pair_id": pair_key,
                        "cluster_id": selective.get("cluster_id"),
                        "request_id": request_id,
                        "variant_id": selective.get("variant_id"),
                        "target_trap_types": list(trap_names),
                        "baseline_text": baseline_status["output_text"],
                        "selective_text": selective_status["output_text"],
                        "normalized_baseline": baseline_status[
                            "normalized_output"
                        ],
                        "normalized_selective": selective_status[
                            "normalized_output"
                        ],
                        "gold_answer": gold,
                        "normalized_gold": _normalize_answer(gold),
                        "baseline_correct": baseline_correct,
                        "selective_correct": selective_correct,
                        "baseline_field_match_count": baseline_status[
                            "field_match_count"
                        ],
                        "selective_field_match_count": selective_status[
                            "field_match_count"
                        ],
                        "field_total_count": baseline_status[
                            "field_total_count"
                        ],
                        "baseline_wrong_fields": baseline_status["wrong_fields"],
                        "selective_wrong_fields": selective_status["wrong_fields"],
                        "baseline_all_fields_present": baseline_field_complete,
                        "selective_all_fields_present": selective_field_complete,
                        "baseline_finish_reason": baseline_status[
                            "finish_reason"
                        ],
                        "selective_finish_reason": selective_status[
                            "finish_reason"
                        ],
                        "disagreement_type": disagreement,
                    },
                )

    summary = {
        "input_path": str(args.input),
        "records_path": str(records_path),
        "disagreement_records_path": str(disagreement_path),
        "preflight": None,
        "preflight_ok": None,
        "num_reference_requests": len(reference_ttft_values),
        "num_baseline_requests": len(baseline_ttft_values),
        "num_selective_requests": len(selective_ttft_values),
        "num_compared_pairs": compared_pairs,
        "missing_pair_count": missing_pair_count,
        "has_gold_answer": has_gold,
        "avg_reference_ttft_ms": _mean(reference_ttft_values),
        "avg_reference_total_ms": _mean(reference_total_values),
        "avg_baseline_ttft_ms": _mean(baseline_ttft_values),
        "avg_baseline_total_ms": _mean(baseline_total_values),
        "avg_baseline_response_open_ms": _mean(
            baseline_response_open_values
        ),
        "avg_baseline_post_headers_to_first_token_ms": _mean(
            baseline_post_headers_values
        ),
        "avg_selective_ttft_ms": _mean(selective_ttft_values),
        "avg_selective_total_ms": _mean(selective_total_values),
        "avg_selective_response_open_ms": _mean(
            selective_response_open_values
        ),
        "avg_selective_post_headers_to_first_token_ms": _mean(
            selective_post_headers_values
        ),
        "avg_planner_ms": _mean(planner_ms_values),
        "avg_request_config_build_ms": _mean(
            request_config_build_ms_values
        ),
        "baseline_selective_agreement": (
            None if compared_pairs == 0 else exact_agree_count / compared_pairs
        ),
        "normalized_agreement": (
            None if compared_pairs == 0 else normalized_agree_count / compared_pairs
        ),
        "baseline_accuracy": (
            None if not has_gold or compared_pairs == 0 else baseline_correct_count / compared_pairs
        ),
        "selective_accuracy": (
            None
            if not has_gold or compared_pairs == 0
            else selective_correct_count / compared_pairs
        ),
        "baseline_field_coverage_accuracy": (
            None
            if not has_gold or compared_pairs == 0
            else baseline_field_complete_count / compared_pairs
        ),
        "selective_field_coverage_accuracy": (
            None
            if not has_gold or compared_pairs == 0
            else selective_field_complete_count / compared_pairs
        ),
        "baseline_correct_selective_wrong": baseline_correct_selective_wrong,
        "selective_correct_baseline_wrong": selective_correct_baseline_wrong,
        "disagreement_type_counts": dict(disagreement_type_counts),
        "disagreement_type_count": dict(disagreement_type_counts),
        "by_request_type": _format_mode_stats(by_request_type_counters),
        "by_field": _format_field_stats(by_field_counters),
        "by_trap_type": _format_trap_stats(by_trap_type_counters),
        "empty_output_count": empty_output_count,
        "malformed_output_count": malformed_output_count,
        "truncated_output_count": truncated_output_count,
        "abnormal_finish_reason_count": abnormal_finish_reason_count,
    }
    if (
        summary["avg_baseline_ttft_ms"] is not None
        and summary["avg_selective_ttft_ms"] is not None
        and float(summary["avg_selective_ttft_ms"]) > 0.0
    ):
        summary["ttft_speedup_baseline_over_selective"] = (
            float(summary["avg_baseline_ttft_ms"])
            / float(summary["avg_selective_ttft_ms"])
        )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser.

    Returns:
        Configured argument parser.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--model", default="Qwen3-32B")
    parser.add_argument(
        "--tokenizer",
        default="/path/to/model/Qwen3-32B",
    )
    parser.add_argument("--server-log", default="/tmp/vllm-lmcache-v6.log")
    parser.add_argument("--max-clusters", type=int, default=4)
    parser.add_argument("--targets-per-cluster", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument(
        "--request-endpoint",
        default="/v1/completions",
        help="OpenAI-compatible endpoint used by paired correctness requests.",
    )
    parser.add_argument(
        "--http-error-debug-file",
        type=Path,
        default=None,
        help=(
            "Optional jsonl path for paired correctness HTTP request/response "
            "debug records. Defaults to output-dir/http_error_debug.jsonl."
        ),
    )
    parser.add_argument(
        "--structured-output-prompt",
        action="store_true",
        help=(
            "Append a short correctness-only suffix that forces a single-line "
            "structured answer."
        ),
    )
    parser.add_argument(
        "--completion-stop",
        action="append",
        default=None,
        help=(
            "Optional stop sequence for completion requests. Repeat the flag "
            "to provide multiple stop strings."
        ),
    )
    parser.add_argument(
        "--analyze-existing-output",
        type=Path,
        default=None,
        help=(
            "Run offline correctness/agreement analysis over an existing "
            "output directory containing paired records.jsonl."
        ),
    )
    parser.add_argument(
        "--paired-correctness-eval",
        action="store_true",
        help=(
            "Run paired baseline/selective output agreement and accuracy "
            "evaluation instead of the alternating-cluster profiling run."
        ),
    )
    parser.add_argument(
        "--online-delta",
        action="store_true",
        help=(
            "Apply local structured delta postprocess after each online "
            "selective completion and before final correctness accounting."
        ),
    )
    parser.add_argument(
        "--paired-correctness-eval-with-delta",
        action="store_true",
        help=(
            "Deprecated alias for --paired-correctness-eval --online-delta."
        ),
    )
    parser.add_argument(
        "--delta-shadow-eval",
        action="store_true",
        help="Deprecated alias for --online-delta.",
    )
    parser.add_argument(
        "--delta-checkpoint",
        type=Path,
        default=DEFAULT_DELTA_CHECKPOINT,
        help="Structured delta checkpoint used for offline shadow correction.",
    )
    parser.add_argument(
        "--delta-device",
        default="auto",
        help="Torch device for delta shadow inference.",
    )
    parser.add_argument(
        "--delta-threshold",
        type=float,
        default=None,
        help="Optional override threshold for the offline delta checkpoint.",
    )
    return parser


def main() -> None:
    """Run the service experiment from CLI arguments."""

    args = build_arg_parser().parse_args()
    if args.analyze_existing_output is not None:
        analyze_existing_output(args)
        return
    _validate_local_base_url(args.base_url)
    if args.paired_correctness_eval or args.paired_correctness_eval_with_delta:
        run_paired_correctness_eval(args)
        return
    run_experiment(args)


if __name__ == "__main__":
    main()
