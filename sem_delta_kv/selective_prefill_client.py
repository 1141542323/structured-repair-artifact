# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

# Standard
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
import ast
import datetime
import json
import re
import time
import urllib.error
import urllib.request


SELECTIVE_PREFILL_RE = re.compile(
    r"(?:\[req_id=(?P<req_id>[^\]]+)\]\s+)?"
    r"External selective prefill: total_prompt_tokens=(?P<total>\d+), "
    r"covered_prefix_tokens=(?P<covered>\d+), "
    r"actual_prefill_tokens=(?P<actual>\d+), "
    r"fallback_reason=(?P<fallback>[^,]+),"
)
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
SERVER_TS_RE = re.compile(
    r"\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\]"
)


@dataclass
class RequestMetrics:
    """Metrics captured from one streaming completion request."""

    ttft_ms: Optional[float]
    total_ms: float
    text: str
    response_open_ms: Optional[float] = None
    first_stream_event_ms: Optional[float] = None
    post_headers_to_first_token_ms: Optional[float] = None
    request_wall_start_s: Optional[float] = None
    response_open_wall_s: Optional[float] = None
    first_token_wall_s: Optional[float] = None
    finish_reason: Optional[str] = None


@dataclass
class HTTPRequestDebug:
    """Persisted HTTP request/response debug metadata."""

    phase: str
    url: str
    method: str
    payload_keys: list[str]
    payload_size_bytes: int
    response_status: Optional[int] = None
    response_headers: Optional[dict[str, str]] = None
    response_body_prefix: Optional[str] = None
    request_context: Optional[dict[str, Any]] = None
    error_reason: Optional[str] = None
    exception_repr: Optional[str] = None


class HTTPRequestError(RuntimeError):
    """HTTP request failure with persisted debug metadata."""

    def __init__(self, message: str, debug: HTTPRequestDebug) -> None:
        super().__init__(message)
        self.debug = debug


@dataclass
class SelectivePrefillExecutionPlanRecord:
    """One parsed selective prefill execution-plan log line."""

    req_id: Optional[str]
    server_time_s: Optional[float]
    execution_windows: Any
    batched_execution_windows: Any
    execution_batching_mode: str
    execution_batch_count: int
    execution_batch_fused_token_overhead: int
    active_execution_window: Any
    execution_mode: str
    execution_fallback_reason: Any
    decode_bootstrap_windows: Any
    active_decode_bootstrap_window: Any
    bootstrap_only_flush: bool
    recompute_prefill_tokens: int
    bootstrap_compute_tokens: int
    followup_iterations_collapsed: int = 0
    zero_prefill_short_circuit_count: int = 0
    scheduler_advance_collapsed_tokens: int = 0
    bootstrap_followup_collapsed: bool = False

    @property
    def execution_windows_count(self) -> int:
        return len(self.execution_windows) if isinstance(self.execution_windows, list) else 0

    @property
    def batched_execution_windows_count(self) -> int:
        if isinstance(self.batched_execution_windows, list):
            return len(self.batched_execution_windows)
        return self.execution_batch_count

    @property
    def active_execution_windows_count(self) -> int:
        return 0 if self.active_execution_window is None else 1


@dataclass
class SelectivePrefillServerProfileRecord:
    """One parsed selective prefill wrapper profiling log line."""

    req_ids: list[str]
    server_time_s: Optional[float]
    target: str
    runner_class: str
    build_connector_meta_ms: float
    attach_metadata_ms: float
    selective_cut_ms: float
    wrapper_total_ms: float
    has_request_metadata: bool


@dataclass
class SelectivePrefillShortCircuitRecord:
    """One parsed selective follow-up short-circuit log line."""

    req_ids: list[str]
    server_time_s: Optional[float]
    target: str
    runner_class: str
    zero_prefill_short_circuit_count: int
    state_only_followup_collapsed: bool
    scheduler_advance_collapsed_tokens: int
    bootstrap_followup_collapsed: bool
    final_followup_iterations: int
    completion_tokens: int


@dataclass
class SelectivePrefillWrapperNoiseRecord:
    """One parsed selective wrapper-noise skip log line."""

    req_ids: list[str]
    server_time_s: Optional[float]
    target: str
    runner_class: str
    reason: str
    metadata_less_wrapper_entries: int
    skipped_wrapper_noise_count: int
    skipped_profile_noise_count: int
    bootstrap_execution_count: int
    real_execution_window_count: int
    non_execution_wrapper_entries: int


@dataclass
class SelectivePrefillLogRecord:
    """One parsed external selective prefill log line."""

    total_prompt_tokens: int
    covered_prefix_tokens: int
    actual_prefill_tokens: int
    fallback_reason: str
    req_id: Optional[str] = None

    @property
    def reduction_ok(self) -> bool:
        return (
            self.actual_prefill_tokens
            == self.total_prompt_tokens - self.covered_prefix_tokens
        )

    @property
    def entered_selective_prefill(self) -> bool:
        return self.covered_prefix_tokens > 0 and self.actual_prefill_tokens >= 0

    @property
    def is_primary_prefill_record(self) -> bool:
        return (
            self.covered_prefix_tokens > 0
            and self.total_prompt_tokens > self.covered_prefix_tokens
            and self.actual_prefill_tokens > 0
            and self.reduction_ok
        )

    @property
    def is_zero_prefill_followup(self) -> bool:
        return self.entered_selective_prefill and self.actual_prefill_tokens == 0


def build_prompt(prefix: str, suffix: str, repeat: int) -> str:
    """Build a deterministic prompt with a large shared prefix."""

    shared = "\n".join(f"{idx}: {prefix}" for idx in range(repeat))
    return f"{shared}\n\n{suffix}"


def build_kv_transfer_params(
    covered_prefix_tokens: int,
) -> dict[str, Any]:
    """Build the minimal LMCache selective prefix request config."""

    return {
        "lmcache.retrieve_ranges": [[0, covered_prefix_tokens]],
        "lmcache.planner_retrieve_ranges": [[0, covered_prefix_tokens]],
        "lmcache.covered_prefix_tokens": covered_prefix_tokens,
        "lmcache.missing_from_token": covered_prefix_tokens,
        "lmcache.fallback_reason": None,
        "lmcache.loaded_block_ids": [],
    }


def build_request_ready_kv_transfer_params(
    *,
    reference_prompt: str,
    target_prompt: str,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    tokenizer_name_or_path: Optional[str] = None,
    trust_remote_code: bool = True,
    use_multi_span: bool = False,
) -> dict[str, Any]:
    """Build LMCache selective prefill config automatically.

    By default this returns the single-cut fallback config for compatibility.
    Set ``use_multi_span=True`` to return the full multi-span request config.
    """

    plan = plan_selective_prefill_request(
        reference_prompt=reference_prompt,
        target_prompt=target_prompt,
        base_url=base_url,
        model=model,
        tokenizer_name_or_path=tokenizer_name_or_path,
        trust_remote_code=trust_remote_code,
    )
    if use_multi_span:
        return plan.request_ready_config
    return plan.single_cut_fallback_plan


def plan_selective_prefill_request(
    *,
    reference_prompt: str,
    target_prompt: str,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    tokenizer_name_or_path: Optional[str] = None,
    trust_remote_code: bool = True,
) -> Any:
    """Plan selective prefill directly from reference and target prompts."""

    try:
        from runtime.selective_prefill_planner import (
            SelectivePrefillPlanner,
            SelectivePrefillPlannerConfig,
        )
    except ImportError:  # pragma: no cover - package execution fallback
        from .runtime.selective_prefill_planner import (
            SelectivePrefillPlanner,
            SelectivePrefillPlannerConfig,
        )

    planner = SelectivePrefillPlanner(
        SelectivePrefillPlannerConfig(
            tokenizer_name_or_path=tokenizer_name_or_path,
            server_base_url=base_url,
            served_model_name=model,
            trust_remote_code=trust_remote_code,
        )
    )
    return planner.plan(
        reference_prompt=reference_prompt,
        target_prompt=target_prompt,
    )


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout_s: float,
    http_debug_path: Optional[Path] = None,
    request_context: Optional[dict[str, Any]] = None,
) -> urllib.response.addinfourl:
    """POST JSON to an OpenAI-compatible endpoint."""

    data = json.dumps(payload).encode("utf-8")
    _append_http_debug(
        http_debug_path,
        HTTPRequestDebug(
            phase="request_start",
            url=url,
            method="POST",
            payload_keys=sorted(payload.keys()),
            payload_size_bytes=len(data),
            request_context=request_context,
        ),
    )
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        return urllib.request.urlopen(request, timeout=timeout_s)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        debug = HTTPRequestDebug(
            phase="http_error",
            url=url,
            method="POST",
            payload_keys=sorted(payload.keys()),
            payload_size_bytes=len(data),
            response_status=int(exc.code),
            response_headers={key: value for key, value in exc.headers.items()},
            response_body_prefix=body[:500],
            request_context=request_context,
            exception_repr=repr(exc),
        )
        _append_http_debug(http_debug_path, debug)
        raise HTTPRequestError(
            "request failed: method=POST url=%s status=%s payload_keys=%s "
            "body_prefix=%r"
            % (url, exc.code, sorted(payload.keys()), body[:200]),
            debug,
        ) from exc
    except urllib.error.URLError as exc:
        debug = HTTPRequestDebug(
            phase="url_error",
            url=url,
            method="POST",
            payload_keys=sorted(payload.keys()),
            payload_size_bytes=len(data),
            request_context=request_context,
            error_reason=repr(exc.reason),
            exception_repr=repr(exc),
        )
        _append_http_debug(http_debug_path, debug)
        raise HTTPRequestError(
            "request failed: method=POST url=%s payload_keys=%s reason=%r"
            % (url, sorted(payload.keys()), exc.reason),
            debug,
        ) from exc


def stream_completion(
    *,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    extra_body: Optional[dict[str, Any]] = None,
    timeout_s: float = 300.0,
    request_endpoint: str = "/v1/completions",
    http_debug_path: Optional[Path] = None,
    request_context: Optional[dict[str, Any]] = None,
) -> RequestMetrics:
    """Send one streaming completion request and measure TTFT."""

    request_payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if extra_body:
        request_payload.update(extra_body)

    start = time.perf_counter()
    wall_start = time.time()
    first_token_time: Optional[float] = None
    first_token_wall_time: Optional[float] = None
    first_stream_event_time: Optional[float] = None
    finish_reason: Optional[str] = None
    chunks: list[str] = []

    response_body_prefix = ""
    try:
        response = post_json(
            base_url.rstrip("/") + request_endpoint,
            request_payload,
            timeout_s=timeout_s,
            http_debug_path=http_debug_path,
            request_context=request_context,
        )

        response_open_time = time.perf_counter()
        response_open_wall_time = time.time()
        with response:
            response_headers = {key: value for key, value in response.headers.items()}
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if len(response_body_prefix) < 500:
                    response_body_prefix += line[: 500 - len(response_body_prefix)]
                if not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    break
                if first_stream_event_time is None:
                    first_stream_event_time = time.perf_counter()
                event_payload = json.loads(data)
                choice = event_payload.get("choices", [{}])[0]
                text = choice.get("text", "")
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice.get("finish_reason"))
                if text and first_token_time is None:
                    first_token_time = time.perf_counter()
                    first_token_wall_time = time.time()
                chunks.append(text)
        _append_http_debug(
            http_debug_path,
            HTTPRequestDebug(
                phase="response_complete",
                url=base_url.rstrip("/") + request_endpoint,
                method="POST",
                payload_keys=sorted(request_payload.keys()),
                payload_size_bytes=len(json.dumps(request_payload).encode("utf-8")),
                response_status=int(getattr(response, "status", response.getcode())),
                response_headers=response_headers,
                response_body_prefix=response_body_prefix[:500],
                request_context=request_context,
            ),
        )
    except Exception as exc:
        if not isinstance(exc, HTTPRequestError):
            _append_http_debug(
                http_debug_path,
                HTTPRequestDebug(
                    phase="request_exception",
                    url=base_url.rstrip("/") + request_endpoint,
                    method="POST",
                    payload_keys=sorted(request_payload.keys()),
                    payload_size_bytes=len(json.dumps(request_payload).encode("utf-8")),
                    response_body_prefix=response_body_prefix[:500] or None,
                    request_context=request_context,
                    exception_repr=repr(exc),
                ),
            )
        raise

    end = time.perf_counter()
    return RequestMetrics(
        ttft_ms=(
            None if first_token_time is None else (first_token_time - start) * 1000.0
        ),
        total_ms=(end - start) * 1000.0,
        text="".join(chunks),
        response_open_ms=(response_open_time - start) * 1000.0,
        first_stream_event_ms=(
            None
            if first_stream_event_time is None
            else (first_stream_event_time - start) * 1000.0
        ),
        post_headers_to_first_token_ms=(
            None
            if first_token_time is None
            else (first_token_time - response_open_time) * 1000.0
        ),
        request_wall_start_s=wall_start,
        response_open_wall_s=response_open_wall_time,
        first_token_wall_s=first_token_wall_time,
        finish_reason=finish_reason,
    )


def _append_http_debug(
    path: Optional[Path],
    debug: HTTPRequestDebug,
) -> None:
    """Append one HTTP debug record as jsonl when requested."""

    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "phase": debug.phase,
        "url": debug.url,
        "method": debug.method,
        "payload_keys": debug.payload_keys,
        "payload_size_bytes": debug.payload_size_bytes,
        "response_status": debug.response_status,
        "response_headers": debug.response_headers,
        "response_body_prefix": debug.response_body_prefix,
        "request_context": debug.request_context,
        "error_reason": debug.error_reason,
        "exception_repr": debug.exception_repr,
        "wall_time_s": time.time(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_new_log_text(log_path: Optional[Path], start_offset: int) -> tuple[str, int]:
    """Read log text appended after start_offset."""

    if log_path is None or not log_path.exists():
        return "", start_offset
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return text[start_offset:], len(text)


def parse_selective_prefill_records(log_text: str) -> list[SelectivePrefillLogRecord]:
    """Parse selective prefill records from vLLM/LMCache logs."""

    records: list[SelectivePrefillLogRecord] = []
    for match in SELECTIVE_PREFILL_RE.finditer(log_text):
        records.append(
            SelectivePrefillLogRecord(
                total_prompt_tokens=int(match.group("total")),
                covered_prefix_tokens=int(match.group("covered")),
                actual_prefill_tokens=int(match.group("actual")),
                fallback_reason=match.group("fallback").strip(),
                req_id=match.group("req_id"),
            )
        )
    return records


def _strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def _parse_server_time_s(line: str) -> Optional[float]:
    match = SERVER_TS_RE.search(line)
    if match is None:
        return None
    parsed = datetime.datetime.strptime(match.group("ts"), "%Y-%m-%d %H:%M:%S,%f")
    return parsed.timestamp()


def _parse_python_log_value(raw: Optional[str]) -> Any:
    if raw is None:
        return None
    text = raw.strip()
    if text == "None":
        return None
    if text in {"True", "False"}:
        return text == "True"
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return text


def _extract_log_field(body: str, key: str, next_key: str) -> Optional[str]:
    pattern = rf"{re.escape(key)}=(.*?), {re.escape(next_key)}="
    match = re.search(pattern, body)
    if match is None:
        return None
    return match.group(1).strip()


def parse_selective_execution_plan_records(
    log_text: str,
) -> list[SelectivePrefillExecutionPlanRecord]:
    """Parse selective execution-plan profiling fields from logs."""

    records: list[SelectivePrefillExecutionPlanRecord] = []
    for raw_line in log_text.splitlines():
        line = _strip_ansi(raw_line)
        marker = "External selective prefill execution plan:"
        if marker not in line:
            continue
        req_match = re.search(r"\[req_id=(?P<req_id>[^\]]+)\]", line)
        body = line.split(marker, 1)[1].strip()
        try:
            bootstrap_tokens = int(
                re.search(r"bootstrap_compute_tokens=(?P<value>\d+)", body).group(
                    "value"
                )
            )
            recompute_tokens = int(
                re.search(r"recompute_prefill_tokens=(?P<value>\d+)", body).group(
                    "value"
                )
            )
        except AttributeError:
            continue
        raw_execution_windows = (
            _extract_log_field(
                body,
                "execution_windows",
                "batched_execution_windows",
            )
            or _extract_log_field(body, "execution_windows", "active_execution_window")
        )
        raw_batched_execution_windows = _extract_log_field(
            body,
            "batched_execution_windows",
            "execution_batching_mode",
        )
        raw_execution_batch_count = re.search(
            r"execution_batch_count=(?P<value>\d+)",
            body,
        )
        raw_execution_batch_overhead = re.search(
            r"execution_batch_fused_token_overhead=(?P<value>\d+)",
            body,
        )
        records.append(
            SelectivePrefillExecutionPlanRecord(
                req_id=req_match.group("req_id") if req_match else None,
                server_time_s=_parse_server_time_s(line),
                execution_windows=_parse_python_log_value(
                    raw_execution_windows
                ),
                batched_execution_windows=_parse_python_log_value(
                    raw_batched_execution_windows
                ),
                execution_batching_mode=str(
                    _extract_log_field(
                        body,
                        "execution_batching_mode",
                        "execution_batch_count",
                    )
                    or "none"
                ),
                execution_batch_count=(
                    int(raw_execution_batch_count.group("value"))
                    if raw_execution_batch_count is not None
                    else 0
                ),
                execution_batch_fused_token_overhead=(
                    int(raw_execution_batch_overhead.group("value"))
                    if raw_execution_batch_overhead is not None
                    else 0
                ),
                active_execution_window=_parse_python_log_value(
                    _extract_log_field(
                        body,
                        "active_execution_window",
                        "compatibility_flush_windows",
                    )
                ),
                execution_mode=str(
                    _extract_log_field(body, "execution_mode", "execution_fallback_reason")
                    or ""
                ),
                execution_fallback_reason=_parse_python_log_value(
                    _extract_log_field(
                        body,
                        "execution_fallback_reason",
                        "execution_skip_prefix_tokens",
                    )
                ),
                decode_bootstrap_windows=_parse_python_log_value(
                    _extract_log_field(
                        body,
                        "decode_bootstrap_windows",
                        "active_decode_bootstrap_window",
                    )
                ),
                active_decode_bootstrap_window=_parse_python_log_value(
                    _extract_log_field(
                        body,
                        "active_decode_bootstrap_window",
                        "decode_bootstrap_required",
                    )
                ),
                bootstrap_only_flush=bool(
                    _parse_python_log_value(
                        _extract_log_field(
                            body,
                            "bootstrap_only_flush",
                            "recompute_prefill_tokens",
                        )
                    )
                ),
                recompute_prefill_tokens=recompute_tokens,
                bootstrap_compute_tokens=bootstrap_tokens,
                followup_iterations_collapsed=int(
                    re.search(
                        r"followup_iterations_collapsed=(?P<value>\d+)",
                        body,
                    ).group("value")
                )
                if re.search(
                    r"followup_iterations_collapsed=(?P<value>\d+)",
                    body,
                )
                else 0,
                zero_prefill_short_circuit_count=int(
                    re.search(
                        r"zero_prefill_short_circuit_count=(?P<value>\d+)",
                        body,
                    ).group("value")
                )
                if re.search(
                    r"zero_prefill_short_circuit_count=(?P<value>\d+)",
                    body,
                )
                else 0,
                scheduler_advance_collapsed_tokens=int(
                    re.search(
                        r"scheduler_advance_collapsed_tokens=(?P<value>\d+)",
                        body,
                    ).group("value")
                )
                if re.search(
                    r"scheduler_advance_collapsed_tokens=(?P<value>\d+)",
                    body,
                )
                else 0,
                bootstrap_followup_collapsed=bool(
                    _parse_python_log_value(
                        re.search(
                            r"bootstrap_followup_collapsed=(?P<value>True|False)",
                            body,
                        ).group("value")
                    )
                )
                if re.search(
                    r"bootstrap_followup_collapsed=(?P<value>True|False)",
                    body,
                )
                else False,
            )
        )
    return records


def parse_selective_server_profile_records(
    log_text: str,
) -> list[SelectivePrefillServerProfileRecord]:
    """Parse selective wrapper profiling records from logs."""

    records: list[SelectivePrefillServerProfileRecord] = []
    pattern = re.compile(
        r"Selective prefill wrapper profiling: target=(?P<target>\S+) "
        r"runner_class=(?P<runner>\S+) req_ids=(?P<req_ids>\[[^\]]*\]) "
        r"build_connector_meta_ms=(?P<build>[0-9.]+) "
        r"attach_metadata_ms=(?P<attach>[0-9.]+) "
        r"selective_cut_ms=(?P<cut>[0-9.]+) "
        r"total_wrapper_ms=(?P<total>[0-9.]+) "
        r"has_request_metadata=(?P<has>True|False)"
    )
    for raw_line in log_text.splitlines():
        line = _strip_ansi(raw_line)
        match = pattern.search(line)
        if match is None:
            continue
        req_ids = _parse_python_log_value(match.group("req_ids"))
        if not isinstance(req_ids, list):
            req_ids = []
        records.append(
            SelectivePrefillServerProfileRecord(
                req_ids=[str(req_id) for req_id in req_ids],
                server_time_s=_parse_server_time_s(line),
                target=match.group("target"),
                runner_class=match.group("runner"),
                build_connector_meta_ms=float(match.group("build")),
                attach_metadata_ms=float(match.group("attach")),
                selective_cut_ms=float(match.group("cut")),
                wrapper_total_ms=float(match.group("total")),
                has_request_metadata=match.group("has") == "True",
            )
        )
    return records


def parse_selective_short_circuit_records(
    log_text: str,
) -> list[SelectivePrefillShortCircuitRecord]:
    """Parse selective follow-up short-circuit profiling records from logs."""

    records: list[SelectivePrefillShortCircuitRecord] = []
    pattern = re.compile(
        r"Selective prefill follow-up short-circuit: target=(?P<target>\S+) "
        r"runner_class=(?P<runner>\S+) req_ids=(?P<req_ids>\[[^\]]*\]) "
        r"zero_prefill_short_circuit_count=(?P<zero>\d+) "
        r"state_only_followup_collapsed=(?P<state>True|False) "
        r"scheduler_advance_collapsed_tokens=(?P<advance>\d+) "
        r"bootstrap_followup_collapsed=(?P<bootstrap>True|False) "
        r"final_followup_iterations=(?P<final>\d+) "
        r"completion_tokens=(?P<completion>\d+)"
    )
    for raw_line in log_text.splitlines():
        line = _strip_ansi(raw_line)
        match = pattern.search(line)
        if match is None:
            continue
        req_ids = _parse_python_log_value(match.group("req_ids"))
        if not isinstance(req_ids, list):
            req_ids = []
        records.append(
            SelectivePrefillShortCircuitRecord(
                req_ids=[str(req_id) for req_id in req_ids],
                server_time_s=_parse_server_time_s(line),
                target=match.group("target"),
                runner_class=match.group("runner"),
                zero_prefill_short_circuit_count=int(match.group("zero")),
                state_only_followup_collapsed=match.group("state") == "True",
                scheduler_advance_collapsed_tokens=int(match.group("advance")),
                bootstrap_followup_collapsed=match.group("bootstrap") == "True",
                final_followup_iterations=int(match.group("final")),
                completion_tokens=int(match.group("completion")),
            )
        )
    return records


def parse_selective_wrapper_noise_records(
    log_text: str,
) -> list[SelectivePrefillWrapperNoiseRecord]:
    """Parse selective wrapper-noise skip records from logs."""

    records: list[SelectivePrefillWrapperNoiseRecord] = []
    pattern = re.compile(
        r"Selective prefill wrapper noise skipped: target=(?P<target>\S+) "
        r"runner_class=(?P<runner>\S+) req_ids=(?P<req_ids>\[[^\]]*\]) "
        r"reason=(?P<reason>\S+) "
        r"metadata_less_wrapper_entries=(?P<meta>\d+) "
        r"skipped_wrapper_noise_count=(?P<skip_wrapper>\d+) "
        r"skipped_profile_noise_count=(?P<skip_profile>\d+) "
        r"bootstrap_execution_count=(?P<bootstrap>\d+) "
        r"real_execution_window_count=(?P<real>\d+) "
        r"non_execution_wrapper_entries=(?P<nonexec>\d+)"
    )
    for raw_line in log_text.splitlines():
        line = _strip_ansi(raw_line)
        match = pattern.search(line)
        if match is None:
            continue
        req_ids = _parse_python_log_value(match.group("req_ids"))
        if not isinstance(req_ids, list):
            req_ids = []
        records.append(
            SelectivePrefillWrapperNoiseRecord(
                req_ids=[str(req_id) for req_id in req_ids],
                server_time_s=_parse_server_time_s(line),
                target=match.group("target"),
                runner_class=match.group("runner"),
                reason=match.group("reason"),
                metadata_less_wrapper_entries=int(match.group("meta")),
                skipped_wrapper_noise_count=int(match.group("skip_wrapper")),
                skipped_profile_noise_count=int(match.group("skip_profile")),
                bootstrap_execution_count=int(match.group("bootstrap")),
                real_execution_window_count=int(match.group("real")),
                non_execution_wrapper_entries=int(match.group("nonexec")),
            )
        )
    return records


def select_primary_prefill_records(
    records: list[SelectivePrefillLogRecord],
) -> list[SelectivePrefillLogRecord]:
    """Return the first valid prefill-main record for each request."""

    primary_records: list[SelectivePrefillLogRecord] = []
    seen_req_ids: set[str] = set()
    fallback_index = 0
    for record in records:
        if not record.is_primary_prefill_record:
            continue
        req_id = record.req_id
        if req_id is None:
            req_id = f"__record_{fallback_index}"
            fallback_index += 1
        if req_id in seen_req_ids:
            continue
        seen_req_ids.add(req_id)
        primary_records.append(record)
    return primary_records
