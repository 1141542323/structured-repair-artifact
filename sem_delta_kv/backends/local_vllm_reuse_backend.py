# SPDX-License-Identifier: Apache-2.0

from typing import Any, Optional

from .openai_service_backend import ServiceResult

try:
    from ..runtime.executor import ReuseExecutor
    from ..runtime.reuse_plan import ReuseExecutionPlan, ReusePlan
except ImportError:  # pragma: no cover - top-level execution fallback
    from runtime.executor import ReuseExecutor
    from runtime.reuse_plan import ReuseExecutionPlan, ReusePlan


class LocalVLLMReuseBackend:
    """Backend that runs the local smoke executor before falling back to service generation.

    This backend does not claim to bypass the model service prefill path. It exists to
    validate that planner outputs can be converted into a concrete reuse execution record.
    The actual text generation still comes from the fallback backend unless a future real
    executor is plugged in.
    """

    supports_reuse_execution = True

    def __init__(
        self,
        executor: ReuseExecutor,
        fallback_backend: Optional[Any] = None,
    ):
        self.executor = executor
        self.fallback_backend = fallback_backend

    def generate(
        self,
        prompt: str,
        request_id: Optional[str] = None,
        reuse_plan: Optional[ReusePlan] = None,
        **kwargs: Any,
    ) -> ServiceResult:
        execution_result = None
        executor_error = None

        if reuse_plan is not None:
            try:
                execution_result = self.executor.run(
                    reuse_plan=reuse_plan,
                    current_prompt=prompt,
                    request_id=request_id or reuse_plan.request_id or "unknown_request",
                    layer=int(kwargs.get("layer", 0)),
                )
            except Exception as exc:  # pragma: no cover - defensive smoke fallback
                executor_error = repr(exc)

        if self.fallback_backend is not None:
            base_result = self.fallback_backend.generate(prompt)
        else:
            base_result = ServiceResult(
                output_text="",
                latency_sec=0.0,
                raw_response={},
                ok=executor_error is None,
                error=executor_error,
            )

        raw_response = dict(base_result.raw_response)
        if execution_result is not None:
            raw_response["reuse_execution"] = execution_result
        if executor_error is not None:
            raw_response["reuse_execution_error"] = executor_error

        ok = bool(base_result.ok and executor_error is None)
        error = executor_error or base_result.error
        return ServiceResult(
            output_text=base_result.output_text,
            latency_sec=base_result.latency_sec,
            raw_response=raw_response,
            ok=ok,
            error=error,
        )

    def execute(self, request_context: Any) -> dict[str, Any]:
        """Run the benchmark adapter entrypoint expected by real benchmarks.

        Args:
            request_context: Dict-like or object-like context produced by
                ``run_real_sem_delta_benchmark.py``.

        Returns:
            A payload using the benchmark backend contract.
        """
        request = _ctx_get(request_context, "request")
        planning = _ctx_get(request_context, "planning")
        reference_item = _ctx_get(request_context, "reference_item")

        prompt = _ctx_get(request_context, "prompt")
        if prompt is None and request is not None:
            prompt = _ctx_get(request, "prompt", "")
        request_id = _ctx_get(request_context, "request_id")
        if request_id is None and request is not None:
            request_id = _ctx_get(request, "request_id")

        self._register_reference_item(reference_item)
        reuse_plan = _ctx_get(request_context, "reuse_plan")
        if reuse_plan is None:
            reuse_plan = self._build_reuse_plan(
                request_id=request_id,
                planning=planning,
                reference_item=reference_item,
            )

        result = self.generate(
            prompt=str(prompt or ""),
            request_id=request_id,
            reuse_plan=reuse_plan,
            layer=int(_ctx_get(request_context, "layer", 0)),
        )

        safe_raw = _json_safe(result.raw_response)
        completion = result.output_text or ""
        reuse_execution_error = (
            safe_raw.get("reuse_execution_error")
            if isinstance(safe_raw, dict)
            else None
        )

        status = (
            "ok"
            if completion != "" and reuse_execution_error is None
            else "error"
        )
        total_ms = result.latency_sec * 1000.0 if completion != "" else None

        payload: dict[str, Any] = {
            "status": status,
            "ok": status == "ok",
            "backend_ok": status == "ok",
            "error": str(result.error) if result.error is not None else None,
            "completion_text": completion,
            "output_text": completion,
            "text": completion,
            "generated_text": completion,
            "generated_completion": completion,
            "completion": completion,
            "latency_sec": result.latency_sec,
            "latency_ms": result.latency_sec * 1000.0,
            "total_generate_ms": total_ms,
            "sem_delta_prefill_ms": None,
            "sem_delta_total_ms": total_ms,
            "generated_token_count": 0,
            "raw_response": safe_raw,
            "reuse_execution": safe_raw.get("reuse_execution")
            if isinstance(safe_raw, dict)
            else None,
            "reuse_execution_error": reuse_execution_error,
        }

        payload["extra"] = {
            "raw_response": safe_raw,
            "has_reuse_plan": reuse_plan is not None,
            "backend_error": str(result.error) if result.error is not None else None,
            "reuse_execution": payload["reuse_execution"],
            "reuse_execution_error": payload["reuse_execution_error"],
        }

        return _json_safe(payload)

    def _register_reference_item(self, reference_item: Any) -> None:
        if reference_item is None or self.executor.reference_store is None:
            return
        reference_store = self.executor.reference_store
        if not hasattr(reference_store, "add"):
            return

        request = _ctx_get(reference_item, "request")
        request_id = _ctx_get(reference_item, "request_id")
        if request_id is None and request is not None:
            request_id = _ctx_get(request, "request_id")
        if request_id is None:
            return

        try:
            from ..adapters.reference_retrieval_adapter import HistoryItem
        except ImportError:  # pragma: no cover - top-level execution fallback
            from adapters.reference_retrieval_adapter import HistoryItem

        reference_store.add(
            HistoryItem(
                request_index=int(_ctx_get(request, "index", -1)),
                request_id=str(request_id),
                prompt=str(_ctx_get(request, "prompt", "")),
                token_ids=list(_ctx_get(reference_item, "token_ids", [])),
                prompt_embedding=_ctx_get(reference_item, "prompt_embedding"),
                metadata={
                    "token_embeddings": _ctx_get(reference_item, "token_embeddings"),
                    "request": request,
                },
            )
        )

    @staticmethod
    def _build_reuse_plan(
        request_id: Optional[str],
        planning: Any,
        reference_item: Any,
    ) -> Optional[ReuseExecutionPlan | ReusePlan]:
        if planning is None or reference_item is None:
            return None

        alignment = _ctx_get(planning, "alignment_result")
        schedule = _ctx_get(planning, "schedule_result")
        if alignment is None:
            return None

        request = _ctx_get(reference_item, "request")
        ref_request_id = _ctx_get(reference_item, "request_id")
        if ref_request_id is None and request is not None:
            ref_request_id = _ctx_get(request, "request_id")

        execution_plan = _ctx_get(schedule, "execution_plan")
        if execution_plan is not None:
            if getattr(execution_plan, "request_id", None) is None:
                execution_plan.request_id = request_id
            if getattr(execution_plan, "ref_request_id", None) is None:
                execution_plan.ref_request_id = ref_request_id
            return execution_plan

        selection_result = _ctx_get(planning, "selection_result")
        if selection_result is None:
            layers = list(_ctx_get(schedule, "layers", []) or [])
            if layers:
                selection_result = _ctx_get(layers[-1], "selection_result")
        if selection_result is not None:
            return ReuseExecutionPlan.from_alignment_and_selection(
                alignment_result=alignment,
                selection_result=selection_result,
                request_id=request_id,
                ref_request_id=ref_request_id,
                metadata={"source": "local_vllm_reuse_backend"},
            )

        target_len = int(_ctx_get(alignment, "target_len", 0))
        match_map = list(_ctx_get(alignment, "match_map", []) or [])
        if target_len <= 0 or not match_map:
            return None

        recompute_mask = list(_ctx_get(schedule, "final_recompute_mask", []) or [])
        if len(recompute_mask) < target_len:
            mismatch_mask = list(_ctx_get(alignment, "mismatch_mask", []) or [])
            recompute_mask.extend(
                bool(mismatch_mask[i]) if i < len(mismatch_mask) else True
                for i in range(len(recompute_mask), target_len)
            )
        recompute_mask = [bool(x) for x in recompute_mask[:target_len]]

        reuse_mask = [
            idx < len(match_map) and int(match_map[idx]) >= 0 and not recompute_mask[idx]
            for idx in range(target_len)
        ]
        old_to_new = {
            int(ref_idx): idx
            for idx, ref_idx in enumerate(match_map[:target_len])
            if int(ref_idx) >= 0
        }

        match_scores = [
            float(score)
            for score in list(_ctx_get(alignment, "match_scores", []) or [])
            if float(score) >= 0
        ]
        confidence = (
            sum(match_scores) / len(match_scores)
            if match_scores
            else float(_ctx_get(alignment, "matched_ratio", lambda: 1.0)())
            if callable(_ctx_get(alignment, "matched_ratio"))
            else 1.0
        )

        return ReusePlan(
            request_id=request_id,
            ref_request_id=ref_request_id,
            old_to_new_map=old_to_new,
            reuse_mask=reuse_mask,
            recompute_mask=recompute_mask,
            confidence=float(confidence),
            metadata={
                "source": "run_real_sem_delta_benchmark",
                "target_len": target_len,
            },
        )


def _cfg_get(config: Any, *names: str, default: Any = None) -> Any:
    if config is None:
        return default
    for name in names:
        if isinstance(config, dict) and name in config:
            return config[name]
        if hasattr(config, name):
            return getattr(config, name)
    return default


def _ctx_get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return _summarize_arraylike(obj)
    if hasattr(obj, "tolist"):
        try:
            return _json_safe(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        try:
            return _json_safe(vars(obj))
        except Exception:
            pass
    return repr(obj)


def _summarize_arraylike(obj: Any) -> dict[str, Any]:
    summary = {
        "type": type(obj).__name__,
        "shape": _json_safe(getattr(obj, "shape", None)),
        "dtype": str(getattr(obj, "dtype", None)),
    }
    if hasattr(obj, "size"):
        try:
            summary["size"] = int(obj.size)
        except Exception:
            pass
    if hasattr(obj, "ndim"):
        try:
            summary["ndim"] = int(obj.ndim)
        except Exception:
            pass
    return summary


def create_backend(*args: Any, **kwargs: Any) -> LocalVLLMReuseBackend:
    """Build the local reuse backend for benchmark factory loading."""

    config = kwargs.get("config")

    try:
        from ..adapters.reference_retrieval_adapter import ReferenceStore
        from ..runtime.cache_index import KVIndex
        from ..runtime.decode_recompute import DecodeRecompute
        from ..runtime.executor import ReuseExecutor
        from ..runtime.kv_fuser import KVFuser
        from ..runtime.kv_gather import KVGather
    except ImportError:  # pragma: no cover - top-level execution fallback
        from adapters.reference_retrieval_adapter import ReferenceStore
        from runtime.cache_index import KVIndex
        from runtime.decode_recompute import DecodeRecompute
        from runtime.executor import ReuseExecutor
        from runtime.kv_fuser import KVFuser
        from runtime.kv_gather import KVGather

    reference_store = kwargs.get("reference_store")
    if reference_store is None:
        reference_store = ReferenceStore()

    cache_index = kwargs.get("cache_index")
    if cache_index is None:
        cache_index = KVIndex(reference_store=reference_store)

    kv_gather = kwargs.get("kv_gather")
    if kv_gather is None:
        kv_gather = KVGather()

    decode_recompute = kwargs.get("decode_recompute")
    if decode_recompute is None:
        decode_recompute = DecodeRecompute()

    kv_fuser = kwargs.get("kv_fuser")
    if kv_fuser is None:
        kv_fuser = KVFuser()

    executor = kwargs.get("executor")
    if executor is None:
        executor = ReuseExecutor(
            cache_index=cache_index,
            kv_gather=kv_gather,
            decode_recompute=decode_recompute,
            kv_fuser=kv_fuser,
            reference_store=reference_store,
        )

    fallback_backend = kwargs.get("fallback_backend")
    if fallback_backend is None:
        try:
            from .openai_service_backend import OpenAIServiceBackend
        except ImportError:  # pragma: no cover - top-level execution fallback
            from backends.openai_service_backend import OpenAIServiceBackend

        fallback_backend = OpenAIServiceBackend(
            base_url=kwargs.get(
                "base_url",
                _cfg_get(
                    config,
                    "base_url",
                    "api_base",
                    "service_base_url",
                    default="http://127.0.0.1:8001/v1",
                ),
            ),
            endpoint=kwargs.get(
                "endpoint",
                _cfg_get(config, "endpoint", default="/chat/completions"),
            ),
            model_name=kwargs.get(
                "model_name",
                kwargs.get(
                    "model",
                    _cfg_get(
                        config,
                        "model_name",
                        "model_name_or_path",
                        "model",
                        default="Qwen3-32B",
                    ),
                ),
            ),
            temperature=kwargs.get(
                "temperature",
                _cfg_get(config, "temperature", default=0.0),
            ),
            max_tokens=kwargs.get(
                "max_tokens",
                _cfg_get(config, "max_tokens", default=256),
            ),
            timeout=kwargs.get(
                "timeout",
                _cfg_get(config, "timeout", default=600),
            ),
        )

    return LocalVLLMReuseBackend(
        executor=executor,
        fallback_backend=fallback_backend,
    )
