# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from inspect import signature
from typing import Any, Dict, List, Optional, Sequence

try:
    from matcher.aligner import AlignmentResult
    from runtime.kv_fuser import KVFuser, KVFuserConfig, KVFusionPlan
    from runtime.reuse_plan import ReuseExecutionPlan
    from selector.cacheblend_selector import SelectionResult
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import AlignmentResult
    from ..runtime.kv_fuser import KVFuser, KVFuserConfig, KVFusionPlan
    from ..runtime.reuse_plan import ReuseExecutionPlan
    from ..selector.cacheblend_selector import SelectionResult


@dataclass
class RuntimeSchedulerConfig:
    num_layers: int
    update_prev_layer_mask: bool = True


@dataclass
class LayerSchedule:
    layer_idx: int
    selection_result: SelectionResult
    fusion_plan: KVFusionPlan
    inherited_prev_layer_mask: Optional[List[bool]] = None
    stats: Dict[str, float] = field(default_factory=dict)


@dataclass
class RuntimeScheduleResult:
    layers: List[LayerSchedule]
    final_recompute_mask: List[bool]
    execution_plan: Optional[ReuseExecutionPlan] = None
    stats: Dict[str, float] = field(default_factory=dict)


class RuntimeScheduler:
    def __init__(
        self,
        config: RuntimeSchedulerConfig,
        kv_fuser: Optional[KVFuser] = None,
    ):
        self.config = config
        self.kv_fuser = kv_fuser or KVFuser(KVFuserConfig())

    def schedule(
        self,
        alignment_result: AlignmentResult,
        selector: Any,
        attention_importance: Optional[Any] = None,
        value_deviation: Optional[Any] = None,
        request_id: Optional[str] = None,
        ref_request_id: Optional[str] = None,
    ) -> RuntimeScheduleResult:
        layers: List[LayerSchedule] = []
        prev_layer_mask: Optional[List[bool]] = None

        for layer_idx in range(self.config.num_layers):
            select_kwargs = self._build_selector_kwargs(
                selector=selector,
                alignment_result=alignment_result,
                prev_layer_mask=prev_layer_mask,
                attention_importance=self._resolve_layer_signal(attention_importance, layer_idx),
                value_deviation=self._resolve_layer_signal(value_deviation, layer_idx),
            )
            selection_result = selector.select(**select_kwargs)
            fusion_plan = self.kv_fuser.build_plan(alignment_result, selection_result)

            layer_stats = {
                **selection_result.stats,
                **{f"fusion_{k}": v for k, v in fusion_plan.stats.items()},
            }
            layers.append(
                LayerSchedule(
                    layer_idx=layer_idx,
                    selection_result=selection_result,
                    fusion_plan=fusion_plan,
                    inherited_prev_layer_mask=list(prev_layer_mask) if prev_layer_mask is not None else None,
                    stats=layer_stats,
                )
            )

            if self.config.update_prev_layer_mask:
                prev_layer_mask = list(selection_result.recompute_mask)

        final_recompute_mask = list(layers[-1].selection_result.recompute_mask) if layers else []
        avg_recompute_ratio = (
            sum(layer.selection_result.recompute_ratio() for layer in layers) / len(layers)
            if layers else 0.0
        )
        stats = {
            "num_layers": float(len(layers)),
            "avg_recompute_ratio": float(avg_recompute_ratio),
        }
        execution_plan = self._build_execution_plan(
            alignment_result=alignment_result,
            layers=layers,
            request_id=request_id,
            ref_request_id=ref_request_id,
        )
        return RuntimeScheduleResult(
            layers=layers,
            final_recompute_mask=final_recompute_mask,
            execution_plan=execution_plan,
            stats=stats,
        )

    @staticmethod
    def _build_selector_kwargs(
        selector: Any,
        alignment_result: AlignmentResult,
        prev_layer_mask: Optional[Sequence[bool]],
        attention_importance: Optional[Any],
        value_deviation: Optional[Any],
    ) -> Dict[str, Any]:
        sig = signature(selector.select)
        allowed = set(sig.parameters.keys())
        kwargs: Dict[str, Any] = {}
        if "alignment_result" in allowed:
            kwargs["alignment_result"] = alignment_result
        if prev_layer_mask is not None and "prev_layer_mask" in allowed:
            kwargs["prev_layer_mask"] = prev_layer_mask
        if attention_importance is not None and "attention_importance" in allowed:
            kwargs["attention_importance"] = attention_importance
        if value_deviation is not None and "value_deviation" in allowed:
            kwargs["value_deviation"] = value_deviation
        return kwargs

    def _resolve_layer_signal(self, signal: Optional[Any], layer_idx: int) -> Optional[Any]:
        if signal is None:
            return None
        if hasattr(signal, "ndim") and getattr(signal, "ndim") is not None:
            ndim = int(signal.ndim)
            if ndim >= 2 and signal.shape[0] == self.config.num_layers:
                return signal[layer_idx]
            return signal
        if isinstance(signal, Sequence) and len(signal) == self.config.num_layers:
            first = signal[0]
            if isinstance(first, Sequence) and not isinstance(first, (str, bytes)):
                return signal[layer_idx]
        return signal

    @staticmethod
    def _build_execution_plan(
        alignment_result: AlignmentResult,
        layers: Sequence[LayerSchedule],
        request_id: Optional[str],
        ref_request_id: Optional[str],
    ) -> Optional[ReuseExecutionPlan]:
        if not layers:
            return None

        final_selection = layers[-1].selection_result
        layer_policy = {
            "num_layers": len(layers),
            "per_layer_recompute_indices": [
                list(layer.selection_result.selected_indices) for layer in layers
            ],
            "selection_mode": "scheduled",
        }
        return ReuseExecutionPlan.from_alignment_and_selection(
            alignment_result=alignment_result,
            selection_result=final_selection,
            request_id=request_id,
            ref_request_id=ref_request_id,
            layer_policy=layer_policy,
            metadata={"source": "RuntimeScheduler.schedule"},
        )


if __name__ == "__main__":
    from matcher.aligner import AlignmentConfig, TokenAligner, semantic_list_to_dict, spans_to_exact_matches
    from selector.hybrid_selector import HybridSelector, HybridSelectorConfig

    target_tokens = [101, 11, 12, 13, 21, 22, 23, 24, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 77, 888]

    exact_spans = spans_to_exact_matches([(0, 0, 4), (5, 5, 2)])
    semantic_candidates = semantic_list_to_dict([(4, 4, 0.62), (7, 7, 0.55)])

    aligner = TokenAligner(AlignmentConfig(min_semantic_score=0.50, query_prefix_len=1))
    alignment = aligner.align(target_tokens, ref_tokens, exact_spans, semantic_candidates)

    selector = HybridSelector(HybridSelectorConfig(combine_mode="weighted_sum", selection_mode="topk", top_k=4))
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
    for layer in schedule.layers:
        print(layer.layer_idx, layer.selection_result.selected_indices, layer.fusion_plan.reusable_segments)
