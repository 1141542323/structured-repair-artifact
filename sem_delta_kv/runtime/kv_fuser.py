# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from matcher.aligner import AlignmentResult
    from runtime.cache_index import KVBlockMetadata
    from runtime.reuse_plan import ReuseExecutionPlan
except ImportError:  # pragma: no cover - package execution fallback
    from ..matcher.aligner import AlignmentResult
    from .cache_index import KVBlockMetadata
    from .reuse_plan import ReuseExecutionPlan

SelectionResult = Any

try:
    import torch
except Exception:  # pragma: no cover - torch may be absent
    torch = None


TensorLike = Any


def _is_torch_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _shape(x: TensorLike) -> Tuple[int, ...]:
    return tuple(x.shape)


def _allocate_like(
    ref: TensorLike,
    target_len: int,
    fill_value: float = 0.0,
) -> TensorLike:
    shape = (target_len, *tuple(ref.shape[1:]))
    if _is_torch_tensor(ref):
        return torch.full(shape, fill_value, dtype=ref.dtype, device=ref.device)
    return np.full(shape, fill_value, dtype=ref.dtype)


def _copy_row(dst: TensorLike, dst_idx: int, src: TensorLike, src_idx: int) -> None:
    dst[dst_idx] = src[src_idx]


def _as_bool_list(x: Sequence[bool]) -> List[bool]:
    return [bool(v) for v in x]


def _ranges_to_index_set(ranges: Sequence[Tuple[int, int]]) -> set[int]:
    indices: set[int] = set()
    for start, end in ranges:
        indices.update(range(int(start), int(end)))
    return indices


def _find_source_block(
    blocks: Sequence[KVBlockMetadata],
    ref_idx: int,
) -> Optional[KVBlockMetadata]:
    for block in blocks:
        if int(block.token_start) <= int(ref_idx) < int(block.token_end):
            return block
    return None


@dataclass
class KVFuserConfig:
    fill_value: float = 0.0
    force_unmatched_recompute: bool = True
    validate_shapes: bool = True


@dataclass
class KVFusionPlan:
    target_len: int
    ref_len: int
    reorder_index: List[int]
    copy_mask: List[bool]
    recompute_mask: List[bool]
    reuse_mask: List[bool]
    unresolved_mask: List[bool]
    reusable_segments: List[Tuple[int, int, int]]
    stats: Dict[str, float] = field(default_factory=dict)

    def reusable_ratio(self) -> float:
        if self.target_len == 0:
            return 0.0
        return sum(1 for x in self.copy_mask if x) / self.target_len


@dataclass
class KVFusionResult:
    target_keys: TensorLike
    target_values: TensorLike
    plan: KVFusionPlan
    copied_indices: List[int]
    recomputed_indices: List[int]
    unresolved_indices: List[int]
    stats: Dict[str, float] = field(default_factory=dict)
    registered_blocks: List[KVBlockMetadata] = field(default_factory=list)


class KVFuser:
    def __init__(self, config: Optional[KVFuserConfig] = None):
        self.config = config or KVFuserConfig()

    def build_plan(
        self,
        alignment_result: AlignmentResult,
        selection_result: SelectionResult,
    ) -> KVFusionPlan:
        if alignment_result.target_len != selection_result.target_len:
            raise ValueError(
                f"target_len mismatch: alignment={alignment_result.target_len}, "
                f"selection={selection_result.target_len}"
            )

        n = alignment_result.target_len
        reorder_index = alignment_result.build_reorder_index(fill_value=-1)
        recompute_mask = _as_bool_list(selection_result.recompute_mask)
        if self.config.force_unmatched_recompute:
            recompute_mask = [
                recompute_mask[i] or alignment_result.mismatch_mask[i]
                for i in range(n)
            ]

        copy_mask = [
            (reorder_index[i] >= 0) and (not recompute_mask[i])
            for i in range(n)
        ]
        reuse_mask = list(copy_mask)
        unresolved_mask = [
            (not copy_mask[i]) and (not recompute_mask[i])
            for i in range(n)
        ]

        segments = self._build_reusable_segments(reorder_index, copy_mask)
        stats = {
            "target_len": float(n),
            "ref_len": float(alignment_result.ref_len),
            "copy_tokens": float(sum(copy_mask)),
            "recompute_tokens": float(sum(recompute_mask)),
            "unresolved_tokens": float(sum(unresolved_mask)),
            "copy_ratio": float(sum(copy_mask) / n) if n > 0 else 0.0,
            "num_reusable_segments": float(len(segments)),
        }

        return KVFusionPlan(
            target_len=n,
            ref_len=alignment_result.ref_len,
            reorder_index=reorder_index,
            copy_mask=copy_mask,
            recompute_mask=recompute_mask,
            reuse_mask=reuse_mask,
            unresolved_mask=unresolved_mask,
            reusable_segments=segments,
            stats=stats,
        )

    def build_plan_from_execution_plan(
        self,
        execution_plan: ReuseExecutionPlan,
        ref_len: int,
    ) -> KVFusionPlan:
        """Build a fusion plan directly from ``ReuseExecutionPlan``.

        Args:
            execution_plan: Execution-facing reuse plan.
            ref_len: Reference KV sequence length.

        Returns:
            A ``KVFusionPlan`` whose copy mask is clipped to
            ``runtime_retrieve_ranges``. Planner-only non-prefix reuse ranges
            remain unresolved until the runtime supports arbitrary gather.
        """
        n = execution_plan.target_len
        reorder_index = list(execution_plan.reorder_index)
        recompute_mask = _as_bool_list(execution_plan.recompute_mask)
        runtime_targets = _ranges_to_index_set(execution_plan.runtime_retrieve_ranges)
        copy_mask = [
            idx in runtime_targets
            and reorder_index[idx] >= 0
            and reorder_index[idx] < ref_len
            and not recompute_mask[idx]
            for idx in range(n)
        ]
        unresolved_mask = [
            (not copy_mask[idx]) and (not recompute_mask[idx]) for idx in range(n)
        ]
        reusable_segments = self._build_reusable_segments(reorder_index, copy_mask)
        planner_tokens = sum(
            int(end) - int(start)
            for start, end in execution_plan.planner_reuse_ranges
        )
        runtime_tokens = sum(
            int(end) - int(start)
            for start, end in execution_plan.runtime_retrieve_ranges
        )
        stats = {
            "target_len": float(n),
            "ref_len": float(ref_len),
            "copy_tokens": float(sum(copy_mask)),
            "recompute_tokens": float(sum(recompute_mask)),
            "unresolved_tokens": float(sum(unresolved_mask)),
            "planner_reuse_tokens": float(planner_tokens),
            "runtime_retrieve_tokens": float(runtime_tokens),
            "copy_ratio": float(sum(copy_mask) / n) if n > 0 else 0.0,
            "num_reusable_segments": float(len(reusable_segments)),
        }
        return KVFusionPlan(
            target_len=n,
            ref_len=ref_len,
            reorder_index=reorder_index,
            copy_mask=copy_mask,
            recompute_mask=recompute_mask,
            reuse_mask=list(copy_mask),
            unresolved_mask=unresolved_mask,
            reusable_segments=reusable_segments,
            stats=stats,
        )

    def fuse(
        self,
        ref_keys: TensorLike,
        ref_values: TensorLike,
        alignment_result: AlignmentResult,
        selection_result: SelectionResult,
        recomputed_keys: Optional[TensorLike] = None,
        recomputed_values: Optional[TensorLike] = None,
    ) -> KVFusionResult:
        self._validate_ref_kv(ref_keys, ref_values, alignment_result)
        plan = self.build_plan(alignment_result, selection_result)

        out_k = _allocate_like(ref_keys, plan.target_len, self.config.fill_value)
        out_v = _allocate_like(ref_values, plan.target_len, self.config.fill_value)

        copied_indices: List[int] = []
        for t_idx, do_copy in enumerate(plan.copy_mask):
            if not do_copy:
                continue
            ref_idx = plan.reorder_index[t_idx]
            _copy_row(out_k, t_idx, ref_keys, ref_idx)
            _copy_row(out_v, t_idx, ref_values, ref_idx)
            copied_indices.append(t_idx)

        recomputed_indices, unresolved_indices = self._apply_recomputed_kv(
            out_k=out_k,
            out_v=out_v,
            plan=plan,
            recomputed_keys=recomputed_keys,
            recomputed_values=recomputed_values,
            selected_indices=selection_result.selected_indices,
        )

        stats = {
            **plan.stats,
            "copied_indices": float(len(copied_indices)),
            "recomputed_filled": float(len(recomputed_indices)),
            "still_unresolved": float(len(unresolved_indices)),
        }

        return KVFusionResult(
            target_keys=out_k,
            target_values=out_v,
            plan=plan,
            copied_indices=copied_indices,
            recomputed_indices=recomputed_indices,
            unresolved_indices=unresolved_indices,
            stats=stats,
        )

    def fuse_from_execution_plan(
        self,
        ref_keys: TensorLike,
        ref_values: TensorLike,
        execution_plan: ReuseExecutionPlan,
        recomputed_keys: Optional[TensorLike] = None,
        recomputed_values: Optional[TensorLike] = None,
        ref_blocks: Optional[Sequence[KVBlockMetadata | Dict[str, Any]]] = None,
        request_id: Optional[str] = None,
        layer: int = 0,
    ) -> KVFusionResult:
        """Fuse reference and recomputed KV using an execution plan.

        Args:
            ref_keys: Reference keys with sequence-first layout.
            ref_values: Reference values with sequence-first layout.
            execution_plan: Execution-facing reuse plan.
            recomputed_keys: Optional recomputed keys for selected target
                positions, either compact or target-length layout.
            recomputed_values: Optional recomputed values for selected target
                positions, either compact or target-length layout.
            ref_blocks: Optional source block metadata used to register
                current-request copied spans.
            request_id: Current request identifier for registered blocks.
            layer: Layer index for registered blocks.

        Returns:
            A fused KV result for the current request layout.
        """
        self._validate_ref_kv_for_plan(ref_keys, ref_values)
        plan = self.build_plan_from_execution_plan(
            execution_plan=execution_plan,
            ref_len=int(ref_keys.shape[0]),
        )
        out_k = _allocate_like(ref_keys, plan.target_len, self.config.fill_value)
        out_v = _allocate_like(ref_values, plan.target_len, self.config.fill_value)

        copied_indices: List[int] = []
        for target_idx, do_copy in enumerate(plan.copy_mask):
            if not do_copy:
                continue
            ref_idx = plan.reorder_index[target_idx]
            _copy_row(out_k, target_idx, ref_keys, ref_idx)
            _copy_row(out_v, target_idx, ref_values, ref_idx)
            copied_indices.append(target_idx)

        recomputed_indices, unresolved_indices = self._apply_recomputed_kv(
            out_k=out_k,
            out_v=out_v,
            plan=plan,
            recomputed_keys=recomputed_keys,
            recomputed_values=recomputed_values,
            selected_indices=execution_plan.recompute_indices,
        )
        stats = {
            **plan.stats,
            "copied_indices": float(len(copied_indices)),
            "recomputed_filled": float(len(recomputed_indices)),
            "still_unresolved": float(len(unresolved_indices)),
        }
        registered_blocks = []
        if ref_blocks is not None and request_id is not None:
            registered_blocks = self.build_registered_blocks_from_execution_plan(
                ref_blocks=ref_blocks,
                execution_plan=execution_plan,
                request_id=request_id,
                layer=layer,
            )
        return KVFusionResult(
            target_keys=out_k,
            target_values=out_v,
            plan=plan,
            copied_indices=copied_indices,
            recomputed_indices=recomputed_indices,
            unresolved_indices=unresolved_indices,
            stats=stats,
            registered_blocks=registered_blocks,
        )

    def _validate_ref_kv(
        self,
        ref_keys: TensorLike,
        ref_values: TensorLike,
        alignment_result: AlignmentResult,
    ) -> None:
        if _shape(ref_keys) != _shape(ref_values):
            raise ValueError(
                f"ref key/value shape mismatch: {_shape(ref_keys)} vs {_shape(ref_values)}"
            )
        if len(_shape(ref_keys)) < 1:
            raise ValueError("ref KV must be at least 1D with seq-first layout")
        if (
            self.config.validate_shapes
            and ref_keys.shape[0] != alignment_result.ref_len
        ):
            raise ValueError(
                f"ref seq len={ref_keys.shape[0]} != alignment.ref_len={alignment_result.ref_len}"
            )

    @staticmethod
    def _validate_ref_kv_for_plan(
        ref_keys: TensorLike,
        ref_values: TensorLike,
    ) -> None:
        if _shape(ref_keys) != _shape(ref_values):
            raise ValueError(
                f"ref key/value shape mismatch: {_shape(ref_keys)} vs {_shape(ref_values)}"
            )
        if len(_shape(ref_keys)) < 1:
            raise ValueError("ref KV must be at least 1D with seq-first layout")

    def build_registered_blocks_from_execution_plan(
        self,
        ref_blocks: Sequence[KVBlockMetadata | Dict[str, Any]],
        execution_plan: ReuseExecutionPlan,
        request_id: str,
        layer: int = 0,
    ) -> List[KVBlockMetadata]:
        """Build current-request block metadata for reused spans."""
        normalized_blocks = [
            self._normalize_ref_block(block, layer) for block in ref_blocks
        ]
        if not normalized_blocks:
            return []

        ref_len = max(int(block.token_end) for block in normalized_blocks)
        plan = self.build_plan_from_execution_plan(execution_plan, ref_len=ref_len)
        segments = self._build_copied_block_segments(
            blocks=normalized_blocks,
            execution_plan=execution_plan,
            copy_mask=plan.copy_mask,
        )
        registered_blocks: List[KVBlockMetadata] = []
        for source_block, target_start, target_end, ref_start, ref_end in segments:
            registered_blocks.append(
                KVBlockMetadata(
                    request_id=request_id,
                    layer=int(layer),
                    token_start=target_start,
                    token_end=target_end,
                    block_id=self._target_block_id(
                        source_block,
                        target_start,
                        target_end,
                    ),
                    handle=source_block.handle,
                    kv_cache=self._slice_block_kv_cache(
                        source_block,
                        ref_start,
                        ref_end,
                    ),
                    metadata={
                        "source_ref_request_id": source_block.request_id,
                        "source_block_id": source_block.block_id,
                        "source_token_start": ref_start,
                        "source_token_end": ref_end,
                        "reused_from_handle": source_block.handle is not None,
                        "source_metadata": dict(source_block.metadata),
                    },
                )
            )
        return registered_blocks

    @staticmethod
    def _normalize_ref_block(
        block: KVBlockMetadata | Dict[str, Any],
        layer: int,
    ) -> KVBlockMetadata:
        if isinstance(block, KVBlockMetadata):
            return block
        return KVBlockMetadata(
            request_id=str(block.get("request_id", "")),
            layer=int(block.get("layer", layer)),
            token_start=int(block["token_start"]),
            token_end=int(block["token_end"]),
            block_id=block.get("block_id"),
            handle=block.get("handle"),
            kv_cache=block.get("kv_cache"),
            metadata=dict(block.get("metadata", {})),
        )

    @staticmethod
    def _build_copied_block_segments(
        blocks: Sequence[KVBlockMetadata],
        execution_plan: ReuseExecutionPlan,
        copy_mask: Sequence[bool],
    ) -> List[Tuple[KVBlockMetadata, int, int, int, int]]:
        segments: List[Tuple[KVBlockMetadata, int, int, int, int]] = []
        active_block: Optional[KVBlockMetadata] = None
        active_target_start = 0
        active_target_end = 0
        active_ref_start = 0
        active_ref_end = 0

        def close_active() -> None:
            nonlocal active_block
            if active_block is None:
                return
            segments.append(
                (
                    active_block,
                    active_target_start,
                    active_target_end,
                    active_ref_start,
                    active_ref_end,
                )
            )
            active_block = None

        for target_idx, should_copy in enumerate(copy_mask):
            if not should_copy:
                close_active()
                continue
            ref_idx = int(execution_plan.reorder_index[target_idx])
            source_block = _find_source_block(blocks, ref_idx)
            if source_block is None:
                close_active()
                continue
            if (
                active_block is source_block
                and target_idx == active_target_end
                and ref_idx == active_ref_end
            ):
                active_target_end += 1
                active_ref_end += 1
                continue
            close_active()
            active_block = source_block
            active_target_start = target_idx
            active_target_end = target_idx + 1
            active_ref_start = ref_idx
            active_ref_end = ref_idx + 1

        close_active()
        return segments

    @staticmethod
    def _target_block_id(
        source_block: KVBlockMetadata,
        target_start: int,
        target_end: int,
    ) -> str:
        source_id = source_block.block_id
        if source_id is None:
            source_id = f"{source_block.request_id}:{source_block.token_start}"
        return f"reuse:{source_id}:{target_start}-{target_end}"

    @staticmethod
    def _slice_block_kv_cache(
        source_block: KVBlockMetadata,
        ref_start: int,
        ref_end: int,
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(source_block.kv_cache, dict):
            return source_block.kv_cache

        kv_cache = dict(source_block.kv_cache)
        offset_start = max(0, int(ref_start) - int(source_block.token_start))
        offset_end = max(offset_start, int(ref_end) - int(source_block.token_start))
        token_embeddings = kv_cache.get("token_embeddings")
        if token_embeddings is not None:
            kv_cache["token_embeddings"] = token_embeddings[offset_start:offset_end]
        token_ids = list(kv_cache.get("token_ids", []) or [])
        if token_ids:
            kv_cache["token_ids"] = token_ids[offset_start:offset_end]
        kv_cache["source_token_start"] = ref_start
        kv_cache["source_token_end"] = ref_end
        return kv_cache

    def _apply_recomputed_kv(
        self,
        out_k: TensorLike,
        out_v: TensorLike,
        plan: KVFusionPlan,
        recomputed_keys: Optional[TensorLike],
        recomputed_values: Optional[TensorLike],
        selected_indices: Sequence[int],
    ) -> Tuple[List[int], List[int]]:
        recomputed_indices: List[int] = []
        unresolved_indices: List[int] = []
        compact_index = {t_idx: i for i, t_idx in enumerate(selected_indices)}

        if (recomputed_keys is None) != (recomputed_values is None):
            raise ValueError(
                "recomputed_keys and recomputed_values must be both "
                "provided or both None"
            )

        for t_idx, need_recompute in enumerate(plan.recompute_mask):
            if not need_recompute:
                continue
            row_k = self._fetch_recomputed_row(
                tensor=recomputed_keys,
                target_idx=t_idx,
                compact_index=compact_index,
                target_len=plan.target_len,
            )
            row_v = self._fetch_recomputed_row(
                tensor=recomputed_values,
                target_idx=t_idx,
                compact_index=compact_index,
                target_len=plan.target_len,
            )
            if row_k is None or row_v is None:
                unresolved_indices.append(t_idx)
                continue
            out_k[t_idx] = row_k
            out_v[t_idx] = row_v
            recomputed_indices.append(t_idx)

        for t_idx, unresolved in enumerate(plan.unresolved_mask):
            if unresolved and t_idx not in unresolved_indices:
                unresolved_indices.append(t_idx)

        return recomputed_indices, sorted(set(unresolved_indices))

    @staticmethod
    def _fetch_recomputed_row(
        tensor: Optional[TensorLike],
        target_idx: int,
        compact_index: Dict[int, int],
        target_len: int,
    ) -> Optional[TensorLike]:
        if tensor is None:
            return None
        if tensor.shape[0] == target_len:
            return tensor[target_idx]
        compact_idx = compact_index.get(target_idx)
        if compact_idx is None:
            return None
        if compact_idx >= tensor.shape[0]:
            return None
        return tensor[compact_idx]

    @staticmethod
    def _build_reusable_segments(
        reorder_index: Sequence[int],
        copy_mask: Sequence[bool],
    ) -> List[Tuple[int, int, int]]:
        segments: List[Tuple[int, int, int]] = []
        n = len(reorder_index)
        i = 0
        while i < n:
            if not copy_mask[i]:
                i += 1
                continue
            t0 = i
            r0 = reorder_index[i]
            j = i + 1
            while (
                j < n
                and copy_mask[j]
                and reorder_index[j] == reorder_index[j - 1] + 1
            ):
                j += 1
            segments.append((t0, r0, j - t0))
            i = j
        return segments


if __name__ == "__main__":
    from matcher.aligner import (
        AlignmentConfig,
        TokenAligner,
        semantic_list_to_dict,
        spans_to_exact_matches,
    )
    from selector.cacheblend_selector import CacheBlendSelector, CacheBlendSelectorConfig

    target_tokens = [101, 11, 12, 13, 21, 22, 23, 24, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 77, 888]

    exact_spans = spans_to_exact_matches([(0, 0, 4), (5, 5, 2)])
    semantic_candidates = semantic_list_to_dict([(4, 4, 0.62), (7, 7, 0.55)])

    aligner = TokenAligner(AlignmentConfig(min_semantic_score=0.50, query_prefix_len=1))
    alignment = aligner.align(target_tokens, ref_tokens, exact_spans, semantic_candidates)

    selector = CacheBlendSelector(CacheBlendSelectorConfig(query_prefix_len=1))
    selection = selector.select(alignment)

    ref_k = np.arange(len(ref_tokens) * 2, dtype=np.float32).reshape(len(ref_tokens), 2)
    ref_v = ref_k + 100.0
    recomputed_k = np.full((len(selection.selected_indices), 2), -1.0, dtype=np.float32)
    recomputed_v = np.full((len(selection.selected_indices), 2), -2.0, dtype=np.float32)

    fuser = KVFuser()
    fused = fuser.fuse(ref_k, ref_v, alignment, selection, recomputed_k, recomputed_v)
    print("reusable_segments:", fused.plan.reusable_segments)
    print("copied_indices   :", fused.copied_indices)
    print("recomputed       :", fused.recomputed_indices)
    print("unresolved       :", fused.unresolved_indices)
