# SPDX-License-Identifier: Apache-2.0

from typing import Any, Optional

from .cache_index import KVIndex
from .decode_recompute import DecodeRecompute
from .kv_gather import KVGather
from .kv_fuser import KVFuser
from .reuse_plan import ReuseExecutionPlan, ReusePlan

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


class ReuseExecutor:
    """Core executor for KV reuse operations.

    This class orchestrates the entire KV reuse execution chain:
    load reference KV -> gather -> recompute -> fuse -> register.

    ``ReuseExecutionPlan`` is the primary runtime contract. ``ReusePlan`` is
    accepted only as a smoke-test and compatibility bridge and is immediately
    promoted before execution.
    """

    def __init__(
        self,
        cache_index: KVIndex,
        kv_gather: KVGather,
        decode_recompute: DecodeRecompute,
        kv_fuser: Optional[KVFuser] = None,
        reference_store: Optional[Any] = None,
    ):
        """Initialize ReuseExecutor with required components.

        Args:
            cache_index: KVIndex instance for loading reference caches.
            kv_gather: KVGather instance for gathering and remapping KV.
            decode_recompute: DecodeRecompute instance for recomputation.
            kv_fuser: Optional fusion helper for assembling current-request KV.
            reference_store: Storage backend for registering results.
        """
        self.cache_index = cache_index
        self.kv_gather = kv_gather
        self.decode_recompute = decode_recompute
        self.kv_fuser = kv_fuser
        self.reference_store = reference_store

    def run(
        self,
        reuse_plan: ReuseExecutionPlan | ReusePlan,
        current_prompt: str,
        request_id: str,
        layer: int = 0,
    ) -> Any:
        """Execute the KV reuse plan.

        Args:
            reuse_plan: The ReusePlan containing reuse specifications.
            current_prompt: The current request's prompt.
            request_id: ID of the current request.
            layer: Layer index for KV operations.

        Returns:
            The fused KV cache result.
        """
        execution_plan = self._ensure_execution_plan(reuse_plan)

        # Load reference KV cache
        if not execution_plan.ref_request_id:
            raise ValueError(
                "reuse_plan.ref_request_id is required for reuse execution"
            )

        ref_kv = self.cache_index.load_ranges(
            execution_plan.ref_request_id,
            layer,
            execution_plan.runtime_retrieve_ranges,
        )
        if ref_kv is None:
            raise ValueError(
                f"Reference KV not found for {execution_plan.ref_request_id}"
            )

        # Gather reusable tokens
        gathered_kv = self.kv_gather.gather_by_plan(ref_kv, execution_plan)

        # Recompute necessary tokens
        recomputed_kv = None
        token_indices_to_recompute = execution_plan.recomputed_target_indices()
        if token_indices_to_recompute:
            recomputed_kv = self.decode_recompute.recompute(
                current_prompt,
                token_indices_to_recompute,
            )

        fused_kv = self._simple_fuse(
            ref_kv=ref_kv,
            gathered_kv=gathered_kv,
            recomputed_kv=recomputed_kv,
            reuse_plan=execution_plan,
            request_id=request_id,
            layer=layer,
        )

        # Register the fused KV for the current request
        self.cache_index.register(request_id, fused_kv, layer)

        return fused_kv

    def _simple_fuse(
        self,
        ref_kv: Any,
        gathered_kv: Any,
        recomputed_kv: Any,
        reuse_plan: ReuseExecutionPlan,
        request_id: str,
        layer: int,
    ) -> Any:
        """Simple fusion of gathered and recomputed KV caches.

        This is a simplified implementation for the basic executor.
        Real implementation would use the full KVFuser with alignment/selection results.
        """
        if self.kv_fuser is not None:
            fused_with_fuser = self._fuse_with_kv_fuser(
                ref_kv=ref_kv,
                recomputed_kv=recomputed_kv,
                reuse_plan=reuse_plan,
                request_id=request_id,
                layer=layer,
            )
            if fused_with_fuser is not None:
                return fused_with_fuser

        if not self._has_token_embeddings(gathered_kv) and self._has_kv_blocks(ref_kv):
            return self._build_block_only_result(
                ref_kv=ref_kv,
                recomputed_kv=recomputed_kv,
                reuse_plan=reuse_plan,
                request_id=request_id,
                layer=layer,
            )

        target_len = reuse_plan.target_length
        embedding_dim = self._infer_embedding_dim(gathered_kv, recomputed_kv)
        fused_embeddings = np.zeros((target_len, embedding_dim), dtype=np.float32)
        fused_token_ids = [None] * target_len

        if gathered_kv is not None:
            gathered_embeddings = gathered_kv.get("token_embeddings")
            gathered_token_ids = gathered_kv.get("token_ids", [])
            if gathered_embeddings is not None:
                if not isinstance(gathered_embeddings, np.ndarray):
                    gathered_embeddings = np.asarray(
                        gathered_embeddings,
                        dtype=np.float32,
                    )
                for new_pos in range(min(target_len, len(gathered_embeddings))):
                    row = gathered_embeddings[new_pos]
                    if np.any(row):
                        fused_embeddings[new_pos] = row
                        if new_pos < len(gathered_token_ids):
                            fused_token_ids[new_pos] = gathered_token_ids[new_pos]

        if recomputed_kv is not None:
            recomputed_embeddings = recomputed_kv.get("token_embeddings")
            recomputed_token_ids = recomputed_kv.get("token_ids", [])
            if recomputed_embeddings is not None:
                if not isinstance(recomputed_embeddings, np.ndarray):
                    recomputed_embeddings = np.asarray(
                        recomputed_embeddings, dtype=np.float32
                    )
                if (
                    recomputed_embeddings.ndim == 2
                    and recomputed_embeddings.shape[1] != embedding_dim
                ):
                    recomputed_embeddings = self._match_embedding_dim(
                        recomputed_embeddings,
                        embedding_dim,
                    )
                for i, token_idx in enumerate(reuse_plan.recomputed_target_indices()):
                    if i >= len(recomputed_embeddings) or token_idx >= target_len:
                        continue
                    fused_embeddings[token_idx] = recomputed_embeddings[i]
                    if i < len(recomputed_token_ids):
                        fused_token_ids[token_idx] = recomputed_token_ids[i]

        return {
            "token_embeddings": fused_embeddings,
            "token_ids": fused_token_ids,
            "request_id": request_id,
            "layer": layer,
            "fused": True,
            "execution_plan": {
                "ref_request_id": reuse_plan.ref_request_id,
                "target_len": reuse_plan.target_len,
                "planner_reuse_ranges": list(reuse_plan.planner_reuse_ranges),
                "runtime_retrieve_ranges": list(reuse_plan.runtime_retrieve_ranges),
                "recompute_indices": list(reuse_plan.recompute_indices),
                "reorder_mapped_tokens": sum(
                    1 for idx in reuse_plan.reorder_index if idx >= 0
                ),
            },
            "stats": {
                "planned_reuse_tokens": len(reuse_plan.reused_target_indices()),
                "planned_recompute_tokens": len(reuse_plan.recomputed_target_indices()),
                "actual_reused_tokens": self._count_nonzero_rows(gathered_kv),
                "actual_recomputed_tokens": len(reuse_plan.recomputed_target_indices()),
                "runtime_retrieve_tokens": sum(
                    int(end) - int(start)
                    for start, end in reuse_plan.runtime_retrieve_ranges
                ),
                "planner_reuse_tokens": sum(
                    int(end) - int(start)
                    for start, end in reuse_plan.planner_reuse_ranges
                ),
            },
        }

    def _fuse_with_kv_fuser(
        self,
        ref_kv: Any,
        recomputed_kv: Any,
        reuse_plan: ReuseExecutionPlan,
        request_id: str,
        layer: int,
    ) -> Optional[Any]:
        if self.kv_fuser is None or ref_kv is None:
            return None
        ref_embeddings = ref_kv.get("token_embeddings")
        ref_blocks = list(ref_kv.get("kv_blocks", []) or [])
        if ref_embeddings is None:
            if ref_blocks:
                return self._build_block_only_result(
                    ref_kv=ref_kv,
                    recomputed_kv=recomputed_kv,
                    reuse_plan=reuse_plan,
                    request_id=request_id,
                    layer=layer,
                )
            return None
        if not isinstance(ref_embeddings, np.ndarray):
            ref_embeddings = np.asarray(ref_embeddings, dtype=np.float32)

        recomputed_embeddings = None
        if recomputed_kv is not None:
            recomputed_embeddings = recomputed_kv.get("token_embeddings")
            if recomputed_embeddings is not None and not isinstance(
                recomputed_embeddings, np.ndarray
            ):
                recomputed_embeddings = np.asarray(
                    recomputed_embeddings,
                    dtype=np.float32,
                )
            if (
                recomputed_embeddings is not None
                and recomputed_embeddings.ndim == 2
                and recomputed_embeddings.shape[1] != ref_embeddings.shape[1]
            ):
                recomputed_embeddings = self._match_embedding_dim(
                    recomputed_embeddings,
                    int(ref_embeddings.shape[1]),
                )

        fusion_result = self.kv_fuser.fuse_from_execution_plan(
            ref_embeddings,
            ref_embeddings,
            reuse_plan,
            recomputed_keys=recomputed_embeddings,
            recomputed_values=recomputed_embeddings,
            ref_blocks=ref_blocks,
            request_id=request_id,
            layer=layer,
        )
        fused_token_ids = self._build_fused_token_ids(
            ref_kv=ref_kv,
            recomputed_kv=recomputed_kv,
            reuse_plan=reuse_plan,
            copy_mask=fusion_result.plan.copy_mask,
        )
        fused_result = {
            "token_embeddings": fusion_result.target_keys,
            "token_ids": fused_token_ids,
            "request_id": request_id,
            "layer": layer,
            "fused": True,
            "execution_plan": {
                "ref_request_id": reuse_plan.ref_request_id,
                "target_len": reuse_plan.target_len,
                "planner_reuse_ranges": list(reuse_plan.planner_reuse_ranges),
                "runtime_retrieve_ranges": list(reuse_plan.runtime_retrieve_ranges),
                "recompute_indices": list(reuse_plan.recompute_indices),
                "reorder_mapped_tokens": sum(
                    1 for idx in reuse_plan.reorder_index if idx >= 0
                ),
            },
            "stats": {
                "planned_reuse_tokens": len(reuse_plan.reused_target_indices()),
                "planned_recompute_tokens": len(reuse_plan.recomputed_target_indices()),
                "actual_reused_tokens": len(fusion_result.copied_indices),
                "actual_recomputed_tokens": len(fusion_result.recomputed_indices),
                "runtime_retrieve_tokens": sum(
                    int(end) - int(start)
                    for start, end in reuse_plan.runtime_retrieve_ranges
                ),
                "planner_reuse_tokens": sum(
                    int(end) - int(start)
                    for start, end in reuse_plan.planner_reuse_ranges
                ),
                "unresolved_tokens": len(fusion_result.unresolved_indices),
            },
            "fusion_result": {
                "copied_indices": list(fusion_result.copied_indices),
                "recomputed_indices": list(fusion_result.recomputed_indices),
                "unresolved_indices": list(fusion_result.unresolved_indices),
            },
        }
        if fusion_result.registered_blocks:
            fused_result["kv_blocks"] = fusion_result.registered_blocks
        recomputed_blocks = self._build_recomputed_blocks(
            recomputed_kv=recomputed_kv,
            reuse_plan=reuse_plan,
            request_id=request_id,
            layer=layer,
        )
        if recomputed_blocks:
            fused_result["kv_blocks"] = list(
                fused_result.get("kv_blocks", [])
            ) + recomputed_blocks
        return fused_result

    def _build_block_only_result(
        self,
        ref_kv: Any,
        recomputed_kv: Any,
        reuse_plan: ReuseExecutionPlan,
        request_id: str,
        layer: int,
    ) -> Any:
        kv_blocks = []
        reused_blocks = []
        if self.kv_fuser is not None:
            reused_blocks = self.kv_fuser.build_registered_blocks_from_execution_plan(
                ref_blocks=list(ref_kv.get("kv_blocks", []) or []),
                execution_plan=reuse_plan,
                request_id=request_id,
                layer=layer,
            )
            kv_blocks.extend(reused_blocks)
        kv_blocks.extend(
            self._build_recomputed_blocks(
                recomputed_kv=recomputed_kv,
                reuse_plan=reuse_plan,
                request_id=request_id,
                layer=layer,
            )
        )
        return {
            "request_id": request_id,
            "layer": layer,
            "fused": True,
            "kv_blocks": kv_blocks,
            "execution_plan": {
                "ref_request_id": reuse_plan.ref_request_id,
                "target_len": reuse_plan.target_len,
                "planner_reuse_ranges": list(reuse_plan.planner_reuse_ranges),
                "runtime_retrieve_ranges": list(reuse_plan.runtime_retrieve_ranges),
                "recompute_indices": list(reuse_plan.recompute_indices),
                "reorder_mapped_tokens": sum(
                    1 for idx in reuse_plan.reorder_index if idx >= 0
                ),
            },
            "stats": {
                "planned_reuse_tokens": len(reuse_plan.reused_target_indices()),
                "planned_recompute_tokens": len(reuse_plan.recomputed_target_indices()),
                "actual_reused_tokens": sum(
                    int(block.token_end) - int(block.token_start)
                    for block in reused_blocks
                ),
                "actual_recomputed_tokens": len(reuse_plan.recomputed_target_indices()),
                "runtime_retrieve_tokens": sum(
                    int(end) - int(start)
                    for start, end in reuse_plan.runtime_retrieve_ranges
                ),
                "planner_reuse_tokens": sum(
                    int(end) - int(start)
                    for start, end in reuse_plan.planner_reuse_ranges
                ),
            },
        }

    @staticmethod
    def _ensure_execution_plan(
        reuse_plan: ReuseExecutionPlan | ReusePlan,
    ) -> ReuseExecutionPlan:
        if isinstance(reuse_plan, ReuseExecutionPlan):
            return reuse_plan
        return ReuseExecutionPlan.from_reuse_plan(reuse_plan)

    @staticmethod
    def _infer_embedding_dim(gathered_kv: Any, recomputed_kv: Any) -> int:
        for candidate in (gathered_kv, recomputed_kv):
            if candidate is None:
                continue
            embeddings = candidate.get("token_embeddings")
            if embeddings is None:
                continue
            if isinstance(embeddings, np.ndarray) and embeddings.ndim >= 2:
                return int(embeddings.shape[1])
            if embeddings and len(embeddings[0]) > 0:
                return len(embeddings[0])
        return 768

    @staticmethod
    def _count_nonzero_rows(kv_cache: Any) -> int:
        if kv_cache is None:
            return 0
        embeddings = kv_cache.get("token_embeddings")
        if embeddings is None:
            return 0
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim < 2:
            return 0
        return int(np.count_nonzero(np.any(embeddings != 0, axis=1)))

    @staticmethod
    def _build_fused_token_ids(
        ref_kv: Any,
        recomputed_kv: Any,
        reuse_plan: ReuseExecutionPlan,
        copy_mask: list[bool],
    ) -> list[Optional[Any]]:
        token_ids: list[Optional[Any]] = [None] * reuse_plan.target_len
        ref_token_ids = list(ref_kv.get("token_ids", []) or [])
        for target_idx, do_copy in enumerate(copy_mask):
            if not do_copy:
                continue
            ref_idx = reuse_plan.reorder_index[target_idx]
            if 0 <= ref_idx < len(ref_token_ids):
                token_ids[target_idx] = ref_token_ids[ref_idx]

        recomputed_token_ids = []
        if recomputed_kv is not None:
            recomputed_token_ids = list(recomputed_kv.get("token_ids", []) or [])
        for offset, target_idx in enumerate(reuse_plan.recompute_indices):
            if offset < len(recomputed_token_ids):
                token_ids[target_idx] = recomputed_token_ids[offset]
        return token_ids

    @staticmethod
    def _has_token_embeddings(kv_cache: Any) -> bool:
        return bool(
            isinstance(kv_cache, dict)
            and kv_cache.get("token_embeddings") is not None
        )

    @staticmethod
    def _has_kv_blocks(kv_cache: Any) -> bool:
        return bool(isinstance(kv_cache, dict) and kv_cache.get("kv_blocks"))

    @staticmethod
    def _build_recomputed_blocks(
        recomputed_kv: Any,
        reuse_plan: ReuseExecutionPlan,
        request_id: str,
        layer: int,
    ) -> list[dict[str, Any]]:
        if recomputed_kv is None or not reuse_plan.recompute_indices:
            return []

        embeddings = recomputed_kv.get("token_embeddings")
        token_ids = list(recomputed_kv.get("token_ids", []) or [])
        if embeddings is None:
            return []
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.asarray(embeddings, dtype=np.float32)

        recompute_blocks: list[dict[str, Any]] = []
        block_start = 0
        while block_start < len(reuse_plan.recompute_indices):
            block_end = block_start + 1
            while (
                block_end < len(reuse_plan.recompute_indices)
                and reuse_plan.recompute_indices[block_end]
                == reuse_plan.recompute_indices[block_end - 1] + 1
            ):
                block_end += 1
            target_start = reuse_plan.recompute_indices[block_start]
            target_end = reuse_plan.recompute_indices[block_end - 1] + 1
            recompute_blocks.append(
                {
                    "request_id": request_id,
                    "layer": layer,
                    "token_start": target_start,
                    "token_end": target_end,
                    "block_id": f"recompute:{request_id}:{target_start}-{target_end}",
                    "kv_cache": {
                        "token_embeddings": embeddings[block_start:block_end],
                        "token_ids": token_ids[block_start:block_end],
                        "request_id": request_id,
                        "layer": layer,
                    },
                    "metadata": {"source": "decode_recompute"},
                }
            )
            block_start = block_end
        return recompute_blocks

    @staticmethod
    def _match_embedding_dim(embeddings: np.ndarray, target_dim: int) -> np.ndarray:
        current_dim = embeddings.shape[1]
        if current_dim == target_dim:
            return embeddings
        if current_dim > target_dim:
            return embeddings[:, :target_dim]
        padded = np.zeros((embeddings.shape[0], target_dim), dtype=embeddings.dtype)
        padded[:, :current_dim] = embeddings
        return padded
