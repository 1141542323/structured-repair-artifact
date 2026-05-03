# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, List, Optional

try:
    from .reuse_plan import ReuseExecutionPlan
except ImportError:  # pragma: no cover - top-level execution fallback
    from runtime.reuse_plan import ReuseExecutionPlan

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


class KVGather:
    """KV gather utility for extracting and remapping KV caches.

    This class handles gathering specific tokens from reference KV caches
    and remapping them according to the reuse plan.
    """

    def __init__(self):
        """Initialize KVGather."""
        pass

    def gather(
        self,
        kv_cache: Any,
        token_indices: List[int],
        old_to_new_map: Dict[int, int],
        target_len: Optional[int] = None,
    ) -> Any:
        """Gather and remap KV cache tokens.

        Args:
            kv_cache: The reference KV cache to gather from.
            token_indices: List of token indices to gather.
            old_to_new_map: Mapping from old positions to new positions.

        Returns:
            The gathered and remapped KV cache.
        """
        if kv_cache is None:
            return None

        # Extract token embeddings from KV cache
        token_embeddings = kv_cache.get('token_embeddings')
        token_ids = kv_cache.get('token_ids', [])

        if token_embeddings is None:
            return None

        # Convert to numpy array if needed and numpy is available
        if HAS_NUMPY and not isinstance(token_embeddings, np.ndarray):
            token_embeddings = np.asarray(token_embeddings, dtype=np.float32)

        if not token_indices:
            return None
        return self.remap_positions(
            kv_cache={
                "token_embeddings": token_embeddings,
                "token_ids": token_ids,
                "layer": kv_cache.get("layer", 0),
                "request_id": kv_cache.get("request_id"),
            },
            position_map=old_to_new_map,
            allowed_old_positions=set(token_indices),
            target_len=target_len,
        )

    def gather_by_plan(
        self,
        kv_cache: Any,
        execution_plan: ReuseExecutionPlan,
    ) -> Any:
        """Gather reference KV according to an execution plan.

        Args:
            kv_cache: Reference KV cache.
            execution_plan: Runtime execution plan containing
                ``runtime_retrieve_ranges`` and ``reorder_index``.

        Returns:
            A target-positioned KV cache containing only positions that are
            both mapped by ``reorder_index`` and covered by runtime retrievable
            ranges.
        """
        if kv_cache is None:
            return None

        kv_cache = self._materialize_block_cache(kv_cache)

        position_map: Dict[int, int] = {}
        allowed_old_positions: set[int] = set()
        for start, end in execution_plan.runtime_retrieve_ranges:
            for target_idx in range(int(start), int(end)):
                if target_idx >= len(execution_plan.reorder_index):
                    continue
                ref_idx = int(execution_plan.reorder_index[target_idx])
                if ref_idx < 0:
                    continue
                position_map[ref_idx] = target_idx
                allowed_old_positions.add(ref_idx)

        if not position_map:
            if isinstance(kv_cache, dict) and kv_cache.get("kv_blocks"):
                return {
                    "kv_blocks": kv_cache.get("kv_blocks"),
                    "runtime_retrieve_ranges": [
                        (int(start), int(end))
                        for start, end in execution_plan.runtime_retrieve_ranges
                    ],
                    "planner_reuse_ranges": [
                        (int(start), int(end))
                        for start, end in execution_plan.planner_reuse_ranges
                    ],
                    "block_only": True,
                }
            return None

        gathered = self.remap_positions(
            kv_cache=kv_cache,
            position_map=position_map,
            allowed_old_positions=allowed_old_positions,
            target_len=execution_plan.target_len,
        )
        if isinstance(gathered, dict):
            if isinstance(kv_cache, dict) and kv_cache.get("materialized_from_blocks"):
                gathered["materialized_from_blocks"] = True
                gathered["kv_blocks"] = kv_cache.get("kv_blocks", [])
            gathered["runtime_retrieve_ranges"] = [
                (int(start), int(end))
                for start, end in execution_plan.runtime_retrieve_ranges
            ]
            gathered["planner_reuse_ranges"] = [
                (int(start), int(end))
                for start, end in execution_plan.planner_reuse_ranges
            ]
            gathered["target_positions"] = sorted(position_map.values())
        return gathered

    def _materialize_block_cache(self, kv_cache: Any) -> Any:
        if not isinstance(kv_cache, dict) or not kv_cache.get("kv_blocks"):
            return kv_cache
        blocks = list(kv_cache.get("kv_blocks") or [])
        materialized = [
            block
            for block in blocks
            if isinstance(getattr(block, "kv_cache", None), dict)
            and block.kv_cache.get("token_embeddings") is not None
        ]
        if not materialized:
            return kv_cache

        max_end = max(int(block.token_end) for block in materialized)
        sample = materialized[0].kv_cache.get("token_embeddings")
        if sample is None:
            return kv_cache
        if HAS_NUMPY and not isinstance(sample, np.ndarray):
            sample = np.asarray(sample, dtype=np.float32)
        if sample is None or len(sample) == 0:
            return kv_cache

        if HAS_NUMPY:
            merged_embeddings = np.zeros(
                (max_end, sample.shape[1]),
                dtype=sample.dtype,
            )
        else:
            merged_embeddings = [[0.0] * len(sample[0]) for _ in range(max_end)]
        merged_token_ids = [None] * max_end

        for block in materialized:
            block_cache = block.kv_cache
            embeddings = block_cache.get("token_embeddings")
            token_ids = list(block_cache.get("token_ids", []) or [])
            if embeddings is None:
                continue
            if HAS_NUMPY and not isinstance(embeddings, np.ndarray):
                embeddings = np.asarray(embeddings, dtype=np.float32)
            for offset in range(min(len(embeddings), block.token_end - block.token_start)):
                target_idx = block.token_start + offset
                merged_embeddings[target_idx] = embeddings[offset]
                if offset < len(token_ids):
                    merged_token_ids[target_idx] = token_ids[offset]

        merged = dict(kv_cache)
        merged["token_embeddings"] = merged_embeddings
        merged["token_ids"] = merged_token_ids
        merged["materialized_from_blocks"] = True
        return merged

    def remap_positions(
        self,
        kv_cache: Any,
        position_map: Dict[int, int],
        allowed_old_positions: Optional[set[int]] = None,
        target_len: Optional[int] = None,
    ) -> Any:
        """Remap token positions in KV cache.

        Args:
            kv_cache: The KV cache to remap.
            position_map: Mapping of old positions to new positions.

        Returns:
            The remapped KV cache.
        """
        if kv_cache is None:
            return None

        token_embeddings = kv_cache.get('token_embeddings')
        token_ids = kv_cache.get('token_ids', [])

        if token_embeddings is None:
            return kv_cache

        # Convert to numpy array if needed
        if HAS_NUMPY and not isinstance(token_embeddings, np.ndarray):
            token_embeddings = np.asarray(token_embeddings, dtype=np.float32)

        # Determine the size of the remapped cache
        if target_len is not None:
            max_new_pos = target_len
        elif position_map:
            max_new_pos = max(position_map.values()) + 1
        else:
            max_new_pos = len(token_embeddings)

        # Initialize remapped arrays
        if HAS_NUMPY:
            remapped_embeddings = np.zeros(
                (max_new_pos, token_embeddings.shape[1]), dtype=token_embeddings.dtype
            )
        else:
            # Without numpy, use list of lists
            embedding_dim = (
                len(token_embeddings[0])
                if token_embeddings and len(token_embeddings) > 0
                else 0
            )
            remapped_embeddings = [[0.0] * embedding_dim for _ in range(max_new_pos)]
        remapped_token_ids = [None] * max_new_pos

        # Apply position mapping
        for old_pos, new_pos in position_map.items():
            if allowed_old_positions is not None and old_pos not in allowed_old_positions:
                continue
            if 0 <= old_pos < len(token_embeddings) and 0 <= new_pos < max_new_pos:
                if HAS_NUMPY:
                    remapped_embeddings[new_pos] = token_embeddings[old_pos]
                else:
                    remapped_embeddings[new_pos] = token_embeddings[old_pos][:]  # Copy list
                if old_pos < len(token_ids):
                    remapped_token_ids[new_pos] = token_ids[old_pos]

        # Fill any unmapped positions with zeros (or could use interpolation)
        # For now, we leave them as zeros

        return {
            "token_embeddings": remapped_embeddings,
            "token_ids": remapped_token_ids,
            "layer": kv_cache.get("layer", 0),
            "request_id": kv_cache.get("request_id"),
            "reused_positions": sorted(allowed_old_positions or []),
        }
