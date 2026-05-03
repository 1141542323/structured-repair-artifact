# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


@dataclass
class KVBlockMetadata:
    """Metadata for locating a token range inside a KV block/page.

    Args:
        request_id: Request that owns the reference KV block.
        layer: Layer index for the block.
        token_start: Inclusive token start covered by the block.
        token_end: Exclusive token end covered by the block.
        block_id: Optional runtime block identifier.
        handle: Optional connector/cache handle for service-side retrieval.
        kv_cache: Optional in-process KV data used by smoke tests.
        metadata: Additional backend-specific metadata.
    """

    request_id: str
    layer: int
    token_start: int
    token_end: int
    block_id: Optional[Any] = None
    handle: Optional[Any] = None
    kv_cache: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def intersects(self, token_range: Tuple[int, int]) -> bool:
        """Return whether this block intersects a token range."""
        start, end = token_range
        return self.token_start < int(end) and int(start) < self.token_end


class KVIndex:
    """KV cache index for managing request ID to KV cache mappings.

    This class provides indexing functionality to locate KV caches
    for reference requests, bridging the gap between reference retrieval
    and actual KV tensor access.
    """

    def __init__(
        self,
        reference_store: Any,
        block_retriever: Optional[Callable[[KVBlockMetadata], Any]] = None,
    ):
        """Initialize KVIndex with a reference store.

        Args:
            reference_store: The underlying storage backend for KV caches.
            block_retriever: Optional callback used to materialize
                ``KVBlockMetadata.handle`` into a real KV block payload. The
                callback receives selected block metadata and should return
                either an executor-consumable KV dict, an LMCache ``MemoryObj``,
                a tensor-like payload, or ``None`` on miss.
        """
        self.reference_store = reference_store
        self.block_retriever = block_retriever
        self._block_index: Dict[Tuple[str, int], List[KVBlockMetadata]] = {}

    def register_blocks(
        self,
        request_id: str,
        layer: int,
        blocks: Sequence[KVBlockMetadata | Dict[str, Any]],
    ) -> None:
        """Register block/page metadata for a request and layer.

        Args:
            request_id: Request identifier.
            layer: Layer index.
            blocks: Sequence of block metadata objects or dictionaries.
        """
        normalized = [
            self._normalize_block_metadata(request_id, layer, block)
            for block in blocks
        ]
        normalized.sort(key=lambda block: (block.token_start, block.token_end))
        self._block_index[(request_id, int(layer))] = normalized

    def load(self, ref_request_id: str, layer: int) -> Optional[Any]:
        """Load KV cache for a specific reference request and layer.

        Args:
            ref_request_id: ID of the reference request.
            layer: Layer index for the KV cache.

        Returns:
            The KV cache handle/tensor for the specified request and layer,
            or None if not found.
        """
        # Find the history item for this request
        history_item = None
        if hasattr(self.reference_store, "find_by_request_id"):
            history_item = self.reference_store.find_by_request_id(ref_request_id)
        elif hasattr(self.reference_store, "get"):
            history_item = self.reference_store.get(ref_request_id)
        elif hasattr(self.reference_store, "__iter__"):
            # Search through the store
            for item in self.reference_store:
                if getattr(item, "request_id", None) == ref_request_id:
                    history_item = item
                    break

        if history_item is None:
            return None

        if isinstance(history_item, dict):
            return history_item

        # Extract KV cache from history item metadata
        metadata = getattr(history_item, "metadata", {}) or {}
        token_embeddings = metadata.get("token_embeddings")

        if token_embeddings is None:
            return None

        # Convert to numpy array if needed and numpy is available
        if HAS_NUMPY and not isinstance(token_embeddings, np.ndarray):
            token_embeddings = np.asarray(token_embeddings, dtype=np.float32)

        # For now, we assume single layer and return the embeddings
        # In a real implementation, this would handle multi-layer KV caches
        kv_cache = {
            "token_embeddings": token_embeddings,
            "token_ids": getattr(history_item, "token_ids", []),
            "layer": layer,
            "request_id": ref_request_id,
        }

        return kv_cache

    def load_ranges(
        self,
        ref_request_id: str,
        layer: int,
        target_ranges: Sequence[Tuple[int, int]],
    ) -> Optional[Any]:
        """Load reference KV for runtime-retrievable target ranges.

        Args:
            ref_request_id: ID of the reference request.
            layer: Layer index for the KV cache.
            target_ranges: Target-token ranges the executor intends to
                retrieve. When block metadata exists, only intersecting blocks
                are selected. Blocks with connector handles are resolved through
                ``block_retriever`` or the handle contract before falling back
                to metadata-only pass-through.

        Returns:
            A KV cache object containing retrieved block payloads or block
            handles, annotated with requested retrieve ranges. Returns
            ``None`` when no block metadata or reference KV can be found.
        """
        normalized_ranges = self._normalize_ranges(target_ranges)
        selected_blocks = self._select_blocks(ref_request_id, layer, normalized_ranges)
        if selected_blocks:
            materialized_blocks = [
                self._materialize_block(block) for block in selected_blocks
            ]
            resolved_blocks = [
                block for block in materialized_blocks if block.kv_cache is not None
            ]
            block_load: Dict[str, Any] = {
                "request_id": ref_request_id,
                "layer": layer,
                "requested_target_ranges": normalized_ranges,
                "kv_blocks": materialized_blocks,
                "selected_source_ranges": [
                    (block.token_start, block.token_end)
                    for block in materialized_blocks
                ],
                "block_load": True,
                "resolved_block_count": len(resolved_blocks),
                "unresolved_block_count": len(materialized_blocks)
                - len(resolved_blocks),
            }
            merged_cache = self._merge_block_token_cache(materialized_blocks)
            if merged_cache is not None:
                block_load.update(merged_cache)
            return block_load

        kv_cache = self.load(ref_request_id, layer)
        if kv_cache is None:
            return None
        if isinstance(kv_cache, dict):
            kv_cache = dict(kv_cache)
            kv_cache["requested_target_ranges"] = normalized_ranges
            kv_cache["block_load"] = False
        return kv_cache

    def register(self, request_id: str, kv_cache: Any, layer: int) -> None:
        """Register a new KV cache for a request.

        Args:
            request_id: ID of the request.
            kv_cache: The KV cache to register.
            layer: Layer index.
        """
        if isinstance(kv_cache, dict):
            blocks = kv_cache.get("kv_blocks") or kv_cache.get("block_metadata")
            if blocks:
                self.register_blocks(request_id, layer, blocks)

        # For now, we assume kv_cache is a dict with token_embeddings
        # In a real implementation, this would store to the reference_store
        if hasattr(self.reference_store, "add"):
            try:
                from ..adapters.reference_retrieval_adapter import HistoryItem
            except ImportError:  # pragma: no cover - top-level execution fallback
                from adapters.reference_retrieval_adapter import HistoryItem

            # Create a history item with the KV cache in metadata
            history_item = HistoryItem(
                request_index=-1,  # Will be set by the store
                request_id=request_id,
                prompt="",  # Not available in this context
                token_ids=kv_cache.get('token_ids', []),
                prompt_embedding=None,
                metadata={
                    "token_embeddings": kv_cache.get("token_embeddings"),
                    "layer": layer,
                },
            )
            self.reference_store.add(history_item)
        else:
            # Fallback: just store in a dict if reference_store supports it
            if hasattr(self.reference_store, "__setitem__"):
                self.reference_store[request_id] = kv_cache

    def _materialize_block(self, block: KVBlockMetadata) -> KVBlockMetadata:
        if block.kv_cache is not None or block.handle is None:
            return block

        metadata = dict(block.metadata)
        try:
            payload = self._retrieve_block_payload(block)
        except Exception as exc:  # pragma: no cover - connector defensive path
            metadata["handle_retrieve_error"] = repr(exc)
            return KVBlockMetadata(
                request_id=block.request_id,
                layer=block.layer,
                token_start=block.token_start,
                token_end=block.token_end,
                block_id=block.block_id,
                handle=block.handle,
                kv_cache=None,
                metadata=metadata,
            )

        if payload is None:
            metadata["handle_retrieve_miss"] = True
            return KVBlockMetadata(
                request_id=block.request_id,
                layer=block.layer,
                token_start=block.token_start,
                token_end=block.token_end,
                block_id=block.block_id,
                handle=block.handle,
                kv_cache=None,
                metadata=metadata,
            )

        metadata["handle_retrieved"] = True
        return KVBlockMetadata(
            request_id=block.request_id,
            layer=block.layer,
            token_start=block.token_start,
            token_end=block.token_end,
            block_id=block.block_id,
            handle=block.handle,
            kv_cache=self._normalize_retrieved_payload(payload, block),
            metadata=metadata,
        )

    def _retrieve_block_payload(self, block: KVBlockMetadata) -> Any:
        if self.block_retriever is not None:
            return self.block_retriever(block)

        handle = block.handle
        if callable(handle):
            return handle(block)
        if isinstance(handle, dict):
            return self._retrieve_from_handle_dict(block, handle)

        for method_name in (
            "retrieve_block",
            "materialize_block",
            "resolve_block",
            "load_block",
        ):
            method = getattr(handle, method_name, None)
            if callable(method):
                return self._call_handle_method(method, block, handle)

        return None

    def _retrieve_from_handle_dict(
        self,
        block: KVBlockMetadata,
        handle: Dict[str, Any],
    ) -> Any:
        for payload_key in ("kv_cache", "payload", "memory_obj", "memory_objs"):
            if payload_key in handle:
                return handle[payload_key]

        retriever = handle.get("retriever")
        if callable(retriever):
            return self._call_handle_method(retriever, block, handle)

        storage_manager = handle.get("storage_manager")
        if storage_manager is None:
            lmcache_engine = handle.get("lmcache_engine")
            storage_manager = getattr(lmcache_engine, "storage_manager", None)
        if storage_manager is not None:
            payload = self._retrieve_from_storage_manager(storage_manager, handle)
            if payload is not None:
                return payload

        connector = handle.get("connector") or handle.get("lmcache_connector")
        if connector is not None:
            return self._retrieve_from_connector(connector, block, handle)

        return None

    @staticmethod
    def _retrieve_from_storage_manager(
        storage_manager: Any,
        handle: Dict[str, Any],
    ) -> Any:
        keys = _handle_keys(handle)
        if not keys:
            return None
        location = handle.get("location")
        if len(keys) == 1 and hasattr(storage_manager, "get"):
            return storage_manager.get(keys[0], location=location)
        if hasattr(storage_manager, "batched_get"):
            return storage_manager.batched_get(keys=keys, location=location)
        if hasattr(storage_manager, "get"):
            return [storage_manager.get(key, location=location) for key in keys]
        return None

    def _retrieve_from_connector(
        self,
        connector: Any,
        block: KVBlockMetadata,
        handle: Dict[str, Any],
    ) -> Any:
        keys = _handle_keys(handle)
        for method_name in (
            "retrieve_block",
            "materialize_block",
            "resolve_block",
            "load_block",
        ):
            method = getattr(connector, method_name, None)
            if callable(method):
                return self._call_handle_method(method, block, handle)

        if keys:
            for method_name in ("batched_get_blocking", "batched_get", "get_blocks"):
                method = getattr(connector, method_name, None)
                if callable(method):
                    return method(keys)
            for method_name in ("get_blocking", "get", "retrieve"):
                method = getattr(connector, method_name, None)
                if callable(method):
                    if len(keys) == 1:
                        return method(keys[0])
                    return [method(key) for key in keys]
        return None

    @staticmethod
    def _call_handle_method(
        method: Callable[..., Any],
        block: KVBlockMetadata,
        handle: Any,
    ) -> Any:
        for args in ((block, handle), (block,), (handle,), ()):
            try:
                return method(*args)
            except TypeError:
                continue
        return None

    @staticmethod
    def _normalize_retrieved_payload(
        payload: Any,
        block: KVBlockMetadata,
    ) -> Dict[str, Any]:
        if isinstance(payload, (list, tuple)) and len(payload) == 1:
            payload = payload[0]

        if isinstance(payload, dict):
            kv_cache = dict(payload)
        elif hasattr(payload, "tensor") or hasattr(payload, "get_tensor"):
            tensor = getattr(payload, "tensor", None)
            kv_cache = {
                "memory_obj": payload,
                "memory_tensor": tensor,
                "memory_format": str(
                    getattr(payload, "get_memory_format", lambda: "")()
                ),
            }
        elif isinstance(payload, (list, tuple)):
            kv_cache = {"memory_objs": list(payload)}
        else:
            kv_cache = {"token_embeddings": payload}

        kv_cache.setdefault("request_id", block.request_id)
        kv_cache.setdefault("layer", block.layer)
        kv_cache.setdefault("token_start", block.token_start)
        kv_cache.setdefault("token_end", block.token_end)
        kv_cache.setdefault("source", "kv_block_handle")
        return kv_cache

    @staticmethod
    def _merge_block_token_cache(
        blocks: Sequence[KVBlockMetadata],
    ) -> Optional[Dict[str, Any]]:
        materialized = [
            block
            for block in blocks
            if isinstance(block.kv_cache, dict)
            and block.kv_cache.get("token_embeddings") is not None
        ]
        if not materialized:
            return None

        max_end = max(int(block.token_end) for block in materialized)
        sample = materialized[0].kv_cache["token_embeddings"]
        if HAS_NUMPY and not isinstance(sample, np.ndarray):
            sample = np.asarray(sample, dtype=np.float32)
        if sample is None or len(sample) == 0:
            return None

        if HAS_NUMPY:
            merged_embeddings = np.zeros(
                (max_end, sample.shape[1]),
                dtype=sample.dtype,
            )
        else:
            merged_embeddings = [[0.0] * len(sample[0]) for _ in range(max_end)]
        merged_token_ids = [None] * max_end

        for block in materialized:
            block_cache = block.kv_cache or {}
            embeddings = block_cache.get("token_embeddings")
            token_ids = list(block_cache.get("token_ids", []) or [])
            if embeddings is None:
                continue
            if HAS_NUMPY and not isinstance(embeddings, np.ndarray):
                embeddings = np.asarray(embeddings, dtype=np.float32)
            token_count = min(len(embeddings), block.token_end - block.token_start)
            for offset in range(token_count):
                target_idx = block.token_start + offset
                merged_embeddings[target_idx] = embeddings[offset]
                if offset < len(token_ids):
                    merged_token_ids[target_idx] = token_ids[offset]

        return {
            "token_embeddings": merged_embeddings,
            "token_ids": merged_token_ids,
            "materialized_from_blocks": True,
        }

    def _select_blocks(
        self,
        request_id: str,
        layer: int,
        target_ranges: Sequence[Tuple[int, int]],
    ) -> List[KVBlockMetadata]:
        blocks = self._block_index.get((request_id, int(layer)), [])
        if not blocks or not target_ranges:
            return []
        selected: List[KVBlockMetadata] = []
        seen: set[Tuple[int, int, str]] = set()
        for token_range in target_ranges:
            for block in blocks:
                if not block.intersects(token_range):
                    continue
                key = (block.token_start, block.token_end, str(block.block_id))
                if key in seen:
                    continue
                selected.append(block)
                seen.add(key)
        selected.sort(key=lambda block: (block.token_start, block.token_end))
        return selected

    @staticmethod
    def _normalize_ranges(
        ranges: Sequence[Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        normalized = [
            (int(start), int(end))
            for start, end in ranges
            if int(end) > int(start)
        ]
        if not normalized:
            return []
        normalized.sort()
        merged = [normalized[0]]
        for start, end in normalized[1:]:
            prev_start, prev_end = merged[-1]
            if start <= prev_end:
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        return merged

    @staticmethod
    def _normalize_block_metadata(
        request_id: str,
        layer: int,
        block: KVBlockMetadata | Dict[str, Any],
    ) -> KVBlockMetadata:
        if isinstance(block, KVBlockMetadata):
            return block
        return KVBlockMetadata(
            request_id=str(block.get("request_id", request_id)),
            layer=int(block.get("layer", layer)),
            token_start=int(block["token_start"]),
            token_end=int(block["token_end"]),
            block_id=block.get("block_id"),
            handle=block.get("handle"),
            kv_cache=block.get("kv_cache"),
            metadata=dict(block.get("metadata", {})),
        )


def _handle_keys(handle: Dict[str, Any]) -> List[Any]:
    keys = handle.get("keys")
    if keys is None:
        key = handle.get("key")
        keys = [] if key is None else [key]
    if isinstance(keys, (list, tuple)):
        return list(keys)
    return [keys]
