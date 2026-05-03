# SPDX-License-Identifier: Apache-2.0

import numpy as np
from ..runtime.cache_index import KVBlockMetadata, KVIndex
from ..runtime.kv_gather import KVGather
from ..runtime.reuse_plan import ReuseExecutionPlan


class TestKVGather:
    """Test cases for KVGather class."""

    def test_kv_gather_initialization(self):
        """Test KVGather initialization."""
        gather = KVGather()
        assert gather is not None

    def test_gather_and_remap_positions(self):
        """Test that gather remaps source positions into target positions."""
        gather = KVGather()
        kv_cache = {
            "token_embeddings": np.array(
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32
            ),
            "token_ids": [10, 11, 12],
        }

        remapped = gather.gather(
            kv_cache=kv_cache,
            token_indices=[0, 2],
            old_to_new_map={0: 1, 2: 3},
            target_len=4,
        )

        assert remapped is not None
        assert remapped["token_embeddings"].shape == (4, 2)
        assert np.allclose(remapped["token_embeddings"][1], np.array([1.0, 1.0]))
        assert np.allclose(remapped["token_embeddings"][3], np.array([3.0, 3.0]))
        assert remapped["token_ids"][1] == 10
        assert remapped["token_ids"][3] == 12

    def test_gather_by_execution_plan_uses_runtime_ranges(self):
        """Test that gather_by_plan only copies runtime-retrievable target ranges."""
        gather = KVGather()
        kv_cache = {
            "token_embeddings": np.array(
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32
            ),
            "token_ids": [10, 11, 12],
        }
        plan = ReuseExecutionPlan(
            ref_request_id="ref",
            target_len=4,
            planner_reuse_ranges=[(0, 2), (3, 4)],
            runtime_retrieve_ranges=[(0, 2)],
            recompute_indices=[2],
            reorder_index=[0, 1, -1, 2],
        )

        remapped = gather.gather_by_plan(kv_cache, plan)

        assert remapped is not None
        assert np.allclose(remapped["token_embeddings"][0], np.array([1.0, 1.0]))
        assert np.allclose(remapped["token_embeddings"][1], np.array([2.0, 2.0]))
        assert np.allclose(remapped["token_embeddings"][3], np.array([0.0, 0.0]))
        assert remapped["target_positions"] == [0, 1]

    def test_gather_from_registered_kv_blocks(self):
        """Test range load selects blocks and gather materializes selected block KV."""
        index = KVIndex(reference_store={})
        index.register_blocks(
            request_id="ref",
            layer=0,
            blocks=[
                KVBlockMetadata(
                    request_id="ref",
                    layer=0,
                    token_start=0,
                    token_end=2,
                    block_id="b0",
                    kv_cache={
                        "token_embeddings": np.array(
                            [[1.0, 1.0], [2.0, 2.0]], dtype=np.float32
                        ),
                        "token_ids": [10, 11],
                    },
                ),
                KVBlockMetadata(
                    request_id="ref",
                    layer=0,
                    token_start=2,
                    token_end=4,
                    block_id="b1",
                    kv_cache={
                        "token_embeddings": np.array(
                            [[3.0, 3.0], [4.0, 4.0]], dtype=np.float32
                        ),
                        "token_ids": [12, 13],
                    },
                ),
            ],
        )
        loaded = index.load_ranges("ref", 0, [(2, 4)])
        assert loaded is not None
        assert [block.block_id for block in loaded["kv_blocks"]] == ["b1"]

        plan = ReuseExecutionPlan(
            ref_request_id="ref",
            target_len=4,
            planner_reuse_ranges=[(2, 4)],
            runtime_retrieve_ranges=[(2, 4)],
            recompute_indices=[],
            reorder_index=[-1, -1, 2, 3],
        )
        remapped = KVGather().gather_by_plan(loaded, plan)

        assert remapped is not None
        assert remapped["materialized_from_blocks"] is True
        assert np.allclose(remapped["token_embeddings"][2], np.array([3.0, 3.0]))
        assert np.allclose(remapped["token_embeddings"][3], np.array([4.0, 4.0]))

    def test_register_indexes_kv_block_metadata(self):
        """Test register records block metadata for later range lookup."""
        index = KVIndex(reference_store={})
        index.register(
            request_id="req",
            layer=0,
            kv_cache={
                "token_ids": [10, 11, 12, 13],
                "kv_blocks": [
                    {
                        "token_start": 0,
                        "token_end": 2,
                        "block_id": "b0",
                        "kv_cache": {
                            "token_embeddings": np.array(
                                [[1.0, 1.0], [2.0, 2.0]], dtype=np.float32
                            ),
                            "token_ids": [10, 11],
                        },
                    },
                    {
                        "token_start": 2,
                        "token_end": 4,
                        "block_id": "b1",
                        "kv_cache": {
                            "token_embeddings": np.array(
                                [[3.0, 3.0], [4.0, 4.0]], dtype=np.float32
                            ),
                            "token_ids": [12, 13],
                        },
                    },
                ],
            },
        )

        loaded = index.load_ranges("req", 0, [(0, 1)])

        assert loaded is not None
        assert [block.block_id for block in loaded["kv_blocks"]] == ["b0"]

    def test_load_ranges_resolves_handle_via_block_retriever(self):
        """Test handle-backed blocks resolve through the injected retriever."""
        seen = []

        def block_retriever(block: KVBlockMetadata):
            seen.append(block.block_id)
            return {
                "token_embeddings": np.array(
                    [[7.0, 7.0], [8.0, 8.0]],
                    dtype=np.float32,
                ),
                "token_ids": [17, 18],
            }

        index = KVIndex(reference_store={}, block_retriever=block_retriever)
        index.register_blocks(
            request_id="ref",
            layer=0,
            blocks=[
                KVBlockMetadata(
                    request_id="ref",
                    layer=0,
                    token_start=0,
                    token_end=2,
                    block_id="handle-b0",
                    handle={"key": "chunk0"},
                )
            ],
        )

        loaded = index.load_ranges("ref", 0, [(0, 2)])

        assert loaded is not None
        assert seen == ["handle-b0"]
        assert loaded["resolved_block_count"] == 1
        assert loaded["materialized_from_blocks"] is True
        assert np.allclose(
            loaded["token_embeddings"],
            np.array([[7.0, 7.0], [8.0, 8.0]], dtype=np.float32),
        )
