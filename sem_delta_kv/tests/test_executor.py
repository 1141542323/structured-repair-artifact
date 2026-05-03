# SPDX-License-Identifier: Apache-2.0

import pytest
from unittest.mock import Mock

import numpy as np

from ..runtime.cache_index import KVBlockMetadata
from ..runtime.executor import ReuseExecutor
from ..runtime.kv_fuser import KVFuser
from ..runtime.reuse_plan import ReuseExecutionPlan, ReusePlan


class TestReuseExecutor:
    """Test cases for ReuseExecutor class."""

    def test_executor_initialization(self):
        """Test ReuseExecutor initialization with mocked dependencies."""
        mock_cache_index = Mock()
        mock_kv_gather = Mock()
        mock_decode_recompute = Mock()
        mock_reference_store = Mock()

        executor = ReuseExecutor(
            cache_index=mock_cache_index,
            kv_gather=mock_kv_gather,
            decode_recompute=mock_decode_recompute,
            reference_store=mock_reference_store
        )

        assert executor.cache_index == mock_cache_index
        assert executor.kv_gather == mock_kv_gather
        assert executor.decode_recompute == mock_decode_recompute
        assert executor.reference_store == mock_reference_store

    def test_run_with_reuse_only(self):
        """Test executor run with tokens that are only reused (no recomputation)."""
        # Setup mocks
        mock_cache_index = Mock()
        mock_kv_gather = Mock()
        mock_decode_recompute = Mock()
        mock_reference_store = Mock()

        # Mock return values
        mock_ref_kv = {
            "token_embeddings": np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32),
            "token_ids": [10, 11],
        }
        mock_cache_index.load_ranges.return_value = mock_ref_kv
        mock_gathered_kv = {
            "token_embeddings": np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32),
            "token_ids": [10, 11],
        }
        mock_kv_gather.gather_by_plan.return_value = mock_gathered_kv

        executor = ReuseExecutor(
            cache_index=mock_cache_index,
            kv_gather=mock_kv_gather,
            decode_recompute=mock_decode_recompute,
            reference_store=mock_reference_store
        )

        # Create reuse plan with only reuse (no recompute)
        plan = ReusePlan(
            ref_request_id="ref_123",
            old_to_new_map={0: 0, 1: 1},
            reuse_mask=[True, True],
            recompute_mask=[False, False],
            confidence=0.9
        )

        result = executor.run(plan, "test prompt", "req_456", layer=0)

        # Verify calls
        mock_cache_index.load_ranges.assert_called_once_with(
            "ref_123",
            0,
            [(0, 2)],
        )
        called_plan = mock_kv_gather.gather_by_plan.call_args.args[1]
        assert isinstance(called_plan, ReuseExecutionPlan)
        assert called_plan.runtime_retrieve_ranges == [(0, 2)]
        # decode_recompute should not be called since no recompute_mask is True
        mock_decode_recompute.recompute.assert_not_called()
        mock_cache_index.register.assert_called_once()

        assert result is not None
        assert 'token_embeddings' in result

    def test_run_with_recompute(self):
        """Test executor run with tokens that need recomputation."""
        # Setup mocks
        mock_cache_index = Mock()
        mock_kv_gather = Mock()
        mock_decode_recompute = Mock()
        mock_reference_store = Mock()

        # Mock return values
        mock_ref_kv = {
            "token_embeddings": np.array([[1.0, 1.0], [2.0, 2.0]], dtype=np.float32),
            "token_ids": [10, 11],
        }
        mock_cache_index.load_ranges.return_value = mock_ref_kv
        mock_gathered_kv = {
            "token_embeddings": np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32),
            "token_ids": [10, None],
        }
        mock_kv_gather.gather_by_plan.return_value = mock_gathered_kv
        mock_recomputed_kv = {
            "token_embeddings": np.array([[9.0, 9.0]], dtype=np.float32),
            "token_ids": [99],
        }
        mock_decode_recompute.recompute.return_value = mock_recomputed_kv

        executor = ReuseExecutor(
            cache_index=mock_cache_index,
            kv_gather=mock_kv_gather,
            decode_recompute=mock_decode_recompute,
            reference_store=mock_reference_store
        )

        # Create reuse plan with recomputation
        plan = ReusePlan(
            ref_request_id="ref_123",
            old_to_new_map={0: 0, 1: 1},
            reuse_mask=[True, False],
            recompute_mask=[False, True],
            confidence=0.8
        )

        result = executor.run(plan, "test prompt", "req_456", layer=0)

        # Verify calls
        mock_cache_index.load_ranges.assert_called_once_with(
            "ref_123",
            0,
            [(0, 1)],
        )
        called_plan = mock_kv_gather.gather_by_plan.call_args.args[1]
        assert isinstance(called_plan, ReuseExecutionPlan)
        assert called_plan.recompute_indices == [1]
        mock_decode_recompute.recompute.assert_called_once_with("test prompt", [1])
        mock_cache_index.register.assert_called_once()

        assert result is not None
        assert 'token_embeddings' in result
        assert np.allclose(result["token_embeddings"][0], np.array([1.0, 1.0]))
        assert np.allclose(result["token_embeddings"][1], np.array([9.0, 9.0]))

    def test_run_reference_kv_not_found(self):
        """Test executor run when reference KV is not found."""
        mock_cache_index = Mock()
        mock_cache_index.load_ranges.return_value = None

        executor = ReuseExecutor(
            cache_index=mock_cache_index,
            kv_gather=Mock(),
            decode_recompute=Mock(),
            reference_store=Mock()
        )

        plan = ReusePlan(
            ref_request_id="missing_ref",
            old_to_new_map={},
            reuse_mask=[],
            recompute_mask=[],
            confidence=1.0
        )

        with pytest.raises(ValueError, match="Reference KV not found"):
            executor.run(plan, "test prompt", "req_456", layer=0)

    def test_run_with_kv_fuser_respects_runtime_ranges(self):
        """Test executor fusion path clips reuse to runtime retrievable ranges."""
        mock_cache_index = Mock()
        mock_decode_recompute = Mock()
        mock_reference_store = Mock()
        ref_kv = {
            "token_embeddings": np.array(
                [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
                dtype=np.float32,
            ),
            "token_ids": [10, 11, 12, 13],
        }
        mock_cache_index.load_ranges.return_value = ref_kv
        mock_decode_recompute.recompute.return_value = {
            "token_embeddings": np.array([[-9.0, -9.0]], dtype=np.float32),
            "token_ids": [99],
        }

        executor = ReuseExecutor(
            cache_index=mock_cache_index,
            kv_gather=Mock(),
            decode_recompute=mock_decode_recompute,
            kv_fuser=KVFuser(),
            reference_store=mock_reference_store,
        )
        plan = ReuseExecutionPlan(
            ref_request_id="ref_123",
            target_len=4,
            planner_reuse_ranges=[(0, 1), (3, 4)],
            runtime_retrieve_ranges=[(0, 1)],
            recompute_indices=[2],
            reorder_index=[0, -1, -1, 3],
        )

        result = executor.run(plan, "test prompt", "req_456", layer=0)

        assert np.allclose(result["token_embeddings"][0], np.array([1.0, 1.0]))
        assert np.allclose(result["token_embeddings"][2], np.array([-9.0, -9.0]))
        assert np.allclose(result["token_embeddings"][3], np.array([0.0, 0.0]))
        assert result["stats"]["actual_reused_tokens"] == 1
        assert result["stats"]["unresolved_tokens"] == 2

    def test_run_with_kv_fuser_registers_reused_blocks(self):
        """Test executor output carries current-request block registrations."""
        mock_cache_index = Mock()
        mock_decode_recompute = Mock()
        ref_kv = {
            "token_embeddings": np.array(
                [[1.0, 1.0], [2.0, 2.0]],
                dtype=np.float32,
            ),
            "token_ids": [10, 11],
            "kv_blocks": [
                KVBlockMetadata(
                    request_id="ref_123",
                    layer=0,
                    token_start=0,
                    token_end=2,
                    block_id="ref-block-0",
                    handle={"key": "chunk-0"},
                    kv_cache={
                        "token_embeddings": np.array(
                            [[1.0, 1.0], [2.0, 2.0]],
                            dtype=np.float32,
                        ),
                        "token_ids": [10, 11],
                    },
                )
            ],
        }
        mock_cache_index.load_ranges.return_value = ref_kv

        executor = ReuseExecutor(
            cache_index=mock_cache_index,
            kv_gather=Mock(),
            decode_recompute=mock_decode_recompute,
            kv_fuser=KVFuser(),
            reference_store=Mock(),
        )
        plan = ReuseExecutionPlan(
            ref_request_id="ref_123",
            target_len=2,
            planner_reuse_ranges=[(0, 2)],
            runtime_retrieve_ranges=[(0, 2)],
            recompute_indices=[],
            reorder_index=[0, 1],
        )

        result = executor.run(plan, "test prompt", "req_456", layer=0)

        assert "kv_blocks" in result
        assert len(result["kv_blocks"]) == 1
        block = result["kv_blocks"][0]
        assert block.request_id == "req_456"
        assert block.token_start == 0
        assert block.token_end == 2
        assert block.handle == {"key": "chunk-0"}
        mock_cache_index.register.assert_called_once()

    # TODO: Add more tests for error handling, edge cases, and integration scenarios
