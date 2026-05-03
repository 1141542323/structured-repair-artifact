# SPDX-License-Identifier: Apache-2.0
"""Runtime helpers for sem-delta KV reuse planning and execution."""

from .cache_index import KVIndex
from .decode_recompute import DecodeRecompute, DecodeRecomputeController
from .executor import ReuseExecutor
from .kv_gather import KVGather
from .lmcache_bridge import build_lmcache_segment_request_configs
from .reuse_plan import ReuseExecutionPlan, ReusePlan
from .selective_prefill_planner import (
    SelectivePrefillPlan,
    SelectivePrefillPlanner,
    SelectivePrefillPlannerConfig,
)

# Optional imports that may require additional dependencies
try:
    from .kv_fuser import (
        KVFuser,
        KVFuserConfig,
        KVFusionPlan,
        KVFusionResult,
    )
except ImportError:
    pass

try:
    from .scheduler import (
        LayerSchedule,
        RuntimeScheduleResult,
        RuntimeScheduler,
        RuntimeSchedulerConfig,
    )
except ImportError:
    pass

try:
    from .decode_recompute import (
        DecodeRecomputeConfig,
        DecodeRecomputeResult,
        DecodeRecomputeState,
    )
except ImportError:
    pass

__all__ = [
    "ReusePlan",
    "ReuseExecutionPlan",
    "KVIndex",
    "KVGather",
    "ReuseExecutor",
    "DecodeRecompute",
    "DecodeRecomputeController",
    "build_lmcache_segment_request_configs",
    "SelectivePrefillPlan",
    "SelectivePrefillPlanner",
    "SelectivePrefillPlannerConfig",
]
