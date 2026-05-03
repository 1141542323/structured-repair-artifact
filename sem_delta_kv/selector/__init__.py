"""
selector package

提供：
- CacheBlendSelector: 基于 mismatch / 邻域扩张 / 上层传播的选择性重算
- KVShareDHDSelector: 基于 attention × value deviation 的 DHD 风格选择
- HybridSelector: 融合两类选择信号
"""

from .cacheblend_selector import (
    CacheBlendSelectorConfig,
    SelectionResult,
    CacheBlendSelector,
)
from .kvshare_dhd_selector import (
    KVShareDHDSelectorConfig,
    KVShareDHDSelector,
)
from .hybrid_selector import (
    HybridSelectorConfig,
    HybridSelector,
)

__all__ = [
    "CacheBlendSelectorConfig",
    "SelectionResult",
    "CacheBlendSelector",
    "KVShareDHDSelectorConfig",
    "KVShareDHDSelector",
    "HybridSelectorConfig",
    "HybridSelector",
]
