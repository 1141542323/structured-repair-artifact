"""
matcher package

提供：
- ExactMatcher: 精确连续 span 匹配
- SemanticMatcher: 语义 token 级候选匹配
- TokenAligner: 融合 exact / semantic 结果，生成 target->reference 对齐映射
"""

from .aligner import (
    MatchType,
    TokenMatch,
    ExactSpanMatch,
    AlignmentConfig,
    AlignmentResult,
    TokenAligner,
    spans_to_exact_matches,
    semantic_list_to_dict,
)

from .exact_matcher import (
    ExactMatcherConfig,
    ExactMatcher,
    spans_to_tuples,
)

from .semantic_matcher import (
    SemanticMatcherConfig,
    SemanticMatchCandidate,
    SemanticMatcher,
    flatten_semantic_candidates,
)

__all__ = [
    # aligner
    "MatchType",
    "TokenMatch",
    "ExactSpanMatch",
    "AlignmentConfig",
    "AlignmentResult",
    "TokenAligner",
    "spans_to_exact_matches",
    "semantic_list_to_dict",
    # exact matcher
    "ExactMatcherConfig",
    "ExactMatcher",
    "spans_to_tuples",
    # semantic matcher
    "SemanticMatcherConfig",
    "SemanticMatchCandidate",
    "SemanticMatcher",
    "flatten_semantic_candidates",
]
