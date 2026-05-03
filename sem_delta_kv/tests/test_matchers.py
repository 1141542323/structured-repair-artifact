from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcher.aligner import AlignmentConfig, TokenAligner
from matcher.exact_matcher import ExactMatcher, ExactMatcherConfig, spans_to_tuples
from matcher.semantic_matcher import SemanticMatcher, SemanticMatcherConfig


def test_exact_long_span() -> None:
    target = [1, 2, 3, 4, 9]
    ref = [7, 1, 2, 3, 4, 8]

    matcher = ExactMatcher(ExactMatcherConfig(min_span_len=2))
    spans = matcher.match(target, ref)
    assert spans_to_tuples(spans) == [(0, 1, 4)]


def test_exact_repeated_token_bias_fix() -> None:
    # token 5 在 ref 中重复很多次，真正长 span 出现在后面
    target = [5, 100, 101, 102]
    ref = [5, 9, 5, 8, 5, 7, 5, 100, 101, 102]

    matcher = ExactMatcher(
        ExactMatcherConfig(
            min_span_len=2,
            max_ref_candidates_per_token=2,
            enforce_non_overlap=True,
        )
    )
    spans = matcher.match(target, ref)
    tuples = spans_to_tuples(spans)
    assert (0, 6, 4) in tuples, f"Expected long span near ref tail, got {tuples}"


def test_semantic_global_fallback_after_filter() -> None:
    # 让 LSH bucket 先命中一个很差的候选，但全局里有明显更好的候选
    target_tokens = [10]
    ref_tokens = [11, 10, 12]

    target_emb = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    ref_emb = np.array(
        [
            [0.10, 1.00, 0.0, 0.0],  # 差候选
            [1.00, 0.00, 0.0, 0.0],  # 真正好候选
            [0.00, 1.00, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    matcher = SemanticMatcher(
        SemanticMatcherConfig(
            use_rope=False,
            use_lsh=True,
            num_hash_planes=1,
            lsh_seed=0,
            top_k=2,
            fallback_to_global=True,
            fallback_top_k_global=3,
            min_score=0.80,
            exact_token_bonus=0.05,
            locality_bias=0.0,
        )
    )

    result = matcher.match(target_tokens, ref_tokens, target_emb, ref_emb)
    assert 0 in result, f"Expected fallback result, got {result}"
    assert result[0][0][0] == 1, f"Expected best ref idx 1, got {result}"


def test_aligner_segments_and_mismatch() -> None:
    target = [101, 11, 12, 13, 21, 22, 23, 999]
    ref = [101, 11, 12, 13, 31, 22, 23, 888]

    exact_spans = [(0, 0, 4)]
    semantic_candidates = {
        4: [(4, 0.62), (5, 0.71)],
        5: [(5, 0.95)],
        6: [(6, 0.96)],
    }

    aligner = TokenAligner(
        AlignmentConfig(
            preserve_query_prefix=True,
            query_prefix_len=1,
            prefer_exact=True,
            allow_ref_reuse=False,
            monotonic_bias=0.05,
            locality_bias=0.01,
            min_semantic_score=0.60,
        )
    )

    result = aligner.align(
        target_tokens=target,
        ref_tokens=ref,
        exact_spans=[
            type("Span", (), {"target_start": 0, "ref_start": 0, "length": 4, "score": 1.0})()
        ],
        semantic_candidates=semantic_candidates,
    )

    assert result.match_map[:4] == [0, 1, 2, 3]
    assert result.mismatch_mask[-1] is True
    assert result.segments[0] == (0, 0, 4)


def main() -> None:
    tests = [
        test_exact_long_span,
        test_exact_repeated_token_bias_fix,
        test_semantic_global_fallback_after_filter,
        test_aligner_segments_and_mismatch,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")


if __name__ == "__main__":
    main()
