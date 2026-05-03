from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False


@dataclass
class SemanticMatcherConfig:
    # 是否先对 embedding 加 RoPE，再做相似度/LSH
    use_rope: bool = True
    rope_base: float = 10000.0

    # LSH 参数
    use_lsh: bool = True
    num_hash_planes: int = 16
    lsh_seed: int = 42

    # 每个 target token 最多保留多少个 ref candidates
    top_k: int = 5

    # 若 LSH bucket 为空，是否退化到全局检索
    fallback_to_global: bool = True
    fallback_top_k_global: int = 8

    # 最低语义分数
    min_score: float = 0.20

    # 小偏置：鼓励相同 token id、位置相近
    exact_token_bonus: float = 0.05
    locality_bias: float = 0.01

    # 是否对 query 前缀跳过语义匹配
    skip_query_prefix: bool = False
    query_prefix_len: int = 0


@dataclass
class SemanticMatchCandidate:
    target_idx: int
    ref_idx: int
    score: float


def _to_numpy_2d(x: Sequence[Sequence[float]]) -> np.ndarray:
    if not HAS_NUMPY:
        raise ImportError("SemanticMatcher requires numpy for array operations")
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape={arr.shape}")
    return arr


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if not HAS_NUMPY:
        raise ImportError("SemanticMatcher requires numpy for normalization operations")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norm, eps, None)


def _build_rope_angles(dim: int, positions: np.ndarray, base: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回 cos/sin，shape = [len(positions), dim//2]
    """
    if not HAS_NUMPY:
        raise ImportError("SemanticMatcher requires numpy for RoPE operations")
    half = dim // 2
    idx = np.arange(half, dtype=np.float32)
    inv_freq = 1.0 / (base ** (2.0 * idx / dim))
    theta = np.outer(positions.astype(np.float32), inv_freq)
    return np.cos(theta), np.sin(theta)


def apply_rope_to_embeddings(embeddings: np.ndarray, base: float = 10000.0) -> np.ndarray:
    """
    对 token embeddings 做一个轻量版 RoPE。
    要求最后一维是偶数。
    """
    if not HAS_NUMPY:
        raise ImportError("SemanticMatcher requires numpy for RoPE operations")
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be 2D")
    n, dim = embeddings.shape
    if dim % 2 != 0:
        raise ValueError(f"RoPE expects even embedding dim, got dim={dim}")

    half = dim // 2
    x1 = embeddings[:, :half]
    x2 = embeddings[:, half:]

    positions = np.arange(n, dtype=np.float32)
    cos, sin = _build_rope_angles(dim=dim, positions=positions, base=base)

    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return np.concatenate([out1, out2], axis=1)


class RandomHyperplaneLSH:
    """
    轻量 random-hyperplane LSH：
    - fit(ref_embeddings)
    - query(target_embedding) -> 同 bucket 的 ref indices
    """

    def __init__(self, dim: int, num_planes: int = 16, seed: int = 42):
        self.dim = dim
        self.num_planes = num_planes
        self.seed = seed

        rng = np.random.default_rng(seed)
        planes = rng.standard_normal((num_planes, dim), dtype=np.float32)
        self.planes = _l2_normalize(planes)
        self.bucket_to_indices: Dict[int, List[int]] = {}
        self.ref_embeddings: Optional[np.ndarray] = None

    def _hash_vec(self, vec: np.ndarray) -> int:
        proj = self.planes @ vec
        bits = (proj >= 0).astype(np.int32)
        code = 0
        for b in bits:
            code = (code << 1) | int(b)
        return code

    def fit(self, ref_embeddings: np.ndarray) -> None:
        self.ref_embeddings = ref_embeddings
        self.bucket_to_indices.clear()

        for idx, vec in enumerate(ref_embeddings):
            h = self._hash_vec(vec)
            self.bucket_to_indices.setdefault(h, []).append(idx)

    def query(self, vec: np.ndarray) -> List[int]:
        h = self._hash_vec(vec)
        return self.bucket_to_indices.get(h, [])


class SemanticMatcher:
    """
    语义 matcher：
    输入 target/ref token 与对应 embeddings，
    输出给 aligner 直接使用的:
        {target_idx: [(ref_idx, score), ...]}
    """

    def __init__(self, config: Optional[SemanticMatcherConfig] = None):
        self.config = config or SemanticMatcherConfig()

    def match(
        self,
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
        target_embeddings: Sequence[Sequence[float]],
        ref_embeddings: Sequence[Sequence[float]],
    ) -> Dict[int, List[Tuple[int, float]]]:
        if not HAS_NUMPY:
            raise ImportError("SemanticMatcher requires numpy for semantic matching operations")

        tgt = _to_numpy_2d(target_embeddings)
        ref = _to_numpy_2d(ref_embeddings)

        if len(target_tokens) != tgt.shape[0]:
            raise ValueError(
                f"len(target_tokens)={len(target_tokens)} != target_embeddings rows={tgt.shape[0]}"
            )
        if len(ref_tokens) != ref.shape[0]:
            raise ValueError(
                f"len(ref_tokens)={len(ref_tokens)} != ref_embeddings rows={ref.shape[0]}"
            )
        if tgt.shape[1] != ref.shape[1]:
            raise ValueError(
                f"embedding dim mismatch: target dim={tgt.shape[1]}, ref dim={ref.shape[1]}"
            )

        if self.config.use_rope:
            tgt = apply_rope_to_embeddings(tgt, base=self.config.rope_base)
            ref = apply_rope_to_embeddings(ref, base=self.config.rope_base)

        tgt = _l2_normalize(tgt)
        ref = _l2_normalize(ref)

        lsh = None
        if self.config.use_lsh:
            lsh = RandomHyperplaneLSH(
                dim=ref.shape[1],
                num_planes=self.config.num_hash_planes,
                seed=self.config.lsh_seed,
            )
            lsh.fit(ref)

        results: Dict[int, List[Tuple[int, float]]] = {}

        for t_idx in range(len(target_tokens)):
            if self.config.skip_query_prefix and t_idx < self.config.query_prefix_len:
                continue

            candidate_indices = self._collect_candidates(
                target_idx=t_idx,
                target_vec=tgt[t_idx],
                ref_matrix=ref,
                lsh=lsh,
            )

            scored = self._score_candidates(
                target_idx=t_idx,
                target_token=target_tokens[t_idx],
                target_vec=tgt[t_idx],
                ref_tokens=ref_tokens,
                ref_matrix=ref,
                candidate_indices=candidate_indices,
            )
            scored = self._filter_and_limit(scored, limit=self.config.top_k)

            # 修正点：
            # 以前只有在“完全没有打分候选”时才 fallback。
            # 现在只要过滤后为空，就允许 fallback 到 global，避免“LSH bucket 非空但全是垃圾候选”。
            if not scored and self.config.fallback_to_global:
                global_candidates = self._global_topk(
                    target_vec=tgt[t_idx],
                    ref_matrix=ref,
                    k=max(self.config.fallback_top_k_global, self.config.top_k),
                )
                scored = self._score_candidates(
                    target_idx=t_idx,
                    target_token=target_tokens[t_idx],
                    target_vec=tgt[t_idx],
                    ref_tokens=ref_tokens,
                    ref_matrix=ref,
                    candidate_indices=global_candidates,
                )
                scored = self._filter_and_limit(scored, limit=self.config.top_k)

            if scored:
                results[t_idx] = scored

        return results

    def match_flat(
        self,
        target_tokens: Sequence[int],
        ref_tokens: Sequence[int],
        target_embeddings: Sequence[Sequence[float]],
        ref_embeddings: Sequence[Sequence[float]],
    ) -> List[SemanticMatchCandidate]:
        """
        扁平输出版本，调试更方便。
        """
        nested = self.match(
            target_tokens=target_tokens,
            ref_tokens=ref_tokens,
            target_embeddings=target_embeddings,
            ref_embeddings=ref_embeddings,
        )
        flat: List[SemanticMatchCandidate] = []
        for t_idx, items in nested.items():
            for r_idx, score in items:
                flat.append(SemanticMatchCandidate(target_idx=t_idx, ref_idx=r_idx, score=score))
        return flat

    def _collect_candidates(
        self,
        target_idx: int,
        target_vec: np.ndarray,
        ref_matrix: np.ndarray,
        lsh: Optional[RandomHyperplaneLSH],
    ) -> List[int]:
        if lsh is None:
            return list(range(ref_matrix.shape[0]))

        bucket_indices = lsh.query(target_vec)
        if bucket_indices:
            return self._dedupe_keep_order(bucket_indices)

        if self.config.fallback_to_global:
            return self._global_topk(
                target_vec=target_vec,
                ref_matrix=ref_matrix,
                k=self.config.fallback_top_k_global,
            )
        return []

    def _global_topk(
        self,
        target_vec: np.ndarray,
        ref_matrix: np.ndarray,
        k: int,
    ) -> List[int]:
        sims = ref_matrix @ target_vec
        if len(sims) == 0:
            return []
        if k <= 0:
            return []

        if k >= len(sims):
            order = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, kth=k - 1)[:k]
            order = part[np.argsort(-sims[part])]
        return order.tolist()

    def _score_candidates(
        self,
        target_idx: int,
        target_token: int,
        target_vec: np.ndarray,
        ref_tokens: Sequence[int],
        ref_matrix: np.ndarray,
        candidate_indices: Sequence[int],
    ) -> List[Tuple[int, float]]:
        scored: List[Tuple[int, float]] = []

        for r_idx in self._dedupe_keep_order(candidate_indices):
            score = float(np.dot(target_vec, ref_matrix[r_idx]))

            # 同 token id 给一点小加成
            if target_token == ref_tokens[r_idx]:
                score += self.config.exact_token_bonus

            # 位置越近，给一点小偏置
            distance = abs(target_idx - r_idx)
            score -= self.config.locality_bias * distance

            scored.append((r_idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _filter_and_limit(
        self,
        scored: Sequence[Tuple[int, float]],
        limit: int,
    ) -> List[Tuple[int, float]]:
        filtered = [(r_idx, score) for r_idx, score in scored if score >= self.config.min_score]
        if limit <= 0:
            return filtered
        return filtered[:limit]

    @staticmethod
    def _dedupe_keep_order(indices: Sequence[int]) -> List[int]:
        seen = set()
        output: List[int] = []
        for idx in indices:
            if idx in seen:
                continue
            seen.add(idx)
            output.append(idx)
        return output


def flatten_semantic_candidates(
    candidates: Dict[int, List[Tuple[int, float]]]
) -> List[Tuple[int, int, float]]:
    """
    给 aligner.py 的 semantic_list_to_dict 反向调试用。
    """
    flat: List[Tuple[int, int, float]] = []
    for t_idx, items in candidates.items():
        for r_idx, score in items:
            flat.append((t_idx, r_idx, score))
    return flat


if __name__ == "__main__":
    # ===== 最小自测 =====
    if not HAS_NUMPY:
        print("Skipping semantic matcher test: numpy not available")
        exit(0)

    rng = np.random.default_rng(0)

    # 假装 8 个 target token，10 个 reference token，embedding dim=8
    target_tokens = [101, 11, 12, 13, 21, 22, 23, 999]
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 888, 999, 777]

    # 构造一组 embedding：
    # 让 target[0:4] ~ ref[0:4]
    # target[5] ~ ref[5], target[6] ~ ref[6], target[7] ~ ref[8]
    ref_emb = rng.standard_normal((len(ref_tokens), 8), dtype=np.float32)
    target_emb = rng.standard_normal((len(target_tokens), 8), dtype=np.float32)

    target_emb[0] = ref_emb[0] + 0.01
    target_emb[1] = ref_emb[1] + 0.01
    target_emb[2] = ref_emb[2] + 0.01
    target_emb[3] = ref_emb[3] + 0.01
    target_emb[5] = ref_emb[5] + 0.01
    target_emb[6] = ref_emb[6] + 0.01
    target_emb[7] = ref_emb[8] + 0.01

    matcher = SemanticMatcher(
        SemanticMatcherConfig(
            use_rope=True,
            use_lsh=True,
            num_hash_planes=12,
            top_k=3,
            min_score=0.10,
            exact_token_bonus=0.05,
            locality_bias=0.005,
            skip_query_prefix=False,
        )
    )

    result = matcher.match(
        target_tokens=target_tokens,
        ref_tokens=ref_tokens,
        target_embeddings=target_emb,
        ref_embeddings=ref_emb,
    )

    print("semantic candidates:")
    for t_idx, items in result.items():
        print(f"target[{t_idx}] -> {items}")
