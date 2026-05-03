from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_prompt import DeltaEncoder, DeltaEncoderConfig, DeltaPromptLoss, DeltaPromptLossConfig, SoftPromptGenerator, SoftPromptGeneratorConfig
from matcher import AlignmentConfig, ExactMatcher, ExactMatcherConfig, SemanticMatcher, SemanticMatcherConfig, TokenAligner


def build_case(dim: int = 8):
    ref_tokens = [101, 11, 12, 13, 31, 22, 23, 77, 888]
    target_tokens = [101, 11, 12, 13, 21, 22, 23, 24, 999]
    rng = np.random.default_rng(0)
    ref_emb = rng.standard_normal((len(ref_tokens), dim), dtype=np.float32)
    target_emb = rng.standard_normal((len(target_tokens), dim), dtype=np.float32)
    target_emb[0:4] = ref_emb[0:4] + 0.01
    target_emb[5] = ref_emb[5] + 0.01
    target_emb[6] = ref_emb[6] + 0.01
    target_emb[4] = ref_emb[4] + 0.02
    target_emb[7] = ref_emb[7] + 0.05
    exact = ExactMatcher(ExactMatcherConfig(min_span_len=2)).match(target_tokens, ref_tokens)
    semantic = SemanticMatcher(SemanticMatcherConfig(top_k=3, min_score=0.10, fallback_to_global=True)).match(target_tokens, ref_tokens, target_emb, ref_emb)
    alignment = TokenAligner(AlignmentConfig(preserve_query_prefix=True, query_prefix_len=1, min_semantic_score=0.55)).align(target_tokens=target_tokens, ref_tokens=ref_tokens, exact_spans=exact, semantic_candidates=semantic)
    return torch.tensor(ref_emb, dtype=torch.float32), torch.tensor(target_emb, dtype=torch.float32), alignment


def test_delta_encoder_shapes_and_masks() -> None:
    ref_emb, target_emb, alignment = build_case()
    encoder = DeltaEncoder(DeltaEncoderConfig(hidden_dim=ref_emb.size(-1), min_edit_tokens=1))
    encoding = encoder(ref_emb, target_emb, alignment)
    assert encoding.delta_state.shape == (ref_emb.size(-1),)
    assert encoding.token_features.shape[0] == target_emb.size(0)
    assert encoding.token_features.shape[1] == encoder.token_feature_dim
    assert int(encoding.edit_mask.sum().item()) >= 1
    assert encoding.insertion_index >= 0


def test_soft_prompt_generator_and_compose() -> None:
    ref_emb, target_emb, alignment = build_case()
    encoder = DeltaEncoder(DeltaEncoderConfig(hidden_dim=ref_emb.size(-1)))
    encoding = encoder(ref_emb, target_emb, alignment)
    generator = SoftPromptGenerator(SoftPromptGeneratorConfig(hidden_dim=ref_emb.size(-1), num_virtual_tokens=6, insertion_strategy="before_first_edit"))
    output = generator(encoding)
    composed = generator.compose_with_target(target_emb, output)
    assert output.prompt_embeddings.shape == (6, ref_emb.size(-1))
    assert composed.shape[0] == target_emb.size(0) + 6
    assert 0 <= output.insertion_index <= target_emb.size(0)


def test_delta_prompt_loss_backward() -> None:
    ref_emb, target_emb, alignment = build_case()
    encoder = DeltaEncoder(DeltaEncoderConfig(hidden_dim=ref_emb.size(-1)))
    encoding = encoder(ref_emb, target_emb, alignment)
    generator = SoftPromptGenerator(SoftPromptGeneratorConfig(hidden_dim=ref_emb.size(-1), num_virtual_tokens=4))
    output = generator(encoding)
    criterion = DeltaPromptLoss(DeltaPromptLossConfig())
    losses = criterion(output, encoding)
    total = losses["total"]
    total.backward()
    assert torch.isfinite(total).item()
    grads = [p.grad for p in list(encoder.parameters()) + list(generator.parameters()) if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all().item() for g in grads)


if __name__ == "__main__":
    test_delta_encoder_shapes_and_masks()
    test_soft_prompt_generator_and_compose()
    test_delta_prompt_loss_backward()
    print("All delta_prompt tests passed.")
