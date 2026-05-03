from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


@dataclass
class EncodedPrompt:
    text: str
    token_ids: List[int]
    embeddings: np.ndarray


class TokenEmbeddingAdapter:
    """Real token/embedding adapter for sem-delta benchmark."""

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer_name_or_path: Optional[str] = None,
        trust_remote_code: bool = True,
        dtype: str = "auto",
        device: str = "auto",
        padding_side: str = "left",
        embedding_source: str = "input_embeddings",
        hidden_state_layer: int = -1,
        **_: object,
    ):
        self.model_name_or_path = model_name_or_path
        self.tokenizer_name_or_path = tokenizer_name_or_path or model_name_or_path
        self.trust_remote_code = trust_remote_code
        self.dtype = dtype
        self.device = self._resolve_device(device)
        self.padding_side = padding_side
        self.embedding_source = embedding_source
        self.hidden_state_layer = hidden_state_layer
        self.tokenizer = None
        self.model = None
        self._loaded = False

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        return "cpu"

    def _resolve_torch_dtype(self):
        if torch is None:
            return None
        name = str(self.dtype).lower()
        if name == "auto":
            if self.device.startswith("cuda"):
                return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.float32
        if name == "float32":
            return torch.float32
        if name == "float16":
            return torch.float16
        if name == "bfloat16":
            return torch.bfloat16
        raise ValueError(f"Unsupported dtype={self.dtype}")

    def load(self) -> None:
        if self._loaded:
            return
        if torch is None:
            raise RuntimeError("PyTorch is not available")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name_or_path,
            trust_remote_code=self.trust_remote_code,
        )
        self.tokenizer.padding_side = self.padding_side
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=self._resolve_torch_dtype(),
        )
        self.model.eval()
        self.model.to(self.device)
        self._loaded = True

    def encode_prompt(self, prompt: str, add_special_tokens: bool = False) -> List[int]:
        self.load()
        return list(self.tokenizer(prompt, add_special_tokens=add_special_tokens)["input_ids"])

    def embed_token_ids(self, token_ids: Sequence[int]) -> np.ndarray:
        self.load()
        hidden_dim = int(self.model.get_input_embeddings().weight.shape[1])
        if len(token_ids) == 0:
            return np.zeros((0, hidden_dim), dtype=np.float32)
        ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            emb = self.model.get_input_embeddings()(ids)
        return emb[0].detach().float().cpu().numpy()

    def hidden_states_from_prompt(self, prompt: str, add_special_tokens: bool = False) -> np.ndarray:
        self.load()
        encoded = self.tokenizer(prompt, add_special_tokens=add_special_tokens, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.inference_mode():
            out = self.model(**encoded, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[self.hidden_state_layer]
        return hs[0].detach().float().cpu().numpy()

    def encode_and_embed(self, prompt: str, add_special_tokens: bool = False) -> EncodedPrompt:
        token_ids = self.encode_prompt(prompt, add_special_tokens=add_special_tokens)
        if self.embedding_source == "input_embeddings":
            emb = self.embed_token_ids(token_ids)
        elif self.embedding_source == "hidden_states":
            emb = self.hidden_states_from_prompt(prompt, add_special_tokens=add_special_tokens)
        else:
            raise ValueError(f"Unsupported embedding_source={self.embedding_source}")
        if emb.shape[0] != len(token_ids):
            raise ValueError(
                f"embedding rows ({emb.shape[0]}) != token length ({len(token_ids)})"
            )
        return EncodedPrompt(text=prompt, token_ids=token_ids, embeddings=emb)

    def measure_prefill(self, prompt: str) -> float:
        self.load()
        encoded = self.tokenizer(prompt, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True) if self.device.startswith("cuda") else None
        end = torch.cuda.Event(enable_timing=True) if self.device.startswith("cuda") else None
        import time
        if start is not None and end is not None:
            start.record()
            with torch.inference_mode():
                _ = self.model(**encoded, use_cache=True)
            end.record()
            torch.cuda.synchronize()
            return float(start.elapsed_time(end))
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = self.model(**encoded, use_cache=True)
        return float((time.perf_counter() - t0) * 1000.0)

    def generate(self, prompt: str, max_new_tokens: int = 32):
        self.load()
        from dataclasses import dataclass
        @dataclass
        class _Result:
            total_generate_ms: float
            generated_text: str
            generated_completion: str
            generated_token_count: int
        encoded = self.tokenizer(prompt, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        input_len = int(encoded["input_ids"].shape[1])
        import time
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        elapsed_ms = float((time.perf_counter() - t0) * 1000.0)
        out_ids = out[0].detach().cpu().tolist()
        full_text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        completion_ids = out_ids[input_len:]
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        return _Result(
            total_generate_ms=elapsed_ms,
            generated_text=full_text,
            generated_completion=completion_text,
            generated_token_count=len(completion_ids),
        )
