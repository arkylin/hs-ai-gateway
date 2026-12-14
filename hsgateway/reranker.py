"""Rerank worker: a CrossEncoder with optional int8 linear layers.

int8 matters on Pascal: the same card runs 29.5 TOPS of int8 GEMM against
7.5 TFLOP/s of fp32, which turns ~97 ms into ~41 ms per 512-token document.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

import numpy as np

from . import runtime
from .config import Settings

_INT8_CLASS: Any = None


def _int8_class() -> Any:
    """Build Int8Linear once, after torch is imported."""
    global _INT8_CLASS
    if _INT8_CLASS is not None:
        return _INT8_CLASS
    torch = runtime.torch_module()

    class Int8Linear(torch.nn.Module):
        """Per-channel int8 weights, per-token int8 activations, DP4A GEMM.

        torch._int_mm needs N % 8 == 0 and more than 16 rows, so small heads
        and short batches fall back to fp32 padding instead of failing.
        """

        def __init__(self, linear: Any):
            super().__init__()
            weight = linear.weight.detach().float()
            scale = (weight.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            self.register_buffer(
                "qb",
                torch.round(weight / scale[:, None]).clamp(-127, 127).to(torch.int8).t().contiguous(),
            )
            self.register_buffer("sw", scale)
            self.bias = None if linear.bias is None else linear.bias.detach().float().clone()

        def forward(self, x: Any) -> Any:
            lead = x.shape[:-1]
            flat = x.reshape(-1, x.shape[-1]).float()
            sx = (flat.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
            qx = torch.round(flat / sx).clamp(-127, 127).to(torch.int8)
            rows = qx.shape[0]
            pad = 0
            if rows < 17:  # cublasLt int8 needs M > 16
                pad = 17 - rows
                qx = torch.cat([qx, qx.new_zeros(pad, qx.shape[1])], 0)
                sx = torch.cat([sx, sx.new_full((pad, 1), 1e-8)], 0)
            out = torch._int_mm(qx, self.qb)
            if pad:
                out, sx = out[:rows], sx[:rows]
            out = out.float() * sx * self.sw
            if self.bias is not None:
                out = out + self.bias
            return out.reshape(*lead, -1)

    _INT8_CLASS = Int8Linear
    return _INT8_CLASS


class Reranker:
    def __init__(self, settings: Settings):
        sentence_transformers = runtime.require_sentence_transformers()
        CrossEncoder = sentence_transformers.CrossEncoder
        torch = runtime.torch_module()
        self.s = settings
        self.device = runtime.resolve_device(settings.device)
        self.int8 = bool(settings.rerank_int8) and hasattr(torch, "_int_mm")
        # In int8 mode the backbone stays fp32: bf16 element-wise ops are emulated
        # on Pascal and end up slower than fp32.
        self.dtype = (runtime.torch_module().float32 if self.int8
                      else runtime.resolve_dtype(settings.rerank_dtype, self.device))
        self.name = settings.rerank_name
        path = settings.resolve_model(settings.rerank_model)
        self.path = path
        started = time.perf_counter()
        self.model = CrossEncoder(path, device=self.device,
                                  model_kwargs={"torch_dtype": self.dtype},
                                  max_length=settings.rerank_max_tokens)
        self.int8_layers = 0
        if self.int8:
            self.int8_layers = self._quantize()
            print(f"[init] {path.rsplit('/', 1)[-1]} int8 layers={self.int8_layers}", flush=True)
            if self.int8_layers:
                # the fp32 weights are unreferenced but still cached by the
                # allocator: hand roughly 1 GB back before serving
                runtime.empty_cache()
        self.aliases = tuple(sorted(settings.rerank_aliases))
        self.lock = threading.Lock()
        print(f"[init] rerank {self.name} path={path} device={self.device} "
              f"int8={self.int8} layers={self.int8_layers} "
              f"max_tokens={settings.rerank_max_tokens} "
              f"loaded_in={time.perf_counter() - started:.1f}s", flush=True)

    def _quantize(self) -> int:
        torch = runtime.torch_module()
        cls = _int8_class()
        count = 0
        for name, module in list(self.model.model.named_modules()):
            if not isinstance(module, torch.nn.Linear):
                continue
            if module.in_features < 512 or module.out_features < 64 or module.out_features % 8:
                continue  # shapes the int8 GEMM cannot take stay in fp32
            parent, parts = self.model.model, name.split(".")
            for part in parts[:-1]:
                parent = getattr(parent, part)
            try:
                setattr(parent, parts[-1], cls(module))
            except RuntimeError:  # pragma: no cover - exotic architectures
                continue
            count += 1
        return count

    def info(self) -> dict:
        return {
            "name": self.name,
            "path": str(self.path),
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "int8": self.int8,
            "int8_layers": self.int8_layers,
            "max_tokens": self.s.rerank_max_tokens,
            "aliases": list(self.aliases),
            "batch": self.s.rerank_batch,
        }

    def score(self, query: str, documents: list[Any]) -> dict:
        torch = runtime.torch_module()
        s = self.s
        query = query[: s.rerank_max_chars] if s.rerank_max_chars > 0 else query
        texts = [d if isinstance(d, str) else (d.get("text") or "") for d in documents]
        if s.rerank_max_chars > 0:
            texts = [t[: s.rerank_max_chars] for t in texts]
        if not texts:
            return {"lengths": [], "scores": [], "batches": 0, "elapsed": 0.0}

        scores = np.zeros(len(texts), dtype=float)
        started = time.perf_counter()
        encoded = self.model.tokenizer([query] * len(texts), texts, add_special_tokens=True,
                                       truncation=True, max_length=s.rerank_max_tokens)
        lengths = [len(x) for x in encoded["input_ids"]]
        by_length = sorted(range(len(texts)), key=lambda i: lengths[i])
        batches = 0
        try:
            start = 0
            while start < len(texts):
                # batch = min(BATCH, budget / longest in batch), never below 8
                longest = lengths[by_length[start]]
                size = max(min(8, len(texts) - start),
                           min(s.rerank_batch, s.rerank_token_budget // max(longest, 1)))
                idx = by_length[start:start + size]
                pairs = [(query, texts[i]) for i in idx]
                batch_max = max(lengths[i] for i in idx)
                with self.lock:
                    chunk = self._predict(pairs, batch_max)
                for offset, i in enumerate(idx):
                    scores[i] = chunk[offset]
                start += len(idx)
                batches += 1
        finally:
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
        return {
            "lengths": lengths,
            "scores": scores,
            "batches": batches,
            "elapsed": time.perf_counter() - started,
            "texts": texts,
        }

    def _predict(self, pairs: list[tuple[str, str]], max_length: int) -> list[float]:
        torch = runtime.torch_module()
        try:
            out = self.model.predict(pairs, batch_size=len(pairs), max_length=max_length,
                                     convert_to_numpy=True, show_progress_bar=False)
            return [float(x) for x in np.asarray(out).reshape(-1)]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(pairs) == 1:
                print("[warn] single rerank pair still OOM", file=sys.stderr, flush=True)
                raise
            middle = len(pairs) // 2
            return self._predict(pairs[:middle], max_length) + self._predict(pairs[middle:], max_length)
