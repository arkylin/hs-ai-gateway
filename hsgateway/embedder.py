"""Embedding worker: one SentenceTransformer, one GPU lock, OOM-safe batching."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

import numpy as np

from . import runtime
from .config import Settings


def log(message: str) -> None:
    print(message, flush=True)


class Embedder:
    def __init__(self, settings: Settings):
        sentence_transformers = runtime.require_sentence_transformers()
        SentenceTransformer = sentence_transformers.SentenceTransformer
        runtime.torch_module()
        self.s = settings
        self.device = runtime.resolve_device(settings.device)
        self.dtype = runtime.resolve_dtype(settings.embed_dtype, self.device)
        path = settings.resolve_model(settings.embed_model)
        started = time.perf_counter()
        self.model = SentenceTransformer(
            path, device=self.device, model_kwargs={"torch_dtype": self.dtype}
        )
        self.name = settings.embed_name
        self.path = path
        self.dims = (settings.embed_dims
                     or self._detect_dims()
                     or 768)
        self.prompt_names: list[str] = sorted(getattr(self.model, "prompts", {}) or [])
        self.modalities: list[str] = list(getattr(self.model, "modalities", ["text"]) or ["text"])
        self.max_seq = int(getattr(self.model, "max_seq_length", 0) or 0)
        self.lock = threading.Lock()
        log(f"[init] embed {self.name} path={path} device={self.device} "
            f"dtype={str(self.dtype).replace('torch.', '')} dims={self.dims} "
            f"modalities={self.modalities} loaded_in={time.perf_counter() - started:.1f}s")

    def _detect_dims(self) -> int:
        # sentence-transformers 6 renamed this method; keep both spellings working
        for attribute in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
            method = getattr(self.model, attribute, None)
            if method is None:
                continue
            try:
                return int(method() or 0)
            except Exception:  # pragma: no cover - model dependent
                continue
        return 0

    def info(self) -> dict:
        return {
            "name": self.name,
            "path": str(self.path),
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "dims": self.dims,
            "modalities": self.modalities,
            "prompt_names": self.prompt_names,
            "max_seq": self.max_seq,
        }

    def count_tokens(self, texts: list[str]) -> int:
        if not texts:
            return 0
        try:
            encoded = self.model.tokenizer(texts, add_special_tokens=True)
            return int(sum(len(ids) for ids in encoded["input_ids"]))
        except Exception:  # pragma: no cover
            return sum(len(t.split()) for t in texts)

    def encode(self, inputs: list[Any], prompt_name: str | None) -> np.ndarray:
        media = any(not isinstance(item, str) for item in inputs)
        try:
            if media:
                # one media item needs roughly 1.2 GB of workspace: encode serially
                # and hand the cache back after each item, otherwise the second
                # image already fills an 8 GB card.
                self.lock.acquire()
                try:
                    vectors = []
                    for item in inputs:
                        encoded = self.model.encode(
                            [item], normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False, batch_size=1,
                        )
                        vectors.append(np.asarray(encoded, dtype=np.float32).reshape(-1))
                        runtime.empty_cache()
                finally:
                    self.lock.release()
                return np.stack(vectors)
            return self._encode_texts([str(item) for item in inputs], prompt_name)
        finally:
            runtime.empty_cache()

    def _encode_texts(self, texts: list[str], prompt_name: str | None) -> np.ndarray:
        lengths: list[int] = []
        for text in texts:
            try:
                lengths.append(len(self.model.tokenizer(text, add_special_tokens=True)["input_ids"]))
            except Exception:
                lengths.append(len(text) // 2 + 1)

        vectors: list[np.ndarray] = []
        start = 0
        while start < len(texts):
            chunk_tokens = 0
            end = start
            while end < len(texts) and end - start < self.s.encode_batch:
                nxt = lengths[end]
                if end > start and chunk_tokens + nxt > self.s.text_token_budget:
                    break
                chunk_tokens += nxt
                end += 1
            vectors.extend(self._encode_chunk(texts[start:end], prompt_name))
            start = end
        return np.stack(vectors)

    def _encode_chunk(self, texts: list[str], prompt_name: str | None) -> list[np.ndarray]:
        torch = runtime.torch_module()
        try:
            with self.lock:  # let the lock go once per batch, not for the whole request
                encoded = self.model.encode(
                    texts, normalize_embeddings=True, convert_to_numpy=True,
                    prompt_name=prompt_name, show_progress_bar=False, batch_size=len(texts),
                )
            return [np.asarray(v, dtype=np.float32) for v in encoded]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(texts) == 1:
                return [self._encode_truncated(texts[0], prompt_name)]
            middle = len(texts) // 2
            return (self._encode_chunk(texts[:middle], prompt_name)
                    + self._encode_chunk(texts[middle:], prompt_name))

    def _encode_truncated(self, text: str, prompt_name: str | None) -> np.ndarray:
        torch = runtime.torch_module()
        try:
            limited = self.model.tokenizer.decode(
                self.model.tokenizer(text, add_special_tokens=True)["input_ids"][
                    : self.s.max_text_tokens],
                skip_special_tokens=True,
            )
        except Exception:
            limited = text[: self.s.max_text_tokens * 2]
        with self.lock:
            encoded = self.model.encode(
                [limited], normalize_embeddings=True, convert_to_numpy=True,
                prompt_name=prompt_name, show_progress_bar=False, batch_size=1,
            )
        torch.cuda.empty_cache()
        print(f"[warn] truncated one input to {self.s.max_text_tokens} tokens after OOM",
              file=sys.stderr, flush=True)
        return np.asarray(encoded, dtype=np.float32).reshape(-1)

