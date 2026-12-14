"""Request bodies (OpenAI-compatible, extra fields tolerated)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    input: Any = None
    messages: list[Any] | None = None
    model: str = "embeddinggemma-2"
    encoding_format: str = "float"
    dimensions: int | None = None
    user: str | None = None
    prompt_name: str | None = None
    image_tokens: int | None = None  # vLLM image budget; accepted, unused


class RerankRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    query: str
    documents: list[Any]
    model: str = "hs-rerank-1"
    top_n: int | None = None


class DownloadRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    repo_id: str
    kind: str = "auto"


class ActivateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    model: str
    name: str | None = None


class ConfigRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    values: dict[str, Any]


class AccessRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    allow_ips: list[str] = []


class KeyCreateRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = ""
    allowed_ips: list[str] = []
    key: str | None = None      # caller may supply one instead of generating


class KeyPatchRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str | None = None
    enabled: bool | None = None
    allowed_ips: list[str] | None = None
