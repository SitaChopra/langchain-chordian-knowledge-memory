"""LangChain tools for Chordian Knowledge Memory's REST API."""

from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

__all__ = ["ConfigurationError", "create_memory_tools"]


class ConfigurationError(ValueError):
    """Raised when the Memory API endpoint or key is missing or invalid."""


@dataclass(frozen=True)
class _Settings:
    endpoint: str = field(repr=False)
    api_key: str = field(repr=False)
    timeout: float = 60.0
    vault: str | None = None
    space: str | None = None

    def __post_init__(self) -> None:
        endpoint = self.endpoint.strip()
        api_key = self.api_key.strip()
        if not endpoint or not api_key:
            raise ConfigurationError(
                "Set CHORDIAN_MEMORY_ENDPOINT and CHORDIAN_MEMORY_API_KEY."
            )
        if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in endpoint):
            raise ConfigurationError("CHORDIAN_MEMORY_ENDPOINT contains invalid whitespace.")
        try:
            parsed = urlsplit(endpoint)
            hostname = parsed.hostname
            _ = parsed.port
        except ValueError:
            raise ConfigurationError("CHORDIAN_MEMORY_ENDPOINT is not a valid URL.") from None
        if (
            parsed.scheme not in {"http", "https"}
            or not hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ConfigurationError(
                "CHORDIAN_MEMORY_ENDPOINT must be an HTTP(S) origin without credentials, path, query, or fragment."
            )
        if parsed.scheme == "http":
            try:
                loopback = ipaddress.ip_address(hostname).is_loopback
            except ValueError:
                loopback = hostname.lower() == "localhost"
            if not loopback:
                raise ConfigurationError(
                    "Use HTTPS for remote Memory API endpoints; HTTP is allowed only for loopback tests."
                )
        if not api_key.isascii() or any(
            ord(char) < 32 or ord(char) == 127 for char in api_key
        ):
            raise ConfigurationError("CHORDIAN_MEMORY_API_KEY has invalid characters.")
        if api_key.startswith("ck_"):
            raise ConfigurationError(
                "Use a Memory key or OAuth token, not a platform Search API key."
            )
        if self.timeout <= 0:
            raise ConfigurationError("timeout must be greater than zero.")
        object.__setattr__(self, "endpoint", endpoint.rstrip("/"))
        object.__setattr__(self, "api_key", api_key)


class _SearchArgs(BaseModel):
    query: str = Field(min_length=1, description="Question to search in this memory.")
    top_k: int = Field(default=10, ge=1, description="Maximum results to return.")
    vault: str | None = Field(default=None, description="Optional vault scope.")
    space: str | None = Field(default=None, description="Optional Space scope.")


class _SaveArgs(BaseModel):
    content: str = Field(min_length=1, description="Text to save into memory.")
    metadata: dict[str, Any] = Field(default_factory=dict)
    vault: str | None = Field(default=None, description="Optional vault scope.")
    space: str | None = Field(default=None, description="Optional Space scope.")


class _EntityArgs(BaseModel):
    entity_id: str = Field(min_length=1)
    depth: int = Field(default=2, ge=1)


def _headers(
    settings: _Settings, vault: str | None = None, space: str | None = None
) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {settings.api_key}"}
    selected_vault = vault or settings.vault
    selected_space = space or settings.space
    if selected_vault:
        headers["X-Chord-Vault"] = selected_vault
    if selected_space:
        headers["X-Chord-Space"] = selected_space
    return headers


def _request(
    settings: _Settings,
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    vault: str | None = None,
    space: str | None = None,
) -> dict[str, Any]:
    with httpx.Client(
        base_url=settings.endpoint,
        headers=_headers(settings, vault, space),
        timeout=httpx.Timeout(settings.timeout, connect=5.0),
        follow_redirects=False,
    ) as client:
        response = client.request(method, path, json=payload, params=params)
        response.raise_for_status()
        return response.json()


async def _arequest(
    settings: _Settings,
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    vault: str | None = None,
    space: str | None = None,
) -> dict[str, Any]:
    async with httpx.AsyncClient(
        base_url=settings.endpoint,
        headers=_headers(settings, vault, space),
        timeout=httpx.Timeout(settings.timeout, connect=5.0),
        follow_redirects=False,
    ) as client:
        response = await client.request(method, path, json=payload, params=params)
        response.raise_for_status()
        return response.json()


def _json_result(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False)


def create_memory_tools(
    *,
    endpoint: str | None = None,
    api_key: str | None = None,
    vault: str | None = None,
    space: str | None = None,
    timeout: float = 60.0,
) -> list[StructuredTool]:
    """Create tools for Memory API search, save, and entity lookup.

    Defaults to ``CHORDIAN_MEMORY_ENDPOINT`` and ``CHORDIAN_MEMORY_API_KEY``.
    Memory keys are sent only as ``Authorization: Bearer`` headers.
    """
    settings = _Settings(
        endpoint=(
            os.environ.get("CHORDIAN_MEMORY_ENDPOINT", "")
            if endpoint is None
            else endpoint
        ),
        api_key=(
            os.environ.get("CHORDIAN_MEMORY_API_KEY", "")
            if api_key is None
            else api_key
        ),
        timeout=timeout,
        vault=vault,
        space=space,
    )

    def search_memory(
        query: str,
        top_k: int = 10,
        vault: str | None = None,
        space: str | None = None,
    ) -> str:
        result = _request(
            settings,
            "POST",
            "/api/v1/memory/search",
            payload={"query": query, "limit": top_k, "top_k": top_k},
            vault=vault,
            space=space,
        )
        return _json_result(result)

    async def asearch_memory(
        query: str,
        top_k: int = 10,
        vault: str | None = None,
        space: str | None = None,
    ) -> str:
        result = await _arequest(
            settings,
            "POST",
            "/api/v1/memory/search",
            payload={"query": query, "limit": top_k, "top_k": top_k},
            vault=vault,
            space=space,
        )
        return _json_result(result)

    def save_memory(
        content: str,
        metadata: dict[str, Any] | None = None,
        vault: str | None = None,
        space: str | None = None,
    ) -> str:
        selected_vault = vault or settings.vault
        selected_space = space or settings.space
        result = _request(
            settings,
            "POST",
            "/api/v1/memory/ingest",
            payload={
                "content": content,
                "metadata": metadata or {},
                "routing": {
                    "vault_id": selected_vault,
                    "space_id": selected_space,
                    "mode": "manual" if selected_vault else "auto",
                },
            },
            vault=vault,
            space=space,
        )
        return _json_result(result)

    async def asave_memory(
        content: str,
        metadata: dict[str, Any] | None = None,
        vault: str | None = None,
        space: str | None = None,
    ) -> str:
        selected_vault = vault or settings.vault
        selected_space = space or settings.space
        result = await _arequest(
            settings,
            "POST",
            "/api/v1/memory/ingest",
            payload={
                "content": content,
                "metadata": metadata or {},
                "routing": {
                    "vault_id": selected_vault,
                    "space_id": selected_space,
                    "mode": "manual" if selected_vault else "auto",
                },
            },
            vault=vault,
            space=space,
        )
        return _json_result(result)

    def get_memory_entity(entity_id: str, depth: int = 2) -> str:
        result = _request(
            settings,
            "GET",
            f"/api/v1/memory/graph/explore/{quote(entity_id, safe='')}",
            params={"depth": depth},
        )
        return _json_result(result)

    async def aget_memory_entity(entity_id: str, depth: int = 2) -> str:
        result = await _arequest(
            settings,
            "GET",
            f"/api/v1/memory/graph/explore/{quote(entity_id, safe='')}",
            params={"depth": depth},
        )
        return _json_result(result)

    return [
        StructuredTool.from_function(
            func=search_memory,
            coroutine=asearch_memory,
            name="chordian_memory_search",
            description=(
                "Run hybrid search across the configured Chordian Knowledge Memory. This is read-only."
            ),
            args_schema=_SearchArgs,
        ),
        StructuredTool.from_function(
            func=save_memory,
            coroutine=asave_memory,
            name="chordian_memory_save",
            description=(
                "Save text into the configured Chordian Knowledge Memory. This writes data."
            ),
            args_schema=_SaveArgs,
        ),
        StructuredTool.from_function(
            func=get_memory_entity,
            coroutine=aget_memory_entity,
            name="chordian_memory_get_entity",
            description=(
                "Explore an entity in the configured Chordian Knowledge Memory graph."
            ),
            args_schema=_EntityArgs,
        ),
    ]
