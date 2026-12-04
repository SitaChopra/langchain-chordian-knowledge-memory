import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager

import httpx
import pytest
import uvicorn

from langchain_chordian_knowledge_memory import ConfigurationError, create_memory_tools

TEST_KEY = "test-only-not-a-live-credential"


@contextmanager
def serve(app):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="critical", access_log=False, lifespan="on")
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("Local test server did not start")
            time.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()


def memory_api(records):
    async def app(scope, receive, send):
        if scope["type"] != "http":
            return
        raw = b""
        while True:
            event = await receive()
            raw += event.get("body", b"")
            if not event.get("more_body", False):
                break
        headers = dict(scope["headers"])
        record = {
            "method": scope["method"],
            "path": scope["path"],
            "query": scope["query_string"].decode(),
            "headers": headers,
            "json": json.loads(raw) if raw else None,
        }
        records.append(record)
        if headers.get(b"authorization") != f"Bearer {TEST_KEY}".encode():
            status, result = 401, {"error": "unauthorized"}
        elif scope["path"] == "/api/v1/memory/search":
            status, result = 200, {"answer": "Found the answer.", "sources": []}
        elif scope["path"] == "/api/v1/memory/ingest":
            status, result = 200, {"id": "mem-123", "status": "accepted"}
        elif scope["path"].startswith("/api/v1/memory/graph/explore/"):
            status, result = 200, {"entity": "Acme"}
        else:
            status, result = 404, {"error": "not found"}
        body = json.dumps(result).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": body})

    return app


@pytest.fixture
def local_memory_api():
    records = []
    with serve(memory_api(records)) as endpoint:
        yield endpoint, records


def tool_by_name(endpoint, name, **kwargs):
    return next(
        tool
        for tool in create_memory_tools(endpoint=endpoint, api_key=TEST_KEY, **kwargs)
        if tool.name == name
    )


def test_requires_endpoint_and_key(monkeypatch):
    monkeypatch.delenv("CHORDIAN_MEMORY_ENDPOINT", raising=False)
    monkeypatch.delenv("CHORDIAN_MEMORY_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="CHORDIAN_MEMORY_ENDPOINT"):
        create_memory_tools()


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://remote.example",
        "https://user:password@memory.example",
        "https://memory.example:99999",
        "https://memory.example/path",
        "https://memory.example?key=value",
        "https://memory.example/#fragment",
        "file:///tmp/memory",
        "https:///missing-host",
    ],
)
def test_rejects_unsafe_endpoints(endpoint):
    with pytest.raises(ConfigurationError):
        create_memory_tools(endpoint=endpoint, api_key=TEST_KEY)


def test_rejects_invalid_key_and_redacts_config(monkeypatch):
    monkeypatch.setenv("CHORDIAN_MEMORY_ENDPOINT", "https://memory.example")
    for invalid_key in ("bad\nkey", "bad\rkey", "nön-ascii"):
        monkeypatch.setenv("CHORDIAN_MEMORY_API_KEY", invalid_key)
        with pytest.raises(ConfigurationError) as exc_info:
            create_memory_tools()
        assert invalid_key not in str(exc_info.value)
        assert invalid_key not in repr(exc_info.value)
    with pytest.raises(ConfigurationError, match="platform Search API key"):
        create_memory_tools(endpoint="https://memory.example", api_key="ck_test_fake")

    tools = create_memory_tools(endpoint="https://memory.example", api_key=TEST_KEY)
    assert [tool.name for tool in tools] == [
        "chordian_memory_search",
        "chordian_memory_save",
        "chordian_memory_get_entity",
    ]
    assert TEST_KEY not in repr(tools)


def test_search_tool_calls_memory_search_with_bearer_and_scopes(local_memory_api):
    endpoint, records = local_memory_api
    search = tool_by_name(endpoint, "chordian_memory_search", vault="DefaultVault")
    result = json.loads(
        search.invoke(
            {"query": "refund window", "top_k": 5, "space": "spc-1"}
        )
    )

    assert result["answer"] == "Found the answer."
    request = records[0]
    assert request["method"] == "POST"
    assert request["path"] == "/api/v1/memory/search"
    assert request["headers"][b"authorization"] == f"Bearer {TEST_KEY}".encode()
    assert request["headers"][b"x-chord-vault"] == b"DefaultVault"
    assert request["headers"][b"x-chord-space"] == b"spc-1"
    assert request["json"] == {
        "query": "refund window",
        "limit": 5,
        "top_k": 5,
    }


def test_async_save_tool_uses_ingest_routing(local_memory_api):
    endpoint, records = local_memory_api
    save = tool_by_name(endpoint, "chordian_memory_save")
    result = asyncio.run(
        save.ainvoke(
            {
                "content": "The Q4 review moved to Friday.",
                "metadata": {"source": "test"},
                "space": "spc-2",
            }
        )
    )

    assert json.loads(result)["status"] == "accepted"
    request = records[0]
    assert request["path"] == "/api/v1/memory/ingest"
    assert request["headers"][b"authorization"] == f"Bearer {TEST_KEY}".encode()
    assert request["headers"][b"x-chord-space"] == b"spc-2"
    assert request["json"] == {
        "content": "The Q4 review moved to Friday.",
        "metadata": {"source": "test"},
        "routing": {"vault_id": None, "space_id": "spc-2", "mode": "auto"},
    }


def test_entity_tool_uses_encoded_id_and_depth(local_memory_api):
    endpoint, records = local_memory_api
    entity = tool_by_name(endpoint, "chordian_memory_get_entity")
    result = json.loads(entity.invoke({"entity_id": "entity-1", "depth": 3}))

    assert result == {"entity": "Acme"}
    assert records[0]["path"] == "/api/v1/memory/graph/explore/entity-1"
    assert records[0]["query"] == "depth=3"


def test_environment_defaults(local_memory_api, monkeypatch):
    endpoint, records = local_memory_api
    monkeypatch.setenv("CHORDIAN_MEMORY_ENDPOINT", endpoint)
    monkeypatch.setenv("CHORDIAN_MEMORY_API_KEY", TEST_KEY)
    tools = create_memory_tools()
    search = next(tool for tool in tools if tool.name == "chordian_memory_search")

    asyncio.run(search.ainvoke({"query": "hello"}))

    assert records[0]["headers"][b"authorization"] == f"Bearer {TEST_KEY}".encode()


def test_redirect_response_does_not_follow_or_forward_key():
    received = []

    async def destination(scope, receive, send):
        if scope["type"] != "http":
            return
        received.append(dict(scope["headers"]).get(b"authorization"))
        await send(
            {"type": "http.response.start", "status": 200, "headers": []}
        )
        await send({"type": "http.response.body", "body": b"{}"})

    with serve(destination) as destination_url:
        async def redirect(scope, receive, send):
            if scope["type"] != "http":
                return
            await receive()
            await send(
                {
                    "type": "http.response.start",
                    "status": 307,
                    "headers": [(b"location", destination_url.encode())],
                }
            )
            await send({"type": "http.response.body", "body": b""})

        with serve(redirect) as endpoint:
            search = tool_by_name(endpoint, "chordian_memory_search")
            with pytest.raises(httpx.HTTPStatusError):
                search.invoke({"query": "hello"})

    assert received == []
