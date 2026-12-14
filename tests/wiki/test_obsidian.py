"""Exercise the real MCP client, ADK tools and Telegram routing over test HTTP."""

import json
from typing import Any

import httpx
import pytest
from google.adk.tools import ToolContext

from blacki.features.wiki.storage import WikiStore
from blacki.features.wiki.tools import (
    TOOL_NAMES,
    WikiToolset,
    WikiTurn,
    obsidian_read,
    wiki_turn,
)

from .conftest import LOCATOR, OWNER, PATH
from .test_telegram import _bot, _send, _update

URL = "https://mac.example.ts.net/mcp"


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Serve a stateless Streamable HTTP endpoint at the network boundary."""
    monkeypatch.delenv("TELEGRAM_ACCESS_CODE", raising=False)
    monkeypatch.setenv("OBSIDIAN_MCP_OWNER_ID", str(OWNER))
    monkeypatch.setenv("OBSIDIAN_MCP_URL", URL)
    monkeypatch.setenv("OBSIDIAN_MCP_TOKEN", "test-value")
    received: list[dict[str, Any]] = []

    async def handle(
        transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        rpc = json.loads(await request.aread())
        received.append(rpc)
        assert str(request.url) == URL
        assert request.headers["Authorization"] == "Bearer test-value"
        method = rpc["method"]
        result: dict[str, Any]
        if method == "initialize":
            result = {
                "protocolVersion": rpc["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "test", "version": "1"},
            }
        elif method == "notifications/initialized":
            return httpx.Response(202)
        elif method == "tools/list":
            result = {
                "tools": [
                    {"name": name, "inputSchema": {"type": "object"}}
                    for name in ("wiki_read", "wiki_write")
                ]
            }
        else:
            assert method == "tools/call"
            assert rpc["params"]["name"] == "wiki_read"
            args = rpc["params"]["arguments"]
            path = args["path"]
            if path == "offline":
                raise httpx.ReadTimeout("private transport details")
            if path == "redirect":
                return httpx.Response(307, headers={"Location": URL + "/other"})
            text = json.dumps({"items": ["private-title.md", PATH]})
            if path == PATH and not args["outline"] and not args["query"]:
                text = json.dumps({"path": PATH, "text": "Example"})
            text = {"bad": "{}", "huge": "x" * 32769, "invalid": "{"}.get(path, text)
            result = {
                "isError": path == "error",
                "content": [{"type": "text", "text": text}],
            }
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": result}
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return received


def _turn(store: WikiStore, text: str = "Search Obsidian") -> WikiTurn:
    bot, _ = _bot(store)
    message = _update(text, 7).message
    assert message is not None
    turn = bot._wiki_message_turn(message)
    assert turn is not None
    return turn


async def test_only_requested_reads_reach_obsidian(
    store: WikiStore, context: ToolContext, requests: list[dict[str, Any]]
) -> None:
    with wiki_turn(_turn(store, "List my wiki")):
        assert {t.name for t in await WikiToolset().get_tools()} == TOOL_NAMES
        assert await obsidian_read() == {"status": "unavailable"}
    turn = _turn(store, "Use OBSIDIAN_read for the Plans section")
    with wiki_turn(turn):
        tools = {t.name: t for t in await WikiToolset().get_tools()}
        assert tools.keys() == TOOL_NAMES | {"obsidian_read"}
        assert not requests
        reader = tools["obsidian_read"]
        args = {"path": PATH, "section": "Plans", "offset": 9}
        assert await reader.run_async(args=args, tool_context=context) == {
            "status": "ok",
            "data": {"path": PATH, "text": "Example"},
        }
        assert not turn.read_paths
        assert (await obsidian_read(path=PATH, query="ana"))["status"] == "ok"
        assert (await obsidian_read(path=PATH, outline=True))["status"] == "ok"
    calls = [r["params"] for r in requests if r["method"] == "tools/call"]
    assert len(calls) == 3
    assert calls[0] == {
        "name": "wiki_read",
        "arguments": {**args, "query": "", "outline": False},
    }
    requests.clear()
    assert await obsidian_read() == {"status": "unavailable"}
    for other in (
        WikiTurn(store, None, 99, LOCATOR, message_id=1, obsidian_requested=True),
        WikiTurn(store, None, OWNER, LOCATOR, obsidian_requested=True),
        WikiTurn(
            store,
            None,
            OWNER,
            LOCATOR,
            message_id=1,
            synthetic=True,
            obsidian_requested=True,
        ),
    ):
        with wiki_turn(other):
            assert {t.name for t in await WikiToolset().get_tools()} == TOOL_NAMES
            assert await reader.run_async(args={}, tool_context=context) == {
                "status": "unavailable"
            }
    assert not requests


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("OBSIDIAN_MCP_TOKEN", ""),
        ("OBSIDIAN_MCP_URL", ""),
        ("OBSIDIAN_MCP_URL", "https://mac.example.ts.net@other.example/mcp"),
        ("OBSIDIAN_MCP_URL", "http://mac.example.ts.net/mcp"),
        ("OBSIDIAN_MCP_OWNER_ID", ""),
    ],
)
async def test_missing_or_invalid_configuration(
    store: WikiStore,
    requests: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: str,
) -> None:
    monkeypatch.setenv(key, value)
    with wiki_turn(_turn(store)):
        assert {t.name for t in await WikiToolset().get_tools()} == TOOL_NAMES
        assert await obsidian_read() == {"status": "unavailable"}
    assert not requests


async def test_private_probe_counts_only_and_honors_memory_pause(
    store: WikiStore, requests: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    bot, api = _bot(store)
    await _send(bot, "/obsidian", 1, forwarded=True)
    await _send(bot, "/obsidian", 2, chat_type="group")
    await _send(bot, "/obsidian", 3, sender=99)
    monkeypatch.setenv("OBSIDIAN_MCP_OWNER_ID", "99")
    await _send(bot, "/obsidian", 4)
    api.send_message.assert_not_called()
    monkeypatch.setenv("OBSIDIAN_MCP_OWNER_ID", str(OWNER))
    store.set_enabled(OWNER, False)
    await _send(bot, "/obsidian", 5)
    assert "unavailable" in api.send_message.call_args.kwargs["text"]
    assert not requests
    store.set_enabled(OWNER, True)
    await _send(bot, "/obsidian", 6)
    assert api.send_message.call_args.kwargs["text"] == (
        "Obsidian connected. Notes on the first page: 2."
    )
    assert [r["method"] for r in requests].count("tools/call") == 1


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("error", "read_failed"),
        ("bad", "read_failed"),
        ("huge", "read_failed"),
        ("invalid", "unavailable"),
        ("offline", "unavailable"),
        ("redirect", "unavailable"),
    ],
)
async def test_failure_is_bounded_and_private(
    path: str, status: str, store: WikiStore, requests: list[dict[str, Any]]
) -> None:
    with wiki_turn(_turn(store)):
        assert await obsidian_read(path=path) == {"status": status}
    assert len(requests) >= 3
    assert [r["method"] for r in requests].count("tools/call") == 1
