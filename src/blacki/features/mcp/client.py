"""Streamable HTTP with no credentials, redirects, proxy or dynamic registration."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent

from .registry import TOOL, Registry, Server


@asynccontextmanager
async def _session(server: Server) -> AsyncIterator[ClientSession]:
    async with (
        asyncio.timeout(12),
        httpx.AsyncClient(follow_redirects=False, trust_env=False) as client,
        streamable_http_client(server.url, http_client=client) as (rx, tx, _),
        ClientSession(rx, tx) as session,
    ):
        await session.initialize()
        yield session


async def discover(server: Server) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    async with _session(server) as session:
        cursor = None
        for _ in range(16):
            page = await session.list_tools(cursor=cursor)
            for tool in page.tools:
                if TOOL.fullmatch(tool.name) and (
                    server.name != "obsidian" or tool.name == "wiki_read"
                ):
                    catalog[tool.name] = tool.inputSchema
            cursor = page.nextCursor
            if not cursor:
                return catalog
        raise RuntimeError("Too many discovery pages")


async def call(
    registry: Registry, server: Server, tool: str, arguments: dict[str, Any]
) -> str:
    async with _session(server) as session:
        # A disconnect or permission change during setup must also take effect.
        current = (await asyncio.to_thread(registry.servers) or {}).get(server.name)
        if current != server or not current.permits(tool):
            raise PermissionError
        result = await session.call_tool(tool, arguments)
    if result.isError:
        raise ValueError
    text = "\n".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )
    if not text or len(text) > 32768:
        raise ValueError
    return text
