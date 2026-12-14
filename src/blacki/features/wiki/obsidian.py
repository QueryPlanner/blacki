"""Read one page of results from the operator's private Obsidian MCP server."""

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent


@dataclass(frozen=True, repr=False)
class Obsidian:
    url: str
    token: str

    @classmethod
    def for_owner(cls, owner: int) -> "Obsidian | None":
        if str(owner) != os.getenv("OBSIDIAN_MCP_OWNER_ID"):
            return None
        url = os.getenv("OBSIDIAN_MCP_URL", "")
        token = os.getenv("OBSIDIAN_MCP_TOKEN", "")
        if not token or not re.fullmatch(
            r"https://[a-z0-9.-]+\.ts\.net(?::[0-9]{1,5})?/mcp", url
        ):
            return None
        return cls(url, token)

    async def read(
        self, path: str, query: str, section: str, outline: bool, offset: int
    ) -> dict[str, Any]:
        arguments = {
            "path": path,
            "query": query,
            "section": section,
            "outline": outline,
            "offset": offset,
        }
        try:
            async with (
                asyncio.timeout(10),
                httpx.AsyncClient(
                    headers={"Authorization": f"Bearer {self.token}"},
                    follow_redirects=False,
                    trust_env=False,
                ) as client,
                streamable_http_client(self.url, http_client=client) as (rx, tx, _),
                ClientSession(rx, tx) as session,
            ):
                await session.initialize()
                result = await session.call_tool("wiki_read", arguments)
            if result.isError or len(result.content) != 1:
                return {"status": "read_failed"}
            block = result.content[0]
            if isinstance(block, TextContent) and len(block.text) <= 32768:
                data = json.loads(block.text)
                field, kind = (
                    ("items", list)
                    if not path or query.strip() or outline
                    else ("text", str)
                )
                if isinstance(data, dict) and isinstance(data.get(field), kind):
                    return {"status": "ok", "data": data}
        except Exception:
            # MCP task groups can wrap network errors. Never relay transport details.
            return {"status": "unavailable"}
        return {"status": "read_failed"}
