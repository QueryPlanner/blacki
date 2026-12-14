"""Obsidian's read-only contract, separate from the built-in wiki."""

import json
from typing import Any

from blacki.features.mcp.client import call
from blacki.features.mcp.registry import Registry, Server


async def read(
    registry: Registry,
    server: Server,
    path: str = "",
    query: str = "",
    section: str = "",
    outline: bool = False,
    offset: int = 0,
) -> dict[str, Any]:
    arguments = {
        "path": path,
        "query": query,
        "section": section,
        "outline": outline,
        "offset": offset,
    }
    data = json.loads(await call(registry, server, "wiki_read", arguments))
    field, kind = (
        ("items", list) if not path or query.strip() or outline else ("text", str)
    )
    if not isinstance(data, dict) or not isinstance(data.get(field), kind):
        raise ValueError
    return data
