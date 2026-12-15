"""Private Telegram controls. No model or external tool can change permissions."""

import asyncio
import sqlite3

from blacki.features.wiki.obsidian import read

from .client import discover
from .registry import Registry

HELP = (
    "/mcp add <name> <Tailscale URL>\n"
    "/mcp tools|test|connect|disconnect <name>\n"
    "/mcp enable|disable <name> <tool>"
)


async def reply(registry: Registry, command: str, *, memory: bool) -> str | None:
    servers = await asyncio.to_thread(registry.servers)
    if servers is None:
        return None
    args = command.split()[1:]
    if not args or args == ["list"]:
        lines = [
            f"{s.name} — {'connected' if s.connected else 'disconnected'}"
            f" ({len(s.tools)} enabled)"
            for s in servers.values()
        ]
        return ("\n".join(lines) or "No MCP servers.") + "\n\n" + HELP
    try:
        if len(args) == 3 and args[0] == "add":
            _, name, url = args
            await asyncio.to_thread(registry.add, name, url)
            return f"Added {name}. No tools enabled. Use /mcp tools {name}."
        if (
            len(args) != 2 or args[0] not in {"connect", "disconnect", "test", "tools"}
        ) and (len(args) != 3 or args[0] not in {"enable", "disable"}):
            return HELP
        action, name, *rest = args
        if name not in servers:
            return "Unknown MCP server. Use /mcp."
        server = servers[name]
        if action in {"connect", "disconnect"}:
            active = action == "connect"
            await asyncio.to_thread(
                registry.change, server, connected=active, tools=server.tools
            )
            return f"{name} {'connected' if active else 'disconnected'}."
        if action == "disable":
            if rest[0] not in server.tools:
                return "Tool is not enabled."
            remaining = tuple(t for t in server.tools if t != rest[0])
            await asyncio.to_thread(
                registry.change, server, connected=server.connected, tools=remaining
            )
            return f"Disabled {rest[0]} on {name}."
        if action == "enable" and name == "obsidian" and rest[0] != "wiki_read":
            return (
                "Blacki’s Obsidian connection is read-only. Only wiki_read is "
                "supported. Use /mcp tools obsidian to check its status."
            )
        if not server.connected or not memory:
            return "MCP paused. Check /memory on and /mcp connect <name>."
        if action == "test" and name == "obsidian" and server.permits("wiki_read"):
            data = await read(registry, server)
            return f"Obsidian connected. Notes on the first page: {len(data['items'])}."
        catalog = await discover(server)
        if action == "test":
            return f"{name} reachable. Available tools: {len(catalog)}."
        if action == "tools":
            lines = [
                f"{tool} — {'enabled' if server.permits(tool) else 'disabled'}"
                for tool in sorted(catalog)
            ]
            return "\n".join(lines) or "No supported tools."
        tool = rest[0]
        if tool not in catalog:
            return f"Unknown tool. Check /mcp tools {name}."
        tools = tuple(sorted({*server.tools, tool}))
        await asyncio.to_thread(registry.change, server, connected=True, tools=tools)
        return f"Enabled {tool} on {name}."
    except (sqlite3.IntegrityError, ValueError):
        if args[0] == "add":
            return "Check the unique name and Tailscale /mcp URL."
        return "MCP request failed. Check /mcp and try again."
    except Exception:
        # SDK task groups may contain private transport or server details.
        return "MCP unavailable. Check the server and Tailscale."
