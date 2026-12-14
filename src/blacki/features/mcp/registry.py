"""Single-owner MCP registry. Only an operator can create the owner record."""

from __future__ import annotations

import ipaddress
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

ALIAS = re.compile(r"[a-z][a-z0-9_-]{0,30}")
TOOL = re.compile(r"[A-Za-z0-9_.-]{1,64}")
NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_SCHEMA = """
CREATE TABLE operator (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    owner INTEGER NOT NULL CHECK(owner>0)
);
CREATE TABLE servers (
    name TEXT PRIMARY KEY, url TEXT NOT NULL UNIQUE, connected INTEGER NOT NULL,
    tools TEXT NOT NULL
);
"""


def valid_url(url: str) -> bool:
    """Accept only direct Tailscale IPv4 or HTTPS MagicDNS MCP addresses."""
    match = re.fullmatch(
        r"(?P<scheme>https?)://(?P<host>[a-z0-9.-]+)(?::(?P<port>\d{1,5}))?/mcp",
        url,
        flags=re.ASCII,
    )
    if not match or not 0 < int(match["port"] or "443") <= 65535:
        return False
    host = match["host"]
    if match["scheme"] == "https":
        return bool(re.fullmatch(r"[a-z0-9-]{1,63}\.[a-z0-9-]{1,63}\.ts\.net", host))
    try:
        return (
            ipaddress.IPv4Address(host) in NETWORK
            and host != "100.100.100.100"
            and match["port"] is not None
        )
    except ValueError:
        return False


@dataclass(frozen=True)
class Server:
    name: str
    url: str
    connected: bool
    tools: tuple[str, ...]

    def permits(self, tool: str) -> bool:
        return (
            self.connected
            and tool in self.tools
            and (self.name != "obsidian" or tool == "wiki_read")
        )


@dataclass(frozen=True)
class Registry:
    path: Path
    owner: int

    def provision(self) -> None:
        """Run once on the host. Never claim a database from Telegram."""
        self.path.touch(mode=0o600, exist_ok=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(_SCHEMA)
            db.execute("INSERT INTO operator VALUES(1, ?)", (self.owner,))

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        uri = self.path.absolute().as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute(
                "SELECT 1 FROM operator WHERE owner=?", (self.owner,)
            ).fetchone():
                raise PermissionError
            yield db

    def servers(self) -> dict[str, Server] | None:
        if not self.path.is_file():
            return None
        try:
            with self._open() as db:
                return {
                    name: Server(name, url, bool(active), tuple(tools.split()))
                    for name, url, active, tools in db.execute(
                        "SELECT name,url,connected,tools FROM servers ORDER BY name"
                    )
                    if valid_url(url)
                }
        except (OSError, sqlite3.Error):
            return None

    def add(self, name: str, url: str) -> None:
        if name == "obsidian_read" or not ALIAS.fullmatch(name) or not valid_url(url):
            raise ValueError
        with self._open() as db:
            db.execute("INSERT INTO servers VALUES(?,?,1,'')", (name, url))

    def change(
        self, server: Server, *, connected: bool, tools: tuple[str, ...]
    ) -> None:
        with self._open() as db:
            result = db.execute(
                """UPDATE servers SET connected=?, tools=? WHERE name=? AND url=?
                AND connected=? AND tools=?""",
                (
                    connected,
                    " ".join(tools),
                    server.name,
                    server.url,
                    server.connected,
                    " ".join(server.tools),
                ),
            )
            if not result.rowcount:
                raise ValueError
