"""Owner-only status cards. Inspect local metadata without contacting providers."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Awaitable
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from blacki.container import AppContainer
from blacki.core.timezone import get_app_timezone, now_utc
from blacki.features.health.config import GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
from blacki.features.user_files.config import load_r2_file_config

from .sources import MiniAppUser


@dataclass(frozen=True)
class SourceSettings:
    """Only the enabled integrations and cadence of the running bot."""

    health_hours: int | None = None
    gmail: bool = False
    wiki_path: Path | None = None


_Reading = tuple[str, str]
_OFF = ("Off", "This integration is disabled.")
_UNAVAILABLE = ("Unavailable", "Could not read local status. Check again later.")
_GAPS = {"unavailable", "permission_required"}


def _display(instant: datetime) -> str:
    if instant.tzinfo is None:
        raise ValueError("Expected an offset")
    return instant.astimezone(get_app_timezone()).strftime("%d %b %Y, %H:%M %Z")


async def _safe(check: Awaitable[_Reading]) -> _Reading:
    try:
        return await check
    except (
        OSError,
        sqlite3.Error,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
    ):
        # One damaged store must not hide the rest or expose provider errors.
        return _UNAVAILABLE


async def _one(
    app: AppContainer, sql: str, values: tuple[str, ...]
) -> sqlite3.Row | None:
    async with app.conn.execute(sql, values) as cursor:
        return await cursor.fetchone()


async def _summaries(
    app: AppContainer, owner: str, now: datetime, hours: int, last: str | None
) -> _Reading:
    row = await _one(
        app,
        "SELECT summary_date FROM google_health_daily_summaries "
        "WHERE telegram_user_id = ? AND summary_date <= ? "
        "ORDER BY summary_date DESC LIMIT 1",
        (owner, now.astimezone(get_app_timezone()).date().isoformat()),
    )
    summary = (
        f"Latest summary day · {date.fromisoformat(row[0]).isoformat()}"
        if row
        else "No daily summaries yet."
    )
    if not last:
        return "Never synced", f"Scheduled every {hours}h. {summary}"
    instant = datetime.fromisoformat(last)
    if instant > now:
        return _UNAVAILABLE
    state = "Overdue" if now - instant > timedelta(hours=hours) else "Within interval"
    return state, f"Last sync · {_display(instant)}. Every {hours}h. {summary}"


async def _history(app: AppContainer, owner: str, consent: int) -> _Reading:
    if consent < GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION:
        return "Consent needed", "Use /connect_health to allow history imports."
    # Only checkpoints and bounds. Do not count or load raw observations.
    states = (await app.google_health_storage.archive.stream_statuses(owner)).values()
    if all(s.get("status") == "pending" for s in states):
        return "Not started", "No historical scans recorded yet."
    done = sum(
        s.get("status") == "complete" and s.get("mediaStatus") not in _GAPS
        for s in states
    )
    readings = sum(s.get("recordsSeen", 0) > 0 for s in states)
    state = "Partial"
    if done == len(states):
        state = "Scanned" if readings else "No records reported"
    return state, (
        f"{done}/{len(states)} streams fully scanned. "
        f"{readings} reported records in their latest scan."
    )


async def _health(
    app: AppContainer, owner: str, now: datetime, hours: int | None
) -> tuple[_Reading, _Reading]:
    if hours is None:
        return _OFF, _OFF
    try:
        row = await _one(
            app,
            "SELECT status, last_synced_at, archive_consent_version, "
            "length(encrypted_refresh_token) > 0 "
            "FROM google_health_connections WHERE telegram_user_id = ?",
            (owner,),
        )
    except (sqlite3.Error, ValueError):
        return _UNAVAILABLE, _UNAVAILABLE
    if not row or row[0] != "connected" or not row[3]:
        state = "Reconnect" if row else "Not connected"
        return (state, "Use /connect_health in Telegram."), (
            state,
            "History unavailable.",
        )
    _, last, consent, _ = row
    return (
        await _safe(_summaries(app, owner, now, hours, last)),
        await _safe(_history(app, owner, consent)),
    )


async def _gmail(app: AppContainer, owner: str, enabled: bool) -> _Reading:
    if not enabled:
        return _OFF
    row = await _one(
        app,
        "SELECT status, length(encrypted_refresh_token) > 0 FROM gmail_connections "
        "WHERE telegram_user_id = ?",
        (owner,),
    )
    if not row or row[0] != "connected" or not row[1]:
        return (
            "Reconnect" if row else "Not connected",
            "Use /connect_gmail in Telegram.",
        )
    return "On demand", "Account linked. Mail is read only when requested."


async def _files(app: AppContainer, user: MiniAppUser, now: datetime) -> _Reading:
    if not load_r2_file_config().enabled:
        return _OFF
    row = await _one(
        app,
        "SELECT uploaded_at FROM user_files WHERE owner_id = ? "
        "AND status = 'available' AND (expires_at IS NULL OR expires_at > ?) "
        "ORDER BY uploaded_at DESC LIMIT 1",
        (user.sender_id, now.isoformat()),
    )
    if not row:
        return "Empty", "No unexpired uploads in your file catalog."
    return "Last available upload", _display(datetime.fromisoformat(row[0]))


def _sidecar(path: Path | None, owner: int, *, mcp: bool) -> _Reading:
    # The normal wiki opener migrates tables. The registry acquires a write
    # lock and loads URLs. Here both are metadata-only, read-only snapshots.
    if path is None:
        return _OFF
    if mcp:
        path = path.with_name("mcp.db")
    empty = ("Not configured", "No servers configured for your account.")
    if mcp and not path.is_file():
        return empty
    uri = path.absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.5)) as db:
        if mcp:
            # Enforce the single operator binding in the same statement.
            row = db.execute(
                "SELECT count(*) FROM operator JOIN servers ON operator.owner = ? "
                "WHERE operator.singleton = 1",
                (owner,),
            ).fetchone()
            if not row[0]:
                return empty
            return "Configured", f"Servers · {row[0]}. Reachability not checked."
        enabled, last = db.execute(
            "SELECT (SELECT enabled FROM wiki_owners WHERE owner = ?), "
            "(SELECT max(updated_at) FROM wiki_pages WHERE owner = ?)",
            (owner, owner),
        ).fetchone()
        if enabled == 0:
            return _OFF
        if not last:
            return "Empty", "No wiki pages yet."
        return "Last page update", _display(datetime.fromisoformat(last))


async def data_sources(
    app: AppContainer, user: MiniAppUser, settings: SourceSettings
) -> dict[str, Any]:
    owner = user.chat_user_id
    async with app.lock:
        # Keep the link and its progress consistent across a relink or deletion.
        now = now_utc()
        daily, archive = await _health(app, owner, now, settings.health_hours)
        gmail = await _safe(_gmail(app, owner, settings.gmail))
        files = await _safe(_files(app, user, now))
    wiki, mcp = await asyncio.gather(
        *(
            _safe(
                asyncio.to_thread(
                    _sidecar, settings.wiki_path, user.telegram_user_id, mcp=m
                )
            )
            for m in (False, True)
        )
    )
    entries = {
        "Google Health": daily,
        "Health history": archive,
        "Gmail": gmail,
        "Saved files": files,
        "Private wiki": wiki,
        "MCP": mcp,
    }
    return {
        "checked": _display(now),
        "sources": [
            {"name": name, "state": state, "detail": detail}
            for name, (state, detail) in entries.items()
        ],
    }
