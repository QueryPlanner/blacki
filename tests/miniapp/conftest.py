"""Shared fixtures and seed builders for Mini App tests."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import sqlite3
import time
from collections.abc import AsyncGenerator, Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import aiosqlite
import pytest

import blacki.surfaces.miniapp.service as svc_module
from blacki.container import AppContainer
from blacki.features.health.config import GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
from blacki.features.health.storage import HealthConnection, SqliteGoogleHealthStorage
from blacki.surfaces.miniapp.service import MiniAppService
from blacki.surfaces.miniapp.sources import MiniAppUser, SourceContext
from blacki.surfaces.miniapp.store import MiniAppStore


@pytest.fixture
async def app_container(tmp_path: Path) -> AsyncGenerator[AppContainer, None]:
    conn = await aiosqlite.connect(str(tmp_path / "miniapp_test.db"))
    conn.row_factory = aiosqlite.Row
    lock = asyncio.Lock()
    container = AppContainer(conn, lock)
    await container.calorie_storage.initialize()
    await container.workout_storage.initialize()
    await container.declarative_db_storage.initialize()
    gh_mock = create_autospec(SqliteGoogleHealthStorage(conn, lock), spec_set=True)
    gh_mock.get_connection.return_value = None
    container._google_health_storage = gh_mock
    try:
        yield container
    finally:
        await conn.close()


@pytest.fixture
async def miniapp_store(app_container: AppContainer) -> MiniAppStore:
    store = MiniAppStore(app_container.conn, asyncio.Lock())
    await store.initialize()
    return store


@pytest.fixture
def service(app_container: AppContainer, miniapp_store: MiniAppStore) -> MiniAppService:
    return MiniAppService(app_container, miniapp_store)


@pytest.fixture
def wired_service(service: MiniAppService) -> Iterator[MiniAppService]:
    svc_module._service = service
    try:
        yield service
    finally:
        svc_module._service = None


@pytest.fixture
def user() -> MiniAppUser:
    return MiniAppUser(100)


@pytest.fixture
def source_ctx(
    user: MiniAppUser, app_container: AppContainer, miniapp_store: MiniAppStore
) -> SourceContext:
    return SourceContext(user=user, container=app_container, store=miniapp_store)


def make_init_data(
    fields_or_uid: dict[str, str] | int,
    bot_token: str,
    *,
    custom_hash: str | None = None,
) -> str:
    fields = (
        {
            "auth_date": str(int(time.time())),
            "user": json.dumps({"id": fields_or_uid, "first_name": "Test"}),
        }
        if isinstance(fields_or_uid, int)
        else fields_or_uid
    )
    items = sorted(fields.items())
    check = "\n".join(f"{k}={v}" for k, v in items)
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    sig = custom_hash or hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    return "&".join(f"{k}={v}" for k, v in items) + f"&hash={sig}"


def archive_row(
    stream: str,
    data: dict[str, Any] | str,
    digest: str = "d1",
    *,
    owner: str = "telegram-chat-100",
    account: str = "acc1",
    last_seen: str = "2026-05-10",
) -> tuple[str, str, str, str, str, str]:
    payload = json.dumps({"data": data}) if isinstance(data, dict) else data
    return (owner, account, stream, payload, digest, last_seen)


def setup_archive_db(
    path: Path, rows: Sequence[tuple[str, str, str, str, str, str]] = ()
) -> Path:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE google_health_archive "
        "(owner TEXT, account TEXT, stream TEXT, payload TEXT, digest TEXT, last_seen TEXT)"  # noqa: E501
    )
    conn.execute(
        "CREATE TABLE google_health_imports "
        "(owner TEXT, stream TEXT, generation TEXT, updated_at TEXT)"
    )
    if rows:
        conn.executemany(
            "INSERT INTO google_health_archive VALUES (?, ?, ?, ?, ?, ?)", rows
        )
    conn.commit()
    conn.close()
    return path


def connect_archive(
    container: AppContainer,
    db_path: Path | str | None,
    *,
    account: str = "acc1",
    status: str = "connected",
    consent: int = GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
) -> None:
    gh: Any = container.google_health_storage
    conn_mock = create_autospec(HealthConnection, instance=True)
    conn_mock.status = status
    conn_mock.archive_consent_version = consent
    conn_mock.health_user_id = account
    conn_mock.generation = "g1"
    gh.get_connection.return_value = conn_mock
    gh.archive.database_path.return_value = None if db_path is None else str(db_path)


async def seed_template(
    conn: aiosqlite.Connection,
    user_id: str,
    name: str,
    query_type: str,
    table: str = "t",
) -> None:
    await conn.execute(
        "INSERT INTO saved_query_templates "
        "(user_id, template_name, table_name, query_type) VALUES (?, ?, ?, ?)",
        (user_id, name, table, query_type),
    )
    await conn.commit()


async def seed_meal(
    conn: aiosqlite.Connection,
    user_id: str,
    day: str,
    *,
    clock: str = "12:00:00",
    desc: str = "Salad",
    kcal: int = 200,
    protein: float | None = 10,
    carbs: float | None = 20,
    fat: float | None = 5,
    meal_type: str = "lunch",
    entry_id: int | None = None,
) -> None:
    cols = "user_id, logged_date, logged_at, description, calories, protein_g, carbs_g, fat_g, meal_type"  # noqa: E501
    vals: tuple[Any, ...] = (
        user_id,
        day,
        f"{day}T{clock}",
        desc,
        kcal,
        protein,
        carbs,
        fat,
        meal_type,
    )  # noqa: E501
    if entry_id is not None:
        cols, vals = f"id, {cols}", (entry_id, *vals)
    marks = ", ".join("?" for _ in vals)
    await conn.execute(f"INSERT INTO calorie_logs ({cols}) VALUES ({marks})", vals)  # noqa: S608
    await conn.commit()
