"""Use real, private, temporary catalogs. No provider calls or live bot."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from blacki.container import AppContainer
from blacki.core.timezone import now_utc
from blacki.features.gmail.config import GMAIL_SCOPE
from blacki.features.health.catalog import HEALTH_STREAMS
from blacki.features.health.config import GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
from blacki.features.mcp.registry import Registry
from blacki.features.user_files.storage import UserFileRecord
from blacki.features.wiki.storage import WikiStore
from blacki.surfaces.miniapp import service
from blacki.surfaces.miniapp.config import MiniAppConfig
from blacki.surfaces.miniapp.freshness import SourceSettings, data_sources
from blacki.surfaces.miniapp.routes import create_miniapp_app
from blacki.surfaces.miniapp.sources import MiniAppUser

from .conftest import make_init_data


@pytest.fixture
async def db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[AppContainer]:
    monkeypatch.setenv("AGENT_TIMEZONE", "UTC")
    monkeypatch.setenv("R2_FILES_ENABLED", "true")
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://private.invalid")
    monkeypatch.delenv("R2_FILE_RETENTION_DAYS", raising=False)
    for key in (
        "BUCKET_NAME",
        "ACCESS_KEY_ID",
        "SECRET_ACCESS_KEY",
        "OWNER_HMAC_SECRET",
    ):
        monkeypatch.setenv("R2_" + key, "hidden")
    app = await AppContainer.create(tmp_path / "app.db")
    try:
        await app.initialize_all_storages()
        yield app
    finally:
        await app.close()


@pytest.fixture
def enabled(tmp_path: Path) -> SourceSettings:
    return SourceSettings(3, True, tmp_path / "wiki.db")


async def _read(
    db: AppContainer, user: MiniAppUser, config: SourceSettings
) -> dict[str, Any]:
    report = await data_sources(db, user, config)
    assert "hidden" not in repr(report)
    return {item["name"]: item for item in report["sources"]}


async def _link(db: AppContainer, user: MiniAppUser, consent: int) -> None:
    await db.google_health_storage.upsert_connection(
        telegram_user_id=user.chat_user_id,
        encrypted_refresh_token="hidden",
        health_user_id="hidden-account",
        legacy_fitbit_user_id=None,
        scopes=(),
        archive_consent_version=consent,
    )


async def test_daily_sync_is_separate_from_readings_and_history(
    db: AppContainer, enabled: SourceSettings, user: MiniAppUser
) -> None:
    storage = db.google_health_storage
    owner = user.chat_user_id
    await _link(db, user, 0)
    report = await _read(db, user, enabled)
    assert report["Google Health"]["state"] == "Never synced"
    assert report["Health history"]["state"] == "Consent needed"
    await _link(db, user, GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION)
    await storage.mark_synced(owner)
    report = await _read(db, user, enabled)
    assert report["Google Health"]["state"] == "Within interval"
    assert "No daily summaries" in report["Google Health"]["detail"]
    assert report["Health history"]["state"] == "Not started"
    await storage.upsert_daily_summaries(owner, [{"date": "2025-02-02", "hidden": 42}])
    await storage.upsert_daily_summaries("telegram-chat-9", [{"date": "2025-02-03"}])
    await db.conn.execute(
        "UPDATE google_health_connections SET last_synced_at=? "
        "WHERE telegram_user_id=?",
        ((now_utc() - timedelta(hours=4)).isoformat(), owner),
    )
    conn = await storage.get_connection(owner)
    assert conn is not None
    for index, stream in enumerate(HEALTH_STREAMS):
        assert await storage.archive.commit_page(
            owner=owner,
            account=conn.health_user_id,
            generation=conn.generation,
            stream=stream.key,
            expected=None,
            records=[],
            checkpoint={
                "status": "complete",
                "recordsSeen": int(index == 0),
                "error": "hidden",
            },
        )
        if index == 0:
            partial = await _read(db, user, enabled)
            assert partial["Health history"]["state"] == "Partial"
    report = await _read(db, user, enabled)
    assert report["Google Health"]["state"] == "Overdue"
    assert (
        "Every 3h. Latest summary day · 2025-02-02" in report["Google Health"]["detail"]
    )
    assert report["Health history"]["state"] == "Scanned"
    assert "1 reported records" in report["Health history"]["detail"]
    await db.conn.execute(
        "UPDATE google_health_imports SET checkpoint=? WHERE owner=?",
        ('{"status":"complete","recordsSeen":0}', owner),
    )
    empty = await _read(db, user, enabled)
    assert empty["Health history"]["state"] == "No records reported"
    await db.conn.execute(
        "UPDATE google_health_imports SET checkpoint=? WHERE owner=? AND stream=?",
        ('{"status":"complete","mediaStatus":"unavailable"}', owner, "exercise"),
    )
    assert (await _read(db, user, enabled))["Health history"]["state"] == "Partial"
    await db.conn.execute(
        "UPDATE google_health_connections SET last_synced_at=?",
        ((now_utc() + timedelta(days=2)).isoformat(),),
    )
    assert (await _read(db, user, enabled))["Google Health"]["state"] == "Unavailable"
    await storage.mark_reauthorization_required(owner)
    assert (await _read(db, user, enabled))["Google Health"]["state"] == "Reconnect"


async def test_files_gmail_wiki_and_registry_are_private(
    db: AppContainer, enabled: SourceSettings, user: MiniAppUser, tmp_path: Path
) -> None:
    wiki = WikiStore(tmp_path / "wiki.db")
    registry = Registry(tmp_path / "mcp.db", user.telegram_user_id)
    report = await _read(db, user, enabled)
    assert report["MCP"]["state"] == "Not configured"
    assert report["Private wiki"]["state"] == "Unavailable"
    assert not wiki.path.exists() and not registry.path.exists()
    registry.provision()
    registry.add("hidden", "http://100.80.20.10:8000/mcp")
    wiki.edit(user.telegram_user_id, "hidden.md", "hidden note", "", read=False)
    await db.gmail_storage.save_connection(
        telegram_user_id=user.chat_user_id,
        encrypted_refresh_token="hidden",
        scopes=(GMAIL_SCOPE,),
    )
    for day, owner, status, expiry in [
        (1, "100", "available", None),
        (2, "100", "available", None),
        (3, "100", "deleted", None),
        (4, "100", "available", "2025-01-06T00:00:00+00:00"),
        (5, "999", "available", None),
    ]:
        await db.user_file_storage.add(
            UserFileRecord(
                object_id=str(day),
                owner_id=owner,
                r2_key=f"hidden-{day}",
                display_name="hidden.pdf",
                media_kind="file",
                mime_type=None,
                size_bytes=1,
                sha256=str(day),
                telegram_file_unique_id=None,
                uploaded_at=f"2025-01-0{day}T10:00:00+00:00",
                last_seen_at="hidden",
                expires_at=expiry,
                status=status,
            )
        )
    before = wiki.path.read_bytes(), registry.path.read_bytes()
    report = await _read(db, user, enabled)
    assert "100.80." not in repr(report)
    assert report["Saved files"]["detail"] == "02 Jan 2025, 10:00 UTC"
    assert report["Private wiki"]["state"] == "Last page update"
    assert report["MCP"]["state"] == "Configured"
    assert report["Gmail"]["state"] == "On demand"
    other = await _read(db, MiniAppUser(200), enabled)
    assert other["MCP"]["state"] == "Not configured"
    assert other["Gmail"]["state"] == "Not connected"
    assert other["Private wiki"]["state"] == other["Saved files"]["state"] == "Empty"
    assert before == (wiki.path.read_bytes(), registry.path.read_bytes())
    wiki.set_enabled(user.telegram_user_id, False)
    await db.gmail_storage.mark_reauthorization_required(user.chat_user_id)
    report = await _read(db, user, enabled)
    assert report["Private wiki"]["state"] == "Off"
    assert report["Gmail"]["state"] == "Reconnect"


async def test_disabled_degraded_and_malformed_metadata(
    db: AppContainer,
    enabled: SourceSettings,
    user: MiniAppUser,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("R2_FILES_ENABLED", "false")
    disabled = await _read(db, user, SourceSettings())
    assert {r["state"] for r in disabled.values()} == {"Off"}
    wiki = WikiStore(tmp_path / "wiki.db")
    with wiki.connect() as conn:
        conn.execute(
            "INSERT INTO wiki_pages VALUES(100,'hidden','hidden',1,'2025-01-07')"
        )
    monkeypatch.setenv("R2_FILES_ENABLED", "true")
    monkeypatch.delenv("R2_BUCKET_NAME")
    bare = await AppContainer.create(tmp_path / "missing.db")
    try:
        degraded = await _read(bare, user, enabled)
    finally:
        await bare.close()
    closed = await _read(bare, user, enabled)
    assert closed["Google Health"]["state"] == "Unavailable"
    for name in (
        "Google Health",
        "Health history",
        "Gmail",
        "Saved files",
        "Private wiki",
    ):
        assert degraded[name]["state"] == "Unavailable"


async def test_endpoint_rechecks_access_and_ignores_supplied_owner(
    db: AppContainer,
    user: MiniAppUser,
    enabled: SourceSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _link(db, user, GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION)
    monkeypatch.setattr(
        service, "_service", service.MiniAppService(db, db.miniapp_store)
    )
    monkeypatch.setattr(service.hooks, "source_settings", enabled)
    allowed = iter([True, True, True, True, False])

    async def authorize(uid: int) -> bool:
        assert uid == user.telegram_user_id
        return next(allowed)

    monkeypatch.setattr(service.hooks, "authorize", authorize)
    token = "1234:example"  # noqa: S105 - test signature only
    app = create_miniapp_app(MiniAppConfig(), token)
    path = "/miniapp/api/sources?owner=999"
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get(path)).status_code == 401
        login = await client.post(
            "/miniapp/api/session", json={"init_data": make_init_data(100, token)}
        )
        assert set(login.json()) == {"token", "dev"}
        headers = {"Authorization": "Bearer " + login.json()["token"]}
        ok = await client.get(path, headers=headers)
        assert ok.status_code == 200 and "Never synced" in ok.text
        revoked = await client.get(path, headers=headers)
        assert revoked.status_code == 403 and set(revoked.json()) == {"error"}
        for reply in (ok, revoked):
            assert reply.headers["cache-control"] == "no-store"
            assert "hidden" not in reply.text
