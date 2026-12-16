"""Verify the same successful refresh reaches chat and owner-only Mini App reads."""

from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from cryptography.fernet import Fernet

from blacki.container import AppContainer
from blacki.features.health.client import (
    GoogleHealthApiError,
    GoogleHealthAuthError,
    GoogleHealthClient,
    GoogleTokenResponse,
    _filter_for_data_type,
)
from blacki.features.health.config import (
    GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
    GOOGLE_HEALTH_SCOPES,
    GoogleHealthConfig,
)
from blacki.features.health.service import GoogleHealthService
from blacki.surfaces.miniapp.service import MiniAppService
from blacki.surfaces.miniapp.sources import MiniAppUser, _today, resolve

USER = MiniAppUser(42)
OWNER = USER.chat_user_id


async def link(
    service: GoogleHealthService,
    acct: str = "watch",
    consent: int = GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
    scopes: tuple[str, ...] = GOOGLE_HEALTH_SCOPES,
) -> None:
    await service.storage.upsert_connection(
        telegram_user_id=OWNER,
        health_user_id=acct,
        encrypted_refresh_token=service.config.cipher.encrypt("test-refresh"),
        legacy_fitbit_user_id=None,
        scopes=scopes,
        archive_consent_version=consent,
    )


@pytest.fixture
async def connected(
    tmp_path: Path,
) -> AsyncIterator[tuple[GoogleHealthService, MiniAppService, Any]]:
    container = await AppContainer.create(tmp_path / "sync.db")
    try:
        await container.initialize_all_storages()
        await container.miniapp_store.initialize()
        client = create_autospec(GoogleHealthClient, instance=True, spec_set=True)
        client.refresh_access_token.return_value = GoogleTokenResponse(
            "test", 3600, None, GOOGLE_HEALTH_SCOPES
        )
        config = GoogleHealthConfig(
            client_id="test",
            client_secret="unused",
            redirect_uri="https://example.test/",
            token_encryption_key=Fernet.generate_key().decode(),
        )
        service = GoogleHealthService(
            config, container.google_health_storage, client=client
        )
        await link(service)
        yield service, MiniAppService(container, container.miniapp_store), client
    finally:
        await container.close()


async def test_refresh_updates_cached_days_and_preserves_cursor(
    connected: tuple[GoogleHealthService, MiniAppService, Any],
) -> None:
    service, app, client = connected
    db = service.storage
    today = _today()
    conn = await db.get_connection(OWNER)
    assert conn
    iv = {"startTime": f"{today}T01:00:00Z", "endTime": f"{today}T07:00:00Z"}
    for stream in ("sleep", "exercise", "steps"):
        assert await db.archive.commit_page(
            owner=OWNER,
            account="watch",
            generation=conn.generation,
            stream=stream,
            expected=None,
            checkpoint={"status": "running", "scanId": "ongoing", "pageToken": "next"},
            records=[],
        )
    progress = await db.archive.progress(OWNER)
    assert (await app.load(USER, "today"))["data"]["days"]["rows"][-1]["asleep"] is None

    count = 200

    async def get(token: str, data_type: str, **kw: Any) -> list[dict[str, Any]]:
        if data_type == "daily-oxygen-saturation":
            raise GoogleHealthApiError("unsupported", status_code=400)
        records: dict[str, list[dict[str, Any]]] = {
            "steps": [
                {
                    "dataSource": {"platform": "watch"},
                    "steps": {"interval": iv, "count": count},
                },
                {"dataSource": {"platform": "watch"}, "steps": {"count": 404}},
            ],
            "sleep": [
                {
                    "dataPointName": "main",
                    "sleep": {"interval": iv, "summary": {"minutesAsleep": "310"}},
                }
            ],
            "exercise": [
                {"name": "ex1", "exercise": {"interval": iv, "activeDuration": "600s"}}
            ],
            "daily-heart-rate-variability": [
                {
                    "dailyHeartRateVariability": {
                        "date": {
                            "year": today.year,
                            "month": today.month,
                            "day": today.day,
                        },
                        "averageHeartRateVariabilityMilliseconds": 49,
                    }
                }
            ],
        }
        return records.get(data_type, [])

    client.list_data_points.side_effect = get
    result = await service.refresh_user(OWNER)
    assert (
        result.status == "success"
        and "daily-oxygen-saturation" in result.unavailable_data_types
    )
    assert await service.sync_all(due_only=True) == []
    assert "daily_heart_rate_variability.date" in _filter_for_data_type(
        "daily-heart-rate-variability", str(today), str(today + timedelta(days=1))
    )
    day = (await app.load(USER, "today"))["data"]["days"]["rows"][-1]
    assert (day["steps"], day["hrv"], day["asleep"]) == (200, 49, 310)
    assert (await service.summary(OWNER))["days"][-1]["sleep"][0]["minutes"] == 310
    assert (await app.load(USER, "today"))["data"]["weeks"]["rows"][-1]["minutes"] == 10
    assert await db.archive.progress(OWNER) == progress
    count = 300
    assert (await service.sync_user(OWNER)).status == "success"
    assert (await app.load(USER, "today"))["data"]["days"]["rows"][-1]["steps"] == 300
    assert (await db.archive.coverage(OWNER))["observations_stored"] == 6
    assert await db.archive.commit_page(
        owner=OWNER,
        account="watch",
        generation=conn.generation,
        stream="exercise",
        expected=progress["exercise"],
        checkpoint={"status": "complete"},
        records=[
            {
                "data": {
                    "exercise": "ex1",
                    "tcx": f"<Id>{today}T01:00:00Z</Id>"
                    "<TotalTimeSeconds>600</TotalTimeSeconds>",
                }
            },
            {"data": {"name": "ex1", "exercise": {"interval": iv}}},
            {"data": {"name": "ex2", "exercise": {"interval": iv}}},
            {"data": {"name": "ex3", "exercise": {}}},
            {
                "data": {
                    "name": "ex4",
                    "exercise": {"interval": {"startTime": iv["startTime"]}},
                }
            },
        ],
    )
    sessions = await resolve(
        app._context(USER, "training"), "training.sessions", {"days": 7}
    )
    assert sorted(s["minutes"] for s in sessions["rows"]) == [10, 360]


@pytest.mark.parametrize("fail", [True, False])
async def test_account_replacement_during_provider_io(
    connected: tuple[GoogleHealthService, MiniAppService, Any], fail: bool
) -> None:
    service, app, client = connected

    async def swap(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        if args[1] == "steps":
            await link(service, "replacement")
            if fail:
                raise GoogleHealthAuthError("expired", status_code=401)
        return []

    client.list_data_points.side_effect = swap
    assert (await service.sync_user(OWNER)).status == "connection_changed"
    linked = await service.storage.get_connection(OWNER)
    assert (
        linked
        and linked.health_user_id == "replacement"
        and linked.status == "connected"
    )
    assert linked.last_synced_at is None and linked.encrypted_refresh_token
    assert (await service.storage.archive.coverage(OWNER))["observations_stored"] == 0


@pytest.mark.parametrize(("consent", "scopes"), [(0, GOOGLE_HEALTH_SCOPES), (1, ())])
async def test_no_archive_without_scope_and_consent(
    connected: tuple[GoogleHealthService, MiniAppService, Any],
    consent: int,
    scopes: tuple[str, ...],
) -> None:
    service, _, client = connected
    await link(service, consent=consent, scopes=scopes)
    client.list_data_points.return_value = [{"opaque": True}]
    assert (await service.sync_all(due_only=True))[0].status == "success"
    assert (await service.storage.archive.coverage(OWNER))["observations_stored"] == 0
