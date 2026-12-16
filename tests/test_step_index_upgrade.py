"""Exercise an upgrade from an existing private Health archive."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from cryptography.fernet import Fernet

from blacki.container import AppContainer
from blacki.features.health.archive import _observation_rows
from blacki.features.health.config import GOOGLE_HEALTH_SCOPES, GoogleHealthConfig
from blacki.features.health.scheduler import GoogleHealthScheduler
from blacki.features.health.service import GoogleHealthService
from blacki.features.health.step_index import ready

OWNER = "telegram-chat-19"


async def test_steps_upgrade_yields_and_resumes_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "host.db"
    app = await AppContainer.create(path)
    db = app.google_health_storage
    await db.initialize()
    await db.upsert_connection(
        telegram_user_id=OWNER,
        health_user_id="watch",
        encrypted_refresh_token="test",
        legacy_fitbit_user_id=None,
        scopes=GOOGLE_HEALTH_SCOPES,
        archive_consent_version=1,
    )
    link = await db.get_connection(OWNER)
    assert link
    points = [
        {
            "representation": "v4:list",
            "data": {
                "steps": {
                    "count": i,
                    "interval": {
                        "startTime": "2026-12-16T20:00:00Z",
                        "startUtcOffset": "19800s",
                    },
                },
                "dataSource": {"platform": "watch", "id": i},
            },
        }
        for i in range(1003)
    ]
    old = _observation_rows(OWNER, "watch", "steps", points, "2026-12-16")
    await app.conn.executemany(
        "INSERT INTO google_health_archive VALUES(?,?,?,?,?,?,?)", old
    )
    await app.conn.commit()
    assert await db.archive.backfill_steps(OWNER, "watch", "old")
    assert not await db.archive.backfill_steps(OWNER, "watch", link.generation, limit=2)
    with closing(sqlite3.connect(path)) as reader:
        assert not ready(reader, OWNER, "watch")
        assert (
            reader.execute("SELECT count(*) FROM google_health_step_index").fetchone()[
                0
            ]
            == 2
        )
    await app.close()

    app = await AppContainer.create(path)
    db = app.google_health_storage
    await db.initialize()
    config = GoogleHealthConfig("client", "secret", "", Fernet.generate_key().decode())
    service = GoogleHealthService(config, db)
    try:
        scheduler = GoogleHealthScheduler(service)
        await scheduler._index_steps(batches=1)
        with closing(sqlite3.connect(path)) as reader:
            assert not ready(reader, OWNER, "watch")
        await scheduler._index_steps()
        await scheduler._index_steps()
        with closing(sqlite3.connect(path)) as reader:
            assert ready(reader, OWNER, "watch")
            assert not ready(reader, OWNER, "other")
            assert reader.execute(
                "SELECT count(*),min(raw_day),max(local_day) "
                "FROM google_health_step_index"
            ).fetchone() == (1003, "2026-12-16", "2026-12-17")
            assert await db.archive.commit_page(
                owner=OWNER,
                account="watch",
                generation=link.generation,
                stream="steps",
                expected=None,
                checkpoint={"status": "complete"},
                records=[
                    points[0],
                    {"data": None},
                    {"data": {"name": {"invalid": "id"}}},
                    {"data": {"name": 0}},
                ],
            )
            assert reader.execute(
                "SELECT count(*),sum(seen!='2026-12-16') FROM google_health_step_index"
            ).fetchone() == (1006, 4)
            assert reader.execute(
                "SELECT count(*) FROM google_health_step_index "
                "WHERE provider_id=0 OR provider_id=?",
                ('{"invalid":"id"}',),
            ).fetchone() == (2,)
            await service.disconnect(OWNER)
            assert not ready(reader, OWNER, "watch")
            assert (
                reader.execute(
                    "SELECT count(*) FROM google_health_step_index"
                ).fetchone()[0]
                == 0
            )
        # A newly linked account can finish an empty scan. No old account
        # progress or readings should be inherited.
        await db.upsert_connection(
            telegram_user_id=OWNER,
            health_user_id="other",
            encrypted_refresh_token="test",
            legacy_fitbit_user_id=None,
            scopes=GOOGLE_HEALTH_SCOPES,
            archive_consent_version=1,
        )
        await scheduler._index_steps()
        with closing(sqlite3.connect(path)) as reader:
            assert ready(reader, OWNER, "other")
            assert not ready(reader, OWNER, "watch")
    finally:
        await service.close()
        await app.close()
