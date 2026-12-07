"""Dependency injection container for managing application resources."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Self, TypeVar, cast

if TYPE_CHECKING:
    import aiosqlite

    from blacki.core.storage.preferences import SqlitePreferencesStorage
    from blacki.features.declarative_db.storage import SqliteDeclarativeDbStorage
    from blacki.features.gmail.storage import SqliteGmailStorage
    from blacki.features.health.nutrition_worker import NutritionExportWorker
    from blacki.features.health.storage import SqliteGoogleHealthStorage
    from blacki.features.meals.storage import SqliteCalorieStorage
    from blacki.features.reminders.storage import SqliteReminderStorage
    from blacki.features.user_files.storage import SqliteUserFileStorage
    from blacki.features.workouts.storage import SqliteWorkoutStorage
    from blacki.surfaces.miniapp.store import MiniAppStore
    from blacki.surfaces.telegram.access import TelegramAccessStorage

logger = logging.getLogger(__name__)
_S = TypeVar("_S")
_container: AppContainer | None = None
_CLOSABLE_STORAGE_ATTRS = (
    "_reminder_storage",
    "_calorie_storage",
    "_workout_storage",
    "_preferences_storage",
    "_declarative_db_storage",
    "_google_health_storage",
    "_gmail_storage",
    "_user_file_storage",
    "_telegram_access_storage",
)


def get_container() -> AppContainer:
    """Return the global container instance."""
    if _container is None:
        raise RuntimeError("AppContainer not initialized. Call set_container() first.")
    return _container


def set_container(container: AppContainer | None) -> None:
    """Set the global container instance."""
    global _container
    _container = container


async def init_container(sqlite_path: str | Path) -> AppContainer:
    """Create and set the global container."""
    container = await AppContainer.create(sqlite_path)
    set_container(container)
    return container


async def close_container() -> None:
    """Close and clear the global container."""
    global _container
    if _container is not None:
        await _container.close()
        _container = None


def reset_container_for_tests() -> None:
    """Reset the global container reference without closing it."""
    global _container
    _container = None


def set_container_from_connection(
    conn: aiosqlite.Connection, lock: asyncio.Lock | None = None
) -> AppContainer:
    """Create and set a container from an existing connection."""
    global _container
    _container = AppContainer(conn=conn, _lock=lock or asyncio.Lock())
    return _container


@dataclass
class AppContainer:
    """Container for managing application-wide resources and lazy storages."""

    conn: aiosqlite.Connection
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _reminder_storage: SqliteReminderStorage | None = field(
        default=None, init=False, repr=False
    )
    _calorie_storage: SqliteCalorieStorage | None = field(
        default=None, init=False, repr=False
    )
    _workout_storage: SqliteWorkoutStorage | None = field(
        default=None, init=False, repr=False
    )
    _preferences_storage: SqlitePreferencesStorage | None = field(
        default=None, init=False, repr=False
    )
    _declarative_db_storage: SqliteDeclarativeDbStorage | None = field(
        default=None, init=False, repr=False
    )
    _google_health_storage: SqliteGoogleHealthStorage | None = field(
        default=None, init=False, repr=False
    )
    _gmail_storage: SqliteGmailStorage | None = field(
        default=None, init=False, repr=False
    )
    _user_file_storage: SqliteUserFileStorage | None = field(
        default=None, init=False, repr=False
    )
    _telegram_access_storage: TelegramAccessStorage | None = field(
        default=None, init=False, repr=False
    )
    _miniapp_store: MiniAppStore | None = field(default=None, init=False, repr=False)
    nutrition_export_worker: NutritionExportWorker | None = field(
        default=None, init=False, repr=False
    )

    @classmethod
    async def create(cls, sqlite_path: str | Path) -> Self:
        """Create and initialize the container with a SQLite database."""
        from blacki.core.storage.sqlite import create_connection

        return cls(conn=await create_connection(sqlite_path))

    async def close(self) -> None:
        """Close all storage instances and the connection."""
        await self._close_storages()
        await self.conn.close()
        logger.info("AppContainer closed")

    async def _close_storages(self) -> None:
        for attr in _CLOSABLE_STORAGE_ATTRS:
            storage = getattr(self, attr)
            if storage is not None:
                await storage.close()
                setattr(self, attr, None)

    async def initialize_all_storages(self) -> None:
        """Initialize all storage instances."""
        for storage in (
            self.reminder_storage,
            self.calorie_storage,
            self.workout_storage,
            self.preferences_storage,
            self.declarative_db_storage,
            self.google_health_storage,
            self.gmail_storage,
            self.user_file_storage,
            self.telegram_access_storage,
            self.miniapp_store,
        ):
            await storage.initialize()

    def _get_or_create(
        self, attr: str, factory: Callable[[aiosqlite.Connection, asyncio.Lock], _S]
    ) -> _S:
        instance = getattr(self, attr)
        if instance is None:
            instance = factory(self.conn, self._lock)
            setattr(self, attr, instance)
        return cast("_S", instance)

    @property
    def lock(self) -> asyncio.Lock:
        """Get the shared write lock."""
        return self._lock

    @property
    def reminder_storage(self) -> SqliteReminderStorage:
        from blacki.features.reminders.storage import SqliteReminderStorage

        return self._get_or_create("_reminder_storage", SqliteReminderStorage)

    @property
    def calorie_storage(self) -> SqliteCalorieStorage:
        from blacki.features.meals.storage import SqliteCalorieStorage

        return self._get_or_create("_calorie_storage", SqliteCalorieStorage)

    @property
    def workout_storage(self) -> SqliteWorkoutStorage:
        from blacki.features.workouts.storage import SqliteWorkoutStorage

        return self._get_or_create("_workout_storage", SqliteWorkoutStorage)

    @property
    def preferences_storage(self) -> SqlitePreferencesStorage:
        from blacki.core.storage.preferences import SqlitePreferencesStorage

        return self._get_or_create("_preferences_storage", SqlitePreferencesStorage)

    @property
    def declarative_db_storage(self) -> SqliteDeclarativeDbStorage:
        from blacki.features.declarative_db.storage import SqliteDeclarativeDbStorage

        return self._get_or_create(
            "_declarative_db_storage", SqliteDeclarativeDbStorage
        )

    @property
    def google_health_storage(self) -> SqliteGoogleHealthStorage:
        from blacki.features.health.storage import SqliteGoogleHealthStorage

        return self._get_or_create("_google_health_storage", SqliteGoogleHealthStorage)

    @property
    def gmail_storage(self) -> SqliteGmailStorage:
        from blacki.features.gmail.storage import SqliteGmailStorage

        return self._get_or_create("_gmail_storage", SqliteGmailStorage)

    @property
    def user_file_storage(self) -> SqliteUserFileStorage:
        from blacki.features.user_files.storage import SqliteUserFileStorage

        return self._get_or_create("_user_file_storage", SqliteUserFileStorage)

    @property
    def telegram_access_storage(self) -> TelegramAccessStorage:
        from blacki.surfaces.telegram.access import TelegramAccessStorage

        return self._get_or_create("_telegram_access_storage", TelegramAccessStorage)

    @property
    def miniapp_store(self) -> MiniAppStore:
        from blacki.surfaces.miniapp.store import MiniAppStore

        return self._get_or_create("_miniapp_store", MiniAppStore)
