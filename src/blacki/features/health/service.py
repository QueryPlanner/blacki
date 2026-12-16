"""OAuth, synchronization, and summary orchestration for Google Health."""

from __future__ import annotations

import hashlib
import logging
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from blacki.core.crypto import TokenEncryptionError
from blacki.core.identity import health_user_id_for_telegram_user
from blacki.core.timezone import get_app_timezone, now_utc

from .catalog import HEALTH_STREAMS, SCOPE_PREFIX
from .client import GoogleHealthApiError, GoogleHealthAuthError, GoogleHealthClient
from .config import (
    GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
    GOOGLE_HEALTH_SCOPES,
    GoogleHealthConfig,
)
from .normalize import normalize_data_points
from .storage import HealthConnection, SqliteGoogleHealthStorage

logger = logging.getLogger(__name__)

SYNC_DATA_TYPES = (
    "steps",
    "distance",
    "active-energy-burned",
    "active-minutes",
    "active-zone-minutes",
    "exercise",
    "sleep",
    "daily-resting-heart-rate",
    "daily-heart-rate-zones",
    "time-in-heart-rate-zone",
    "weight",
    "body-fat",
)

_EXTRA_DAILY = {
    "daily-heart-rate-variability",
    "daily-oxygen-saturation",
    "daily-respiratory-rate",
}

_STATUS_MESSAGES = {
    "not_connected": (
        "Google Health is not connected. Use /connect_health to authorize it."
    ),
    "reauthorization_required": (
        "Google Health needs authorization again. Use /connect_health to reconnect."
    ),
    "rate_limited": (
        "A health refresh was requested recently. Please try again later."
    ),
}


class GoogleHealthOAuthError(ValueError):
    """Raised when an OAuth state or authorization response is unusable."""


@dataclass(frozen=True, slots=True)
class OAuthCompletion:
    """Safe result of a callback, without tokens or provider identifiers."""

    telegram_user_id: str
    connected: bool


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Safe synchronization result suitable for a Telegram status message."""

    status: str
    telegram_user_id: str
    days_upserted: int = 0
    records_fetched: int = 0
    unavailable_data_types: tuple[str, ...] = ()
    next_allowed_at: str | None = None
    google_health_sync: dict[str, int] | None = None


class GoogleHealthService:
    """Coordinate the Google Health client and application storage."""

    def __init__(
        self,
        config: GoogleHealthConfig,
        storage: SqliteGoogleHealthStorage,
        *,
        client: GoogleHealthClient | None = None,
    ) -> None:
        self.config = config
        self.storage = storage
        self.client = client or GoogleHealthClient(config)

    async def close(self) -> None:
        """Close the owned Google Health HTTP client."""
        await self.client.close()

    async def begin_authorization(self, telegram_user_id: str) -> str:
        """Create a single-use state and return the Google authorization URL."""
        health_user_id = _canonical_user_id(telegram_user_id)
        state = secrets.token_urlsafe(32)
        await self.storage.store_oauth_state(
            _hash_state(state),
            health_user_id,
            expires_at=now_utc()
            + timedelta(seconds=self.config.oauth_state_ttl_seconds),
            archive_consent_version=GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION,
        )
        return self.config.authorization_url(state)

    async def complete_authorization(
        self, *, state: str, code: str | None, error: str | None
    ) -> OAuthCompletion:
        """Validate state, exchange code, resolve identity, and store credentials."""
        if not state:
            raise GoogleHealthOAuthError("OAuth state is missing")
        authorization = await self.storage.consume_oauth_state(_hash_state(state))
        if authorization is None:
            raise GoogleHealthOAuthError("OAuth state is invalid or expired")
        user_id, consent_version = authorization
        if error:
            return OAuthCompletion(telegram_user_id=user_id, connected=False)
        if not code:
            raise GoogleHealthOAuthError("OAuth authorization code is missing")

        token_response = await self.client.exchange_code(code)
        identity = await self.client.get_identity(token_response.access_token)
        refresh_token = token_response.refresh_token
        if refresh_token is None:
            existing = await self.storage.get_connection(user_id)
            if (
                existing is not None
                and existing.health_user_id == identity.health_user_id
            ):
                refresh_token = self._decrypt_existing_token(existing)
        if refresh_token is None:
            raise GoogleHealthOAuthError("Google did not return a refresh token")

        await self.storage.upsert_connection(
            telegram_user_id=user_id,
            encrypted_refresh_token=self.config.cipher.encrypt(refresh_token),
            health_user_id=identity.health_user_id,
            legacy_fitbit_user_id=identity.legacy_fitbit_user_id,
            scopes=token_response.scopes or GOOGLE_HEALTH_SCOPES,
            archive_consent_version=consent_version,
        )
        return OAuthCompletion(telegram_user_id=user_id, connected=True)

    async def connection_status(self, telegram_user_id: str) -> dict[str, Any]:
        """Return a safe connection status without account IDs or token material."""
        connection = await self.storage.get_connection(
            _canonical_user_id(telegram_user_id)
        )
        if connection is None:
            return {"status": "not_connected"}
        result: dict[str, Any] = {
            "status": connection.status,
            "last_synced_at": connection.last_synced_at,
        }
        if connection.last_sync_error:
            result["last_sync_error"] = connection.last_sync_error
        return result

    async def disconnect(self, telegram_user_id: str) -> bool:
        """Revoke the remote token best-effort, then delete local health data."""
        user_id = _canonical_user_id(telegram_user_id)
        refresh_token = self._decrypt_existing_token(
            await self.storage.get_connection(user_id)
        )
        if refresh_token is not None:
            try:
                await self.client.revoke_token(refresh_token)
            except GoogleHealthApiError:
                logger.warning("Google Health remote token revocation failed")
        return await self.storage.delete_connection(user_id)

    async def _sync_result(
        self, *, status: str, telegram_user_id: str, **fields: Any
    ) -> SyncResult:
        counts = await self.storage.nutrition.counts(telegram_user_id)
        return SyncResult(
            status=status,
            telegram_user_id=telegram_user_id,
            google_health_sync=counts,
            **fields,
        )

    async def _require_reauthorization(
        self, connection: HealthConnection, error_code: str
    ) -> SyncResult:
        user_id = connection.telegram_user_id
        if not await self.storage.mark_reauthorization_required(
            user_id, error_code, expected=connection
        ):
            return SyncResult(status="connection_changed", telegram_user_id=user_id)
        return await self._sync_result(
            status="reauthorization_required", telegram_user_id=user_id
        )

    async def refresh_user(
        self, telegram_user_id: str, *, days: int = 14
    ) -> SyncResult:
        """Perform one rate-limited on-demand synchronization."""
        user_id = _canonical_user_id(telegram_user_id)
        allowed, next_allowed_at = await self.storage.claim_manual_refresh(
            user_id, cooldown_seconds=self.config.manual_refresh_cooldown_seconds
        )
        if not allowed:
            status = await self.connection_status(user_id)
            if status["status"] != "connected":
                return await self._sync_result(
                    status=status["status"], telegram_user_id=user_id
                )
            return await self._sync_result(
                status="rate_limited",
                telegram_user_id=user_id,
                next_allowed_at=next_allowed_at.isoformat()
                if next_allowed_at
                else None,
            )
        return await self.sync_user(user_id, days=days)

    async def sync_user(self, telegram_user_id: str, *, days: int = 14) -> SyncResult:
        """Refresh tokens, fetch a bounded window, normalize, and upsert records."""
        user_id = _canonical_user_id(telegram_user_id)
        connection = await self.storage.get_connection(user_id)
        if connection is None:
            return await self._sync_result(
                status="not_connected", telegram_user_id=user_id
            )
        if (
            connection.status != "connected"
            or connection.encrypted_refresh_token is None
        ):
            return await self._sync_result(
                status=connection.status, telegram_user_id=user_id
            )

        try:
            refresh_token = self.config.cipher.decrypt(
                connection.encrypted_refresh_token
            )
        except TokenEncryptionError:
            return await self._require_reauthorization(
                connection, "stored_token_invalid"
            )

        try:
            token = await self.client.refresh_access_token(refresh_token)
        except GoogleHealthAuthError as exc:
            logger.warning(
                "Google Health token refresh requires authorization: "
                "status_code=%s error_code=%s",
                exc.status_code,
                exc.error_code,
            )
            return await self._require_reauthorization(
                connection, exc.error_code or "authorization_required"
            )
        except GoogleHealthApiError as exc:
            if exc.error_code == "invalid_grant":
                return await self._require_reauthorization(connection, "invalid_grant")
            logger.warning(
                "Google Health token refresh failed: status_code=%s error_code=%s",
                exc.status_code,
                exc.error_code,
            )
            return await self._sync_result(status="failed", telegram_user_id=user_id)

        start_time, end_time = _sync_window(days)
        data_by_type: dict[str, list[dict[str, Any]]] = {}
        unavailable: list[str] = []
        records_fetched = 0
        # Optional archive-only readings cannot block a summary refresh.
        extra = [
            spec.key
            for spec in HEALTH_STREAMS
            if spec.key in _EXTRA_DAILY
            and connection.archive_consent_version
            >= GOOGLE_HEALTH_ARCHIVE_CONSENT_VERSION
            and SCOPE_PREFIX + spec.scope in connection.scopes
        ]
        for data_type in (*SYNC_DATA_TYPES, *extra):
            try:
                points = await self.client.list_data_points(
                    token.access_token,
                    data_type,
                    start_time=start_time,
                    end_time=end_time,
                )
            except GoogleHealthAuthError as exc:
                logger.warning(
                    "Google Health data fetch requires authorization: "
                    "data_type=%s status_code=%s error_code=%s",
                    data_type,
                    exc.status_code,
                    exc.error_code,
                )
                if exc.status_code == 403:
                    unavailable.append(data_type)
                    continue
                return await self._require_reauthorization(
                    connection, exc.error_code or "authorization_required"
                )
            except GoogleHealthApiError as exc:
                if data_type in _EXTRA_DAILY:
                    unavailable.append(data_type)
                    continue
                logger.warning(
                    "Google Health data fetch failed: data_type=%s "
                    "status_code=%s error_code=%s",
                    data_type,
                    exc.status_code,
                    exc.error_code,
                )
                return await self._sync_result(
                    status="failed", telegram_user_id=user_id
                )
            data_by_type[data_type] = points
            records_fetched += len(points)

        # Travel or a provider returning a crossing interval must not overwrite
        # previously saved days outside the replacement window.
        normalized_days = [
            day
            for day in normalize_data_points(data_by_type)
            if start_time[:10] <= day.date < end_time[:10]
        ]
        published = await self.storage.replace_daily_summaries(
            user_id,
            [day.to_dict() for day in normalized_days],
            start_date=start_time[:10],
            end_date=end_time[:10],
            sync=(connection, data_by_type),
        )
        if not published:
            return SyncResult(status="connection_changed", telegram_user_id=user_id)
        logger.info(
            "Google Health sync completed for one user "
            "(%d records, %d days, %d unavailable types)",
            records_fetched,
            len(normalized_days),
            len(unavailable),
        )
        return await self._sync_result(
            status="success",
            telegram_user_id=user_id,
            days_upserted=len(normalized_days),
            records_fetched=records_fetched,
            unavailable_data_types=tuple(unavailable),
        )

    async def sync_all(self, *, due_only: bool = False) -> list[SyncResult]:
        """Synchronize every active connection for the background scheduler."""
        cutoff = now_utc() - timedelta(hours=self.config.sync_interval_hours)
        return [
            await self.sync_user(c.telegram_user_id)
            for c in await self.storage.list_active_connections()
            if not due_only
            or not c.last_synced_at
            or datetime.fromisoformat(c.last_synced_at) <= cutoff
        ]

    async def summary(self, telegram_user_id: str, *, days: int = 7) -> dict[str, Any]:
        """Return normalized records and deterministic trend inputs."""
        return await summarize_stored_health(self.storage, telegram_user_id, days=days)

    def _decrypt_existing_token(
        self, connection: HealthConnection | None
    ) -> str | None:
        if connection is None or connection.encrypted_refresh_token is None:
            return None
        try:
            return self.config.cipher.decrypt(connection.encrypted_refresh_token)
        except TokenEncryptionError:
            return None


async def summarize_stored_health(
    storage: SqliteGoogleHealthStorage,
    telegram_user_id: str,
    *,
    days: int = 7,
) -> dict[str, Any]:
    """Read normalized records without requiring an OAuth client instance."""
    user_id = _canonical_user_id(telegram_user_id)
    connection = await storage.get_connection(user_id)
    if connection is None:
        return {"status": "not_connected"}
    if connection.status != "connected":
        status: dict[str, Any] = {"status": connection.status}
        if connection.last_synced_at is not None:
            status["last_synced_at"] = connection.last_synced_at
        if connection.last_sync_error:
            status["last_sync_error"] = connection.last_sync_error
        return status

    start_date, end_date = _date_window(days)
    summaries = await storage.get_daily_summaries(
        user_id, start_date=start_date, end_date=end_date
    )
    archive = await storage.archive.coverage(user_id)
    current = await storage.get_connection(user_id)
    if (
        current is None
        or current.status != "connected"
        or current.generation != connection.generation
    ):
        return {"status": "connection_changed"}
    return {
        "status": "success",
        "source": "google_health",
        "archive": archive,
        "days": summaries,
        "trends": _build_trends(summaries),
    }


def format_health_summary(summary: dict[str, Any]) -> str:
    """Render a concise, non-diagnostic Telegram summary."""
    status = summary.get("status")
    if status in _STATUS_MESSAGES:
        return _STATUS_MESSAGES[status]
    if status != "success":
        return (
            "I couldn't read your Google Health data right now. Please try again later."
        )

    archive = summary.get("archive", {})
    streams = archive.get("streams", {}) if isinstance(archive, dict) else {}
    archive_text = ""
    if isinstance(streams, dict) and streams:
        completed = sum(item.get("status") == "complete" for item in streams.values())
        gaps = sum(
            item.get("status")
            in {
                "permission_required",
                "reauthorization_required",
                "archive_consent_required",
            }
            for item in streams.values()
        )
        failed = sum(
            item.get("status")
            in {"failed", "blocked_membership_date", "record_too_large"}
            or item.get("mediaStatus") in {"unavailable", "permission_required"}
            for item in streams.values()
        )
        archive_text = (
            f"\nFull-history archive: {completed}/{len(streams)} streams scanned; "
            f"{gaps} need authorization; {failed} have acquisition gaps."
        )
    days = summary.get("days")
    if not isinstance(days, list) or not days:
        return (
            "Google Health is connected, but no imported records were available for "
            "the selected period. Missing values are omitted; nothing is guessed."
            + archive_text
        )

    lines = ["📊 Google Health summary"]
    for day in days:
        if not isinstance(day, dict) or not isinstance(
            date_value := day.get("date"), str
        ):
            continue
        fields = [date_value]
        if isinstance(day.get("steps"), int):
            fields.append(f"{day['steps']:,} steps")
        if isinstance(day.get("distance_meters"), (int, float)):
            fields.append(f"{day['distance_meters'] / 1000:.1f} km")
        if isinstance(day.get("active_minutes"), int):
            fields.append(f"{day['active_minutes']} active min")
        if isinstance(day.get("active_zone_minutes"), int):
            fields.append(f"{day['active_zone_minutes']} zone min")
        if isinstance(day.get("resting_heart_rate_bpm"), int):
            fields.append(f"resting HR {day['resting_heart_rate_bpm']} bpm")
        if (sleep_minutes := _sleep_minutes_in_day(day)) is not None:
            fields.append(f"sleep {_format_minutes(sleep_minutes)}")
        if isinstance(workouts := day.get("workouts"), list) and workouts:
            fields.append(f"{len(workouts)} workout(s)")
        lines.append("• " + " · ".join(fields))

    if isinstance(trends := summary.get("trends"), dict) and (
        trend_text := _format_trends(trends)
    ):
        lines.extend(["", "7-day data averages: " + trend_text])
    lines.extend(
        [
            "",
            "This is wellness information, not medical advice. Data depends on "
            "what Google Health retained from connected sources.",
        ]
    )
    return "\n".join(lines) + archive_text


def _canonical_user_id(user_id: str) -> str:
    canonical = health_user_id_for_telegram_user(user_id)
    if canonical is None:
        raise GoogleHealthOAuthError(
            "Google Health is available only in a private Telegram chat"
        )
    return canonical


def _hash_state(state: str) -> str:
    return hashlib.sha256(state.encode("utf-8")).hexdigest()


def _sync_window(days: int) -> tuple[str, str]:
    start_date, end_date = _date_window(days)
    zone = get_app_timezone()
    return (
        datetime.fromisoformat(start_date).replace(tzinfo=zone).isoformat(),
        datetime.fromisoformat(end_date).replace(tzinfo=zone).isoformat(),
    )


def _date_window(days: int) -> tuple[str, str]:
    safe_days = max(1, min(days, 14))
    current = now_utc().astimezone(get_app_timezone()).date()
    return (
        (current - timedelta(days=safe_days - 1)).isoformat(),
        (current + timedelta(days=1)).isoformat(),
    )


def _build_trends(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    days = [day for day in summaries if isinstance(day, dict)]
    series: dict[str, list[Any]] = {
        key: [day[key] for day in days if isinstance(day.get(key), (int, float))]
        for key in (
            "steps",
            "active_minutes",
            "active_zone_minutes",
            "resting_heart_rate_bpm",
        )
    }
    series["sleep_minutes"] = [
        minutes for day in days if (minutes := _sleep_minutes_in_day(day)) is not None
    ]
    return {
        key: {
            "average": round(sum(values) / len(values), 1),
            "latest": values[-1],
            "days_with_data": len(values),
        }
        for key, values in series.items()
        if values
    }


def _sleep_minutes_in_day(day: dict[str, Any]) -> int | None:
    sleeps = day.get("sleep")
    if not isinstance(sleeps, list):
        return None
    values = [
        item["minutes"]
        for item in sleeps
        if isinstance(item, dict) and isinstance(item.get("minutes"), int)
    ]
    return sum(values) if values else None


def _format_minutes(minutes: int) -> str:
    hours, remainder = divmod(minutes, 60)
    return f"{hours}h {remainder:02d}m" if hours else f"{remainder}m"


def _format_trends(trends: dict[str, Any]) -> str:
    parts = [
        f"{label} {item['average']}{' bpm' if key == 'resting_heart_rate_bpm' else ''}"
        for key, label in (
            ("steps", "steps"),
            ("active_minutes", "active min"),
            ("sleep_minutes", "sleep min"),
            ("resting_heart_rate_bpm", "resting HR"),
        )
        if isinstance(item := trends.get(key), dict)
        and isinstance(item.get("average"), (int, float))
    ]
    return ", ".join(parts)
