"""Background dispatch and reconciliation of Google Health nutrition exports."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

from .client import (
    GoogleHealthApiError,
    GoogleHealthAuthError,
    GoogleHealthClient,
    provider_meal_name,
)
from .config import GoogleHealthConfig, TokenEncryptionError, safe_error_code
from .nutrition_storage import NutritionStorage
from .storage import SqliteGoogleHealthStorage

logger = logging.getLogger(__name__)

_BASE_BACKOFF_SECONDS = 60.0
_MAX_BACKOFF_SECONDS = 3600.0
_POLL_INTERVAL_SECONDS = 60.0
_TOKEN_EXPIRY_SAFETY_MARGIN_SECONDS = 60.0
_TERMINAL_REVISION_STATES = {"synced", "deleted", "failed", "cancelled"}
# A completed Operation may still report an ambiguous server failure. Only
# explicit Google RPC rejections (status or numeric code) prove no creation.
_CREATE_REJECTIONS = {
    "INVALID_ARGUMENT",
    "provider_error_3",
    "PERMISSION_DENIED",
    "provider_error_7",
    "RESOURCE_EXHAUSTED",
    "provider_error_8",
    "UNAUTHENTICATED",
    "provider_error_16",
}


class NutritionExportWorker:
    """Dispatch pending nutrition export jobs and reconcile ambiguous ones."""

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
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._wake_event = asyncio.Event()
        self._token_cache: dict[tuple[str, str, str], tuple[str, float]] = {}

    async def start(self) -> None:
        """Start the dispatch loop: every 60s, or immediately on ``wake()``."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(
            self._run_loop(), name="google_health_nutrition_export"
        )
        logger.info("Google Health nutrition export worker started")

    async def stop(self) -> None:
        """Stop the dispatch loop and wait for a running tick to finish."""
        if not self._running:
            return
        self._running = False
        self._wake_event.set()
        if self._task is not None:
            await self._task
            self._task = None
        logger.info("Google Health nutrition export worker stopped")

    async def close(self) -> None:
        """Close the owned Google Health HTTP client."""
        await self.client.close()

    def wake(self) -> None:
        """Trigger an immediate dispatch tick instead of waiting for the timer."""
        self._wake_event.set()

    async def _run_loop(self) -> None:
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._wake_event.wait(), timeout=_POLL_INTERVAL_SECONDS
                )
            self._wake_event.clear()
            if not self._running:
                return
            await self._dispatch_due()

    async def _dispatch_due(self) -> None:
        """Process one bounded batch of due export jobs, isolating failures."""
        try:
            due = await self.storage.nutrition.due(datetime.now(UTC).timestamp())
        except Exception:
            logger.exception("Failed to load due Google Health export jobs")
            return
        for row in due:
            try:
                await self._process_meal(row)
            except Exception:
                logger.exception("Google Health export job failed unexpectedly")

    async def _process_meal(self, row: dict[str, Any]) -> None:
        meal_id = int(row["meal_id"])
        telegram_user_id = str(row["telegram_user_id"])
        health_user_id = str(row["health_user_id"])
        attempts = int(row["attempts"])
        desired_revision = row["desired_revision"]
        desired_operation = row["desired_operation"]

        nutrition = self.storage.nutrition
        # A retained revision may belong to an earlier Google account. Never
        # dispatch it, or cancel a more recent edit taken after the due snapshot.
        prefix = f"users/{health_user_id}/dataTypes/nutrition-log/dataPoints/"
        revisions = [
            r
            for r in await nutrition.revisions(meal_id)
            if str(r["resource_name"]).startswith(prefix)
        ]
        if await nutrition.meal(meal_id) != row:
            return
        if desired_revision and not str(desired_revision).startswith(prefix):
            await nutrition.result(
                meal_id,
                "failed",
                error="unverified_meal_id",
                expected_revision=desired_revision,
            )
            return
        pending, stale = _select_pending_revision(revisions, desired_revision)
        for revision in stale:
            await nutrition.revision_state(int(revision["sequence"]), "cancelled")

        if pending is None:
            if _desired_revision_state(revisions, desired_revision) != "failed":
                await nutrition.result(
                    meal_id,
                    _final_status(desired_operation),
                    expected_revision=desired_revision,
                )
            return

        connection = await self.storage.get_connection(telegram_user_id)
        if (
            connection is None
            or connection.status != "connected"
            or connection.encrypted_refresh_token is None
        ):
            await nutrition.result(
                meal_id, "authorization_required", expected_revision=desired_revision
            )
            return
        if connection.health_user_id != health_user_id:
            await nutrition.result(
                meal_id,
                "cancelled",
                error="account_replaced",
                expected_revision=desired_revision,
            )
            return
        if not connection.has_nutrition_scopes:
            await nutrition.result(
                meal_id,
                "authorization_required",
                error="nutrition_scope_missing",
                expected_revision=desired_revision,
            )
            return

        try:
            refresh_token = self.config.cipher.decrypt(
                connection.encrypted_refresh_token
            )
        except TokenEncryptionError:
            await self.storage.mark_reauthorization_required(
                telegram_user_id, "stored_token_invalid", expected=connection
            )
            return

        token_key = (telegram_user_id, health_user_id, connection.generation)
        try:
            access_token = await self._get_access_token(token_key, refresh_token)
            if pending["state"] == "queued" and not await nutrition.claim_revision(
                int(pending["sequence"]), row, connection.generation
            ):
                return
            outcome, error = await self._execute_revision_op(
                nutrition, access_token, pending, health_user_id
            )
        except GoogleHealthAuthError as exc:
            self._token_cache.pop(token_key, None)
            await self.storage.mark_reauthorization_required(
                telegram_user_id,
                exc.error_code or "authorization_required",
                expected=connection,
            )
            return
        except GoogleHealthApiError as exc:
            await self._backoff(nutrition, meal_id, attempts, desired_revision, exc)
            return

        # An edit or withdrawal took over while Google rejected the old create.
        # A withdrawal shares its local key, so the revision check alone is
        # insufficient to protect its status from the obsolete result.
        if outcome == "superseded":
            return
        if outcome == "resolved":
            await nutrition.record_remote_result(int(pending["sequence"]))
            still_pending, _ = _select_pending_revision(
                [
                    r
                    for r in await nutrition.revisions(meal_id)
                    if str(r["resource_name"]).startswith(prefix)
                ],
                desired_revision,
            )
            await nutrition.result(
                meal_id,
                _final_status(desired_operation)
                if still_pending is None
                else "pending",
                next_attempt=0,
                expected_revision=desired_revision,
            )
        elif outcome == "failed":
            safe_error = _safe_error_code(error)
            await nutrition.result(
                meal_id, "failed", error=safe_error, expected_revision=desired_revision
            )
            logger.warning(
                "Google Health nutrition export failed permanently: error_code=%s",
                safe_error,
            )
        else:
            await self._backoff(nutrition, meal_id, attempts, desired_revision, error)

    async def _get_access_token(
        self, token_key: tuple[str, str, str], refresh_token: str
    ) -> str:
        """Return a cached access token, refreshing only on miss or expiry."""
        now = datetime.now(UTC).timestamp()
        cached = self._token_cache.get(token_key)
        if cached is not None and cached[1] > now:
            return cached[0]

        token = await self.client.refresh_access_token(refresh_token)
        expires_in = token.expires_in if token.expires_in is not None else 0
        expires_at = now + max(0.0, expires_in - _TOKEN_EXPIRY_SAFETY_MARGIN_SECONDS)
        self._token_cache[token_key] = (token.access_token, expires_at)
        return token.access_token

    async def _execute_revision_op(
        self,
        nutrition: NutritionStorage,
        access_token: str,
        revision: dict[str, Any],
        health_user_id: str,
    ) -> tuple[str, Exception | None]:
        """Dispatch a single revision. Only verified deletes are replayable."""
        sequence = int(revision["sequence"])
        is_upsert = revision["operation"] == "upsert"
        resource_name = (
            None
            if is_upsert
            else provider_meal_name(revision["delete_target"], health_user_id)
        )

        async def unverified() -> tuple[str, Exception]:
            # Uncertain creates remain barriers to every later correction.
            # They must never become eligible for the manual retry command.
            await nutrition.revision_state(
                sequence, "uncertain" if is_upsert else "failed"
            )
            return "failed", _ProviderError("unverified_meal_id")

        async def rejected(
            error: Exception, *, retry: bool = False
        ) -> tuple[str, Exception | None]:
            if await nutrition.reject_revision(
                sequence, "queued" if retry else "failed"
            ):
                return "superseded", None
            return ("retry" if retry else "failed"), error

        if is_upsert:
            if revision["state"] != "queued":
                return await unverified()
        elif not resource_name:
            return await unverified()
        elif revision["state"] == "failed":
            return "failed", _ProviderError("prior_delete_failed")
        elif revision["state"] in {"uncertain", "in_flight"}:
            try:
                await self.client.get_data_point(access_token, resource_name)
            except GoogleHealthAuthError:
                raise
            except GoogleHealthApiError as exc:
                if exc.status_code == 404:
                    await nutrition.revision_state(sequence, "deleted")
                    return "resolved", None
                if _is_transient(exc):
                    return "retry", exc
                await nutrition.revision_state(sequence, "failed")
                return "failed", exc
            await nutrition.revision_state(sequence, "queued")
            return "retry", None

        try:
            if resource_name:
                operation = await self.client.delete_nutrition_log(
                    access_token, resource_name
                )
            else:
                operation = await self.client.create_nutrition_log(
                    access_token,
                    revision["resource_name"],
                    json.loads(revision["payload_json"]),
                )
        except GoogleHealthAuthError:
            await nutrition.reject_revision(sequence, "queued")
            raise
        except GoogleHealthApiError as exc:
            if not is_upsert and exc.status_code == 404:
                await nutrition.revision_state(sequence, "deleted")
                return "resolved", None
            if exc.status_code == 429:
                return await rejected(exc, retry=True)
            if is_upsert and exc.status_code not in {400, 403, 404, 422}:
                return await unverified()
            if _is_transient(exc):
                await nutrition.revision_state(sequence, "uncertain")
                return "retry", exc
            return await rejected(exc)

        if operation.successful:
            if is_upsert:
                name = provider_meal_name(
                    (operation.response or {}).get("name"), health_user_id
                )
                if not name or not await nutrition.confirm_create(sequence, name):
                    return await unverified()
            else:
                await nutrition.revision_state(sequence, "deleted")
            return "resolved", None
        if not operation.done:
            if is_upsert:
                return await unverified()
            await nutrition.revision_state(sequence, "uncertain")
            return "retry", None
        if is_upsert and (
            operation.response is not None
            or operation.error_code not in _CREATE_REJECTIONS
        ):
            return await unverified()
        return await rejected(_ProviderError(operation.error_code))

    async def _backoff(
        self,
        nutrition: Any,
        meal_id: int,
        attempts: int,
        expected_revision: str | None,
        error: Exception | None,
    ) -> None:
        delay = min(_BASE_BACKOFF_SECONDS * (2**attempts), _MAX_BACKOFF_SECONDS)
        retry_after = getattr(error, "retry_after_seconds", None)
        if isinstance(retry_after, int | float):
            delay = max(delay, min(float(retry_after), _MAX_BACKOFF_SECONDS))
        await nutrition.result(
            meal_id,
            "pending",
            error=_safe_error_code(error),
            next_attempt=datetime.now(UTC).timestamp() + delay,
            expected_revision=expected_revision,
        )


class _ProviderError(Exception):
    """Wrap a safe Google Health operation error code for uniform handling."""

    def __init__(self, error_code: str | None) -> None:
        super().__init__(error_code or "provider_error")
        self.error_code = error_code or "provider_error"


def _final_status(desired_operation: Any) -> str:
    return "deleted" if str(desired_operation) == "delete" else "synced"


def _select_pending_revision(
    revisions: list[dict[str, Any]], desired_revision: str | None
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Pick the oldest unresolved revision, cancelling never-dispatched creates."""
    stale: list[dict[str, Any]] = []
    for revision in revisions:
        if revision["operation"] == "delete" and revision["state"] == "failed":
            return revision, stale
        if str(revision["state"]) in _TERMINAL_REVISION_STATES:
            continue
        if (
            str(revision["operation"]) == "upsert"
            and str(revision["resource_name"]) != desired_revision
            and str(revision["state"]) == "queued"
        ):
            stale.append(revision)
            continue
        return revision, stale
    return None, stale


def _desired_revision_state(
    revisions: list[dict[str, Any]], desired_revision: str | None
) -> str | None:
    """Return the latest state for the parent's current desired resource."""
    matching = [r for r in revisions if r.get("resource_name") == desired_revision]
    return str(matching[-1]["state"]) if matching else None


def _is_transient(exc: GoogleHealthApiError) -> bool:
    return (
        exc.transport
        or exc.status_code is None
        or exc.status_code == 429
        or exc.status_code >= 500
    )


def _safe_error_code(error: Exception | None) -> str | None:
    if error is None:
        return None
    code = getattr(error, "error_code", None)
    return safe_error_code(
        code if isinstance(code, str) else None, type(error).__name__
    )
