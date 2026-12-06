"""Background dispatch and reconciliation of Google Health nutrition exports."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

from .client import GoogleHealthApiError, GoogleHealthAuthError, GoogleHealthClient
from .config import GoogleHealthConfig, TokenEncryptionError, safe_error_code
from .storage import SqliteGoogleHealthStorage

logger = logging.getLogger(__name__)

_BASE_BACKOFF_SECONDS = 60.0
_MAX_BACKOFF_SECONDS = 3600.0
_POLL_INTERVAL_SECONDS = 60.0
_TOKEN_EXPIRY_SAFETY_MARGIN_SECONDS = 60.0
_TERMINAL_REVISION_STATES = {"synced", "deleted", "failed", "cancelled"}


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
        self._token_cache: dict[str, tuple[str, float]] = {}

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
        revisions = await nutrition.revisions(meal_id)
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
            await self.storage.mark_reauthorization_required(telegram_user_id)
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
                telegram_user_id, "stored_token_invalid"
            )
            return

        try:
            access_token = await self._get_access_token(health_user_id, refresh_token)
            outcome, error = await self._execute_revision_op(
                nutrition, access_token, pending
            )
        except GoogleHealthAuthError as exc:
            self._token_cache.pop(health_user_id, None)
            await self.storage.mark_reauthorization_required(
                telegram_user_id, exc.error_code or "authorization_required"
            )
            return
        except GoogleHealthApiError as exc:
            await self._backoff(nutrition, meal_id, attempts, desired_revision, exc)
            return

        if outcome == "resolved":
            await nutrition.record_remote_result(int(pending["sequence"]))
            still_pending, _ = _select_pending_revision(
                await nutrition.revisions(meal_id), desired_revision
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

    async def _get_access_token(self, health_user_id: str, refresh_token: str) -> str:
        """Return a cached access token, refreshing only on miss or expiry."""
        now = datetime.now(UTC).timestamp()
        cached = self._token_cache.get(health_user_id)
        if cached is not None and cached[1] > now:
            return cached[0]

        token = await self.client.refresh_access_token(refresh_token)
        expires_in = token.expires_in if token.expires_in is not None else 0
        expires_at = now + max(0.0, expires_in - _TOKEN_EXPIRY_SAFETY_MARGIN_SECONDS)
        self._token_cache[health_user_id] = (token.access_token, expires_at)
        return token.access_token

    async def _execute_revision_op(
        self, nutrition: Any, access_token: str, revision: dict[str, Any]
    ) -> tuple[str, Exception | None]:
        """Dispatch or reconcile one upsert or delete revision."""
        sequence = int(revision["sequence"])
        resource_name = str(revision["resource_name"])
        is_upsert = str(revision["operation"]) == "upsert"
        terminal = "synced" if is_upsert else "deleted"

        if str(revision["state"]) in {"uncertain", "in_flight"}:
            try:
                point = await self.client.get_data_point(access_token, resource_name)
            except GoogleHealthAuthError:
                raise
            except GoogleHealthApiError as exc:
                if exc.status_code == 404:
                    await nutrition.revision_state(
                        sequence, "queued" if is_upsert else "deleted"
                    )
                    return ("retry" if is_upsert else "resolved"), None
                if _is_transient(exc):
                    return "retry", exc
                await nutrition.revision_state(sequence, "failed")
                return "failed", exc
            if not is_upsert:
                await nutrition.revision_state(sequence, "queued")
                return "retry", None
            if _nutrition_log_matches(point, json.loads(revision["payload_json"])):
                await nutrition.revision_state(sequence, "synced")
                return "resolved", None
            await nutrition.revision_state(sequence, "failed")
            return "failed", _ProviderError("verification_mismatch")

        await nutrition.revision_state(sequence, "in_flight")
        try:
            operation = (
                await self.client.create_nutrition_log(
                    access_token, resource_name, json.loads(revision["payload_json"])
                )
                if is_upsert
                else await self.client.delete_nutrition_log(access_token, resource_name)
            )
        except GoogleHealthAuthError:
            raise
        except GoogleHealthApiError as exc:
            if not is_upsert and exc.status_code == 404:
                await nutrition.revision_state(sequence, "deleted")
                return "resolved", None
            if _is_transient(exc):
                await nutrition.revision_state(sequence, "uncertain")
                return "retry", exc
            await nutrition.revision_state(sequence, "failed")
            return "failed", exc

        if operation.successful:
            await nutrition.revision_state(sequence, terminal)
            return "resolved", None
        if not operation.done:
            await nutrition.revision_state(sequence, "uncertain")
            return "retry", None
        await nutrition.revision_state(sequence, "failed")
        return "failed", _ProviderError(operation.error_code)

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


def _nutrition_log_matches(point: dict[str, Any], payload: dict[str, Any]) -> bool:
    remote = point.get("nutritionLog")
    intended = payload.get("nutritionLog")
    if not isinstance(remote, dict) or not isinstance(intended, dict):
        return False
    return remote.get("foodDisplayName") == intended.get("foodDisplayName") and (
        remote.get("energy") or {}
    ).get("kcal") == (intended.get("energy") or {}).get("kcal")
