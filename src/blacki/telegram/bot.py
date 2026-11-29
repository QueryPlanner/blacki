"""Telegram bot client backed by the shared ADK runtime."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import logging
import re
import sqlite3
from collections.abc import Coroutine, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import httpx
from google.genai import types

from blacki.health.config import telegram_chat_id_for_health_user
from blacki.health.service import (
    GoogleHealthOAuthError,
    GoogleHealthService,
    SyncResult,
    format_health_summary,
)
from blacki.models.inference import (
    InferenceProfile,
    inference_profile_from_environment,
    load_inference_profile,
)
from blacki.reminders.context import reminder_turn
from blacki.reminders.storage import Reminder
from blacki.runtime.adk import AdkRuntime, EmptyModelResponseError, SessionLocator
from blacki.utils.preferences import get_preferences_storage
from blacki.wiki.pages import MEMORY_PATH, Page
from blacki.wiki.storage import WikiStore
from blacki.wiki.tools import WikiTurn, wiki_turn

from . import TelegramConfig
from .access import TelegramAccessStorage, TelegramIdentity, get_telegram_access_storage
from .album_buffer import AlbumBuffer, _BufferedAlbum
from .api import TelegramApiClient, TelegramApiError
from .formatting import escape_markdown_plain, format_for_telegram
from .progress_callbacks import clear_telegram_progress_for_conversation
from .settings_menu import SettingsMenu
from .streaming import split_long_message
from .transcription import (
    MAX_CLOUDFLARE_WHISPER_AUDIO_BYTES,
    MAX_CONCURRENT_CLOUDFLARE_TRANSCRIPTIONS,
    CloudflareWhisperError,
    CloudflareWhisperTranscriber,
)
from .types import (
    BotCommand,
    CallbackQuery,
    ChatType,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    ParseMode,
    Update,
    User,
    WebAppInfo,
)

if TYPE_CHECKING:
    from blacki.gmail.oauth import GmailOAuthService
    from blacki.user_files import IngestResult

logger = logging.getLogger(__name__)

POLLING_TIMEOUT = 30
_POLLING_FAILURE_THRESHOLD = 5
_FATAL_ERROR_CODES = {401, 403}
_POLLING_TRANSPORT_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)
_MAX_EMPTY_RESPONSE_RETRIES = 1
_TELEGRAM_USER_ID_PATTERN = re.compile(r"^telegram-chat-(-?\d+)(?:-thread-(\d+))?$")
_MAX_NATIVE_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_TELEGRAM_FILE_BYTES = 20 * 1024 * 1024
_IMAGE_FILE_EXTENSIONS = frozenset({".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"})
_DEFAULT_IMAGE_PROMPT = "Describe this image."
_MAX_ALBUM_ITEMS = 10
_MAX_ALBUM_BYTES = 20 * 1024 * 1024
_NATIVE_IMAGE_STORAGE_TIMEOUT_SECONDS = 5.0


def _looks_like_image_attachment(file_name: str, mime_type: str | None) -> bool:
    """Return whether an upload should get visual-inspection guidance."""
    return (mime_type or "").strip().lower().startswith("image/") or Path(
        file_name
    ).suffix.lower() in _IMAGE_FILE_EXTENSIONS


def _is_image_document(mime_type: str | None) -> bool:
    """Return whether Telegram sent a document with an image media type."""
    return (mime_type or "").strip().lower().startswith("image/")


def _model_command_argument(text: str) -> str | None:
    """Parse model commands consistently for dispatch and turn ordering."""
    parts = text.split(maxsplit=1)
    if parts and parts[0].split("@", 1)[0] in {"/model", "/models"}:
        return parts[1].strip() if len(parts) == 2 else ""
    return None


def _format_google_health_sync_counts(value: object) -> str:
    """Render safe durable meal-sync counts without provider details."""
    if not isinstance(value, Mapping):
        return ""

    labels = (
        ("pending", "pending"),
        ("synced", "synced"),
        ("failed", "failed"),
        ("authorization_required", "awaiting authorization"),
    )
    parts: list[str] = []
    for key, label in labels:
        count = value.get(key)
        if isinstance(count, int) and count >= 0:
            parts.append(f"{count} {label}")
    if not parts:
        return ""
    return "Meal sync status (pending includes deletions): " + ", ".join(parts)


def _format_health_sync_result(result: SyncResult) -> str:
    """Render a provider-sync result without exposing IDs or error payloads."""
    if result.status == "not_connected":
        text = "Google Health is not connected. Use /connect_health first."
        return _append_google_health_sync_counts(text, result)
    if result.status == "reauthorization_required":
        text = (
            "Google Health needs authorization again. Use /connect_health to reconnect."
        )
        return _append_google_health_sync_counts(text, result)
    if result.status == "rate_limited":
        text = "A Google Health refresh was requested recently. Please try again later."
        return _append_google_health_sync_counts(text, result)
    if result.status == "success":
        text = (
            f"Google Health refreshed {result.days_upserted} day(s) from "
            f"{result.records_fetched} record(s)."
        )
        return _append_google_health_sync_counts(text, result)
    text = "Google Health could not be refreshed right now. Please try again later."
    return _append_google_health_sync_counts(text, result)


def _append_google_health_sync_counts(text: str, result: object) -> str:
    """Append durable meal-sync counts when the health service provides them."""
    counts = _format_google_health_sync_counts(
        getattr(result, "google_health_sync", None)
    )
    return f"{text}\n{counts}" if counts else text


def _is_forwarded(message: Message) -> bool:
    """Return True when Telegram attributes the message to another sender."""
    return bool(
        message.forward_origin
        or message.forward_from
        or message.forward_from_chat
        or message.forward_sender_name
        or message.sender_chat
    )


_MEMORY_LIST_CHARACTERS = 3500


def _page_list_text(pages: Sequence[Page]) -> str:
    """List page paths and sizes that fit in one Telegram message."""
    lines: list[str] = []
    used = 0
    for index, page in enumerate(pages):
        label = " (always loaded)" if page.path == MEMORY_PATH else ""
        line = f"{page.path} ({len(page.markdown)} chars){label}"
        if used + len(line) > _MEMORY_LIST_CHARACTERS:
            lines.append(f"…and {len(pages) - index} more.")
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


@dataclass(slots=True, frozen=True)
class TelegramSessionIdentity:
    """Stable Telegram identifiers used to resolve ADK sessions."""

    conversation_key: str
    user_id: str
    session_id_prefix: str


class VoiceTranscriber(Protocol):
    """Protocol implemented by the Telegram voice transcription service."""

    async def transcribe(self, audio_bytes: bytes) -> str:
        """Return the transcript for one voice note."""

    async def close(self) -> None:
        """Release any provider resources."""


class TelegramBot:
    """Telegram bot client that sends typing indicators and final replies."""

    def __init__(
        self,
        config: TelegramConfig,
        runtime: AdkRuntime,
        google_health_service: GoogleHealthService | None = None,
        access_storage: TelegramAccessStorage | None = None,
        voice_transcriber: VoiceTranscriber | None = None,
        gmail_oauth_service: GmailOAuthService | None = None,
        wiki_store: WikiStore | None = None,
    ) -> None:
        """Initialize the Telegram bot."""
        self.config = config
        self.runtime = runtime
        self.google_health_service = google_health_service
        self.gmail_oauth_service = gmail_oauth_service
        self.access_storage = access_storage
        self.wiki_store = wiki_store
        self._voice_transcriber = (
            voice_transcriber or CloudflareWhisperTranscriber.from_environment()
        )
        self._voice_transcription_semaphore = asyncio.Semaphore(
            MAX_CONCURRENT_CLOUDFLARE_TRANSCRIPTIONS
        )
        self._api: TelegramApiClient | None = None
        self._running = False
        self._polling_task: asyncio.Task[None] | None = None
        self._conversation_tasks: dict[str, asyncio.Task[None]] = {}
        self._conversation_task_seqs: dict[str, int] = {}
        self._conversation_task_kinds: dict[str, str] = {}
        self._conversation_turn_locks: dict[str, asyncio.Lock] = {}
        self._album_buffer = AlbumBuffer(on_flush=self._on_album_flushed)
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._miniapp_url: str | None = None
        self._chat_type_context: ContextVar[ChatType | None] = ContextVar(
            "telegram_chat_type", default=None
        )
        self._settings_menu = SettingsMenu(
            api_provider=lambda: self.api,
            load_profile=self._load_chat_profile,
        )

    @property
    def api(self) -> TelegramApiClient:
        """Get or create the Telegram API client."""
        if self._api is None:
            if not self.config.telegram_bot_token:
                msg = "TELEGRAM_BOT_TOKEN is required"
                raise ValueError(msg)
            self._api = TelegramApiClient(self.config.telegram_bot_token)
        return self._api

    async def start_polling(self) -> None:
        """Start the bot polling loop."""
        if not self.config.is_configured():
            logger.info("Telegram bot not configured, skipping start")
            return

        logger.info("Starting Telegram bot polling...")
        self._running = True

        await self._register_commands()

        self._polling_task = asyncio.create_task(self._polling_loop())
        logger.info("Telegram bot started successfully")

    async def stop(self) -> None:
        """Stop the bot gracefully."""
        logger.info("Stopping Telegram bot...")
        self._running = False

        if self._polling_task is not None:
            self._polling_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._polling_task

        await self._album_buffer.shutdown()

        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*self._background_tasks, return_exceptions=True)

        try:
            await self.runtime.close()
        finally:
            if self._voice_transcriber is not None:
                await self._voice_transcriber.close()

        await self._settings_menu.aclose()

        if self._api is not None:
            await self._api.close()

        logger.info("Telegram bot stopped")

    def attach_miniapp(self, launch_url: str | None) -> None:
        """Connect the Mini App: access checks, prompts and the menu button."""
        from blacki.miniapp.service import hooks

        self._miniapp_url = launch_url
        hooks.authorize = self.miniapp_user_authorized
        hooks.send_prompt = self.submit_miniapp_prompt
        if launch_url:
            task = asyncio.create_task(self._set_miniapp_menu_button(launch_url))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _set_miniapp_menu_button(self, launch_url: str) -> None:
        try:
            await self.api.set_chat_menu_button(
                menu_button={
                    "type": "web_app",
                    "text": "Open app",
                    "web_app": {"url": launch_url},
                }
            )
            logger.info("Mini App menu button set")
        except Exception:
            logger.exception("Could not set the Mini App menu button")

    async def miniapp_user_authorized(self, telegram_user_id: int) -> bool:
        """Apply the bot's access policy to a verified Mini App user."""
        if not self.config.access_control_enabled:
            return True
        try:
            return await self._get_access_storage().is_authorized(
                telegram_user_id, self._access_code_fingerprint()
            )
        except Exception:
            logger.exception("Mini App access check failed closed")
            return False

    async def submit_miniapp_prompt(self, telegram_user_id: int, text: str) -> None:
        """Queue a confirmed Mini App question as a turn in the private chat.

        The turn waits behind any in-flight turn instead of cancelling it, and is
        echoed into the chat so the user can see where it came from.
        """
        chat_id = telegram_user_id
        chat_key = str(chat_id)
        identity = self._build_session_identity(
            chat_id=chat_key, message_thread_id=None
        )
        state = self._build_session_state(
            chat_id=chat_key,
            message_thread_id=None,
            conversation_key=identity.conversation_key,
            chat_type=ChatType.PRIVATE,
            sender_user_id=telegram_user_id,
        )
        state["temp:origin"] = "miniapp"
        await self.api.send_message(chat_id=chat_id, text=f"From the app: {text}")
        turn = self._run_turn_and_send_response(
            session_identity=identity,
            chat_id=chat_id,
            message_thread_id=None,
            state=state,
            message_text=(
                "[Sent from the Blacki Mini App by the user, after confirming] " + text
            ),
        )

        async def run() -> None:
            try:
                # seq 0 never supersedes an in-flight turn; it queues on the lock.
                with wiki_turn(self._private_wiki_turn(chat_id, identity)):
                    await self._run_sequenced_turn(
                        identity.conversation_key,
                        0,
                        turn,
                        progress_chat_id=chat_id,
                        progress_thread_id=None,
                    )
            except asyncio.CancelledError:
                logger.info("Mini App prompt superseded by a newer message")
            except Exception:
                logger.exception("Mini App prompt turn failed")

        task = asyncio.create_task(run(), name="miniapp_prompt")
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _send_miniapp_button(self, chat_id: int) -> None:
        if not self._miniapp_url:
            await self.api.send_message(
                chat_id=chat_id,
                text="The app isn't set up yet. Set MINIAPP_PUBLIC_URL on the server.",
            )
            return
        await self.api.send_message(
            chat_id=chat_id,
            text="Open Blacki's app:",
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="Open app",
                            callback_data=None,
                            web_app=WebAppInfo(url=self._miniapp_url),
                        )
                    ]
                ]
            ),
        )

    async def _register_commands(self) -> None:
        """Register bot commands with Telegram's command menu."""
        commands = [
            BotCommand(command="start", description="Start a conversation"),
            BotCommand(command="help", description="Show available commands"),
            BotCommand(
                command="reset", description="Start a fresh conversation session"
            ),
            BotCommand(command="model", description="Select AI model for this chat"),
            BotCommand(
                command="thinking",
                description="Set reasoning effort for this chat",
            ),
            BotCommand(
                command="connect_gmail",
                description="Connect Gmail to search emails and prepare drafts",
            ),
            BotCommand(
                command="disconnect_gmail",
                description="Disconnect Gmail and remove credentials",
            ),
        ]
        commands.append(BotCommand(command="app", description="Open Blacki's app"))
        if self.wiki_store is not None:
            commands.append(
                BotCommand(
                    command="memory",
                    description="Turn private wiki memory on or off, or list pages",
                )
            )
        if self.google_health_service is not None:
            commands.extend(
                [
                    BotCommand(
                        command="connect_health",
                        description="Connect Google Health and meal sync",
                    ),
                    BotCommand(
                        command="health_summary",
                        description="Show your Google Health summary",
                    ),
                    BotCommand(
                        command="health_refresh",
                        description="Refresh Google Health data",
                    ),
                    BotCommand(
                        command="disconnect_health",
                        description="Disconnect Google Health and meal sync",
                    ),
                ]
            )
        try:
            await self.api.set_my_commands(commands)
            logger.info("Registered Telegram bot commands")
        except (TelegramApiError, *_POLLING_TRANSPORT_ERRORS) as exc:
            logger.warning("Failed to register bot commands (%s)", type(exc).__name__)

    async def _polling_loop(self) -> None:
        """Long polling loop for updates."""
        offset = 0
        consecutive_errors = 0
        consecutive_unexpected_errors = 0

        while self._running:
            try:
                updates = await self.api.get_updates(
                    offset=offset,
                    timeout=POLLING_TIMEOUT,
                    allowed_updates=["message", "callback_query"],
                )

                if consecutive_errors:
                    logger.info(
                        "Telegram polling recovered after %d consecutive errors",
                        consecutive_errors,
                    )
                consecutive_errors = 0
                consecutive_unexpected_errors = 0

                for update in updates:
                    offset = update.update_id + 1
                    task = asyncio.create_task(self._safe_handle_update(update))
                    self._background_tasks.add(task)
                    task.add_done_callback(self._background_tasks.discard)
                continue

            except asyncio.CancelledError:
                raise
            except _POLLING_TRANSPORT_ERRORS as exc:
                consecutive_unexpected_errors = 0
                logger.warning(
                    "Telegram transport error in polling loop: %s", type(exc).__name__
                )
            except TelegramApiError as exc:
                status = exc.error_code
                if status in _FATAL_ERROR_CODES:
                    logger.critical(
                        "Fatal Telegram API error (status=%s), stopping polling",
                        status,
                    )
                    return
                if status == 408 or (status is not None and 500 <= status < 600):
                    consecutive_unexpected_errors = 0
                    logger.warning(
                        "Transient Telegram API error in polling loop: HTTP %d", status
                    )
                else:
                    consecutive_unexpected_errors += 1
                    if consecutive_unexpected_errors >= _POLLING_FAILURE_THRESHOLD:
                        logger.error(
                            "Too many consecutive Telegram API errors (%d), "
                            "stopping polling (status=%s)",
                            consecutive_unexpected_errors,
                            status,
                        )
                        return
                    logger.warning(
                        "Telegram API error in polling loop (status=%s)", status
                    )
            except Exception:
                consecutive_unexpected_errors += 1
                logger.exception("Error in polling loop")
                if consecutive_unexpected_errors >= _POLLING_FAILURE_THRESHOLD:
                    logger.error(
                        "Too many consecutive errors (%d), stopping polling",
                        consecutive_unexpected_errors,
                    )
                    return

            consecutive_errors += 1
            if consecutive_errors == _POLLING_FAILURE_THRESHOLD:
                logger.error(
                    "Telegram polling still failing after %d consecutive errors, "
                    "retrying",
                    consecutive_errors,
                )
            await asyncio.sleep(min(5 * consecutive_errors, 60))

    async def _safe_handle_update(self, update: Update) -> None:
        """Handle update concurrently and allow cancellation."""
        if not await self._authorize_update(update):
            return

        if update.callback_query:
            # Handle callback queries immediately without cancelling conversation tasks
            try:
                await self._handle_callback_query(update.callback_query)
            except Exception:
                logger.exception("Error handling callback query")
            return

        if update.message is None:
            return

        if update.message.media_group_id is not None and (
            update.message.photo or update.message.document is not None
        ):
            await self._album_buffer.add_message(update.message, update.update_id)
            return

        chat_id = update.message.chat.id
        message_thread_id = update.message.message_thread_id
        conversation_key = self._build_conversation_key(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
        )

        current_seq = update.update_id
        turn_kind = "media" if update.message.photo else "text"
        if update.message.document is not None:
            turn_kind = "document"
        elif _model_command_argument(update.message.text or ""):
            turn_kind = "settings"

        for active_album in self._album_buffer.get_active(chat_id, message_thread_id):
            if active_album.future is not None:
                try:
                    await asyncio.shield(active_album.future)
                except asyncio.CancelledError:
                    current_task = asyncio.current_task()
                    if current_task is not None and current_task.cancelling() > 0:
                        raise
                except Exception as exc:
                    # Let the next message proceed if the album turn failed.
                    logger.warning("Album buffer wait suppressed error: %s", exc)

        await self._run_sequenced_turn(
            conversation_key,
            current_seq,
            self._handle_update(update),
            progress_chat_id=chat_id,
            progress_thread_id=message_thread_id,
            turn_kind=turn_kind,
        )

    def _access_code_fingerprint(self) -> str:
        """Return a non-plaintext marker used to invalidate rotated access codes."""
        access_code = self.config.telegram_access_code
        if access_code is None:  # pragma: no cover - guarded by caller
            raise RuntimeError("Telegram access code is not configured")
        return hashlib.sha256(access_code.encode("utf-8")).hexdigest()

    def _get_access_storage(self) -> TelegramAccessStorage:
        """Get the injected or process-wide access storage."""
        return self.access_storage or get_telegram_access_storage()

    async def _authorize_update(self, update: Update) -> bool:
        """Allow only authenticated private Telegram traffic into the bot."""
        message = update.message
        callback = update.callback_query
        if message is None and callback is not None:
            message = callback.message

        sender = (
            callback.from_user
            if callback is not None
            else (message.from_user if message is not None else None)
        )
        if not self.config.access_control_enabled:
            await self._record_identity_if_private(message, sender)
            return True

        if message is None or message.chat.type != ChatType.PRIVATE:
            if callback is not None:
                await self.api.answer_callback_query(
                    callback.id, text="Access required"
                )
            return False

        if sender is None or sender.id != message.chat.id:
            return False

        storage = self._get_access_storage()
        fingerprint = self._access_code_fingerprint()
        try:
            authorized = await storage.is_authorized(sender.id, fingerprint)
            has_authorization_record = await storage.has_authorization_record(sender.id)
            if not authorized and not has_authorization_record:
                authorized = await self._grant_legacy_access_if_applicable(
                    message, sender, storage
                )
            if authorized:
                await storage.record_identity(self._identity_from_user(sender))
                return True
            if callback is not None:
                await self.api.answer_callback_query(
                    callback.id, text="Access required"
                )
                return False
            return await self._handle_new_user_start(message, sender, storage)
        except Exception:
            logger.exception("Telegram access control failed closed")
            return False

    async def _record_identity_if_private(
        self,
        message: Message | None,
        sender: User | None,
    ) -> None:
        """Persist a direct-chat sender label when local storage is available."""
        if (
            message is None
            or message.chat.type != ChatType.PRIVATE
            or sender is None
            or sender.id != message.chat.id
        ):
            return

        try:
            await self._get_access_storage().record_identity(
                self._identity_from_user(sender)
            )
        except RuntimeError:
            logger.debug("Telegram identity storage is unavailable; skipping label")
        except Exception:
            logger.exception("Telegram identity recording failed; continuing update")

    async def _grant_legacy_access_if_applicable(
        self,
        message: Message,
        sender: User,
        storage: TelegramAccessStorage,
    ) -> bool:
        """Grandfather a historical direct chat without changing its session key."""
        session_identity = self._build_session_identity(
            chat_id=str(message.chat.id),
            message_thread_id=None,
        )
        has_history = await self.runtime.has_existing_session(
            locator=SessionLocator(
                user_id=session_identity.user_id,
                session_id_prefix=session_identity.session_id_prefix,
            )
        )
        if not has_history:
            return False
        await storage.grant(sender.id, source="legacy")
        return True

    async def _handle_new_user_start(
        self,
        message: Message,
        sender: User,
        storage: TelegramAccessStorage,
    ) -> bool:
        """Authenticate a new private user through the locally consumed /start code."""
        command, separator, supplied_code = (message.text or "").partition(" ")
        if command != "/start" or not separator:
            await self.api.send_message(
                chat_id=message.chat.id,
                text="Access required. Send /start followed by your access code.",
            )
            return False

        configured_code = self.config.telegram_access_code
        if configured_code is None:  # pragma: no cover - guarded by caller
            return False
        is_valid = hmac.compare_digest(supplied_code.strip(), configured_code)
        await self._delete_access_code_message(message)
        if not is_valid:
            await self.api.send_message(
                chat_id=message.chat.id,
                text="That access code is not valid. Please try again.",
            )
            return False

        await storage.grant(
            sender.id,
            source="passphrase",
            access_code_fingerprint=self._access_code_fingerprint(),
        )
        await storage.record_identity(self._identity_from_user(sender))
        await self._send_start_message(message.chat.id)
        return False

    async def _delete_access_code_message(self, message: Message) -> None:
        """Best-effort removal of an access code from the visible private chat."""
        try:
            await self.api.delete_message(message.chat.id, message.message_id)
        except TelegramApiError:
            logger.warning("Could not delete Telegram access-code message")

    def _identity_from_user(self, user: User) -> TelegramIdentity:
        """Build a bounded local-only display label from Telegram profile fields."""
        display_name = " ".join(
            part.strip()
            for part in (user.first_name, user.last_name or "")
            if part.strip()
        )[:128]
        return TelegramIdentity(
            user_id=user.id,
            display_name=display_name or "Telegram user",
            username=user.username.strip()[:64] if user.username else None,
        )

    async def _run_sequenced_turn(
        self,
        conversation_key: str,
        seq: int,
        turn: Coroutine[Any, Any, None],
        *,
        progress_chat_id: int,
        progress_thread_id: int | None,
        turn_kind: str = "text",
    ) -> None:
        """Run one conversation turn without concurrent session mutation."""
        existing_task = self._conversation_tasks.get(conversation_key)
        existing_seq = self._conversation_task_seqs.get(conversation_key, 0)
        existing_kind = self._conversation_task_kinds.get(conversation_key, "text")
        supersedes_existing = (
            existing_task is not None
            and not existing_task.done()
            and seq >= existing_seq
            # A later message must not discard a document before it is saved.
            and existing_kind not in {"settings", "document"}
            and not (turn_kind in {"media", "document"} and existing_kind == "media")
        )
        if supersedes_existing and existing_task is not None:
            logger.info(
                "Cancelling in-flight turn for conversation %s", conversation_key
            )
            existing_task.cancel()

        current_task = asyncio.current_task()
        if current_task is not None:
            self._conversation_tasks[conversation_key] = current_task
            self._conversation_task_seqs[conversation_key] = seq
            self._conversation_task_kinds[conversation_key] = turn_kind

        turn_lock = self._conversation_turn_locks.setdefault(
            conversation_key, asyncio.Lock()
        )

        try:
            # Wait for the superseded task to fully clean up before starting
            if supersedes_existing and existing_task is not None:
                await asyncio.wait([existing_task])

            async with turn_lock:
                await turn
        except asyncio.CancelledError:
            logger.info("Message turn superseded for conversation %s", conversation_key)
            raise
        finally:
            # A queued turn may be cancelled before the lock lets us await it.
            turn.close()
            if self._conversation_tasks.get(conversation_key) is current_task:
                self._conversation_tasks.pop(conversation_key, None)
                self._conversation_task_seqs.pop(conversation_key, None)
                self._conversation_task_kinds.pop(conversation_key, None)
            await clear_telegram_progress_for_conversation(
                progress_chat_id,
                progress_thread_id,
            )

    def _on_album_flushed(self, album: _BufferedAlbum) -> None:
        """Schedule processing of a completed album as a background task."""
        task = asyncio.create_task(self._process_flushed_album(album))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _process_flushed_album(self, album: _BufferedAlbum) -> None:
        """Enqueue flushed album as a conversation turn, respecting cancellation."""
        conversation_key = self._build_conversation_key(
            chat_id=str(album.chat_id),
            message_thread_id=album.message_thread_id,
        )
        try:
            await self._run_sequenced_turn(
                conversation_key,
                album.created_seq,
                self._handle_album_turn(album),
                progress_chat_id=album.chat_id,
                progress_thread_id=album.message_thread_id,
                turn_kind="document" if album.is_document_group else "media",
            )
        except asyncio.CancelledError:
            self._album_buffer.mark_retryable(album)
            raise
        except Exception:
            self._album_buffer.mark_retryable(album)
            raise
        else:
            self._album_buffer.mark_completed(album)
        finally:
            if album.future is not None and not album.future.done():
                album.future.set_result(None)

    async def _handle_album_turn(self, album: _BufferedAlbum) -> None:
        """Process the album in one ADK turn.

        Resolves ``album.future`` before returning on every exit path, so
        this method is safe to call directly and does not rely on a caller
        (``_process_flushed_album``) to resolve the future on its behalf.
        """
        try:
            messages = album.messages
            turn = self._wiki_message_turn(messages[0]) if messages else None
            if turn is not None:
                if self._album_sender_user_id(messages) != turn.owner:
                    turn = None
                elif any(_is_forwarded(message) for message in messages):
                    turn.message_id = None
            with wiki_turn(turn):
                if album.is_document_group:
                    await self._run_document_album_turn(album)
                else:
                    await self._run_album_turn(album)
        finally:
            if album.future is not None and not album.future.done():
                album.future.set_result(None)

    async def _run_album_turn(self, album: _BufferedAlbum) -> None:
        """Validate, download, and process a flushed album's photos."""
        chat_id = album.chat_id
        message_thread_id = album.message_thread_id
        messages = sorted(album.messages, key=lambda item: item.message_id)

        if len(messages) > _MAX_ALBUM_ITEMS:
            await self._send_photo_error(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                text=(
                    f"❌ The album contains too many photos "
                    f"({_MAX_ALBUM_ITEMS} maximum)."
                ),
            )
            return

        # Check total reported size before download
        total_reported_size = 0
        photo_items: list[tuple[str, str, int | None]] = []
        caption: str | None = None

        for msg in messages:
            if msg.caption and msg.caption.strip() and caption is None:
                caption = msg.caption.strip()
            if not msg.photo:
                await self._send_photo_error(
                    chat_id=chat_id,
                    message_thread_id=message_thread_id,
                    text="❌ Sorry, I failed to process the photo.",
                )
                return
            best_photo = max(msg.photo, key=lambda item: item.width * item.height)
            if best_photo.file_size is not None:
                if best_photo.file_size > _MAX_NATIVE_IMAGE_BYTES:
                    await self._send_photo_error(
                        chat_id=chat_id,
                        message_thread_id=message_thread_id,
                        text="❌ The photo is too large to process (10 MB maximum).",
                    )
                    return
                total_reported_size += best_photo.file_size
            photo_items.append(
                (best_photo.file_id, best_photo.file_unique_id, best_photo.file_size)
            )

        if total_reported_size > _MAX_ALBUM_BYTES:
            await self._send_photo_error(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                text="❌ The album is too large to process (20 MB maximum).",
            )
            return

        session_identity = self._build_session_identity(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
        )
        state = self._build_session_state(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
            conversation_key=session_identity.conversation_key,
            chat_type=album.chat_type,
            sender_user_id=self._album_sender_user_id(messages),
        )

        try:
            await self.api.send_chat_action(
                chat_id=chat_id,
                action="typing",
                message_thread_id=message_thread_id,
            )

            downloaded_images: list[bytes] = []
            total_downloaded_bytes = 0

            for file_id, _, _ in photo_items:
                image_bytes = await self._download_and_validate_photo(file_id)

                total_downloaded_bytes += len(image_bytes)
                if total_downloaded_bytes > _MAX_ALBUM_BYTES:
                    raise ValueError("Album total downloaded size exceeds limit")

                downloaded_images.append(image_bytes)

            sender_user_id = self._album_sender_user_id(messages)
            storage_results = await asyncio.gather(
                *(
                    self._shield_attachment_ingest(
                        state=state,
                        owner_id=(
                            str(sender_user_id) if sender_user_id is not None else None
                        ),
                        display_name=f"photo-{file_unique_id}.jpg",
                        media_kind="photo",
                        mime_type="image/jpeg",
                        telegram_file_unique_id=file_unique_id,
                        data=image_bytes,
                        materialize_in_sandbox=False,
                        timeout_seconds=_NATIVE_IMAGE_STORAGE_TIMEOUT_SECONDS,
                    )
                    for (_, file_unique_id, _), image_bytes in zip(
                        photo_items, downloaded_images, strict=True
                    )
                ),
                return_exceptions=True,
            )
            storage_warnings: list[str] = []
            for result in storage_results:
                if isinstance(result, BaseException):
                    logger.warning(
                        "Native album image storage failed (%s)",
                        type(result).__name__,
                    )
                    continue
                ingest, _, _ = result
                if ingest.warning and ingest.warning not in storage_warnings:
                    storage_warnings.append(ingest.warning)

            for warning in storage_warnings:
                await self._send_storage_warning_best_effort(
                    chat_id, message_thread_id, warning
                )

            prompt = caption if caption is not None else _DEFAULT_IMAGE_PROMPT
            instruction = (
                f"{prompt}\n\n"
                f"These are {len(downloaded_images)} separate images. "
                "Analyze each image independently and do not treat them as a collage."
            )

            parts: list[types.Part] = [types.Part.from_text(text=instruction)]
            for index, img_bytes in enumerate(downloaded_images, start=1):
                parts.append(
                    types.Part.from_text(
                        text=f"Image {index} of {len(downloaded_images)}:"
                    )
                )
                parts.append(
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
                )

            await self._run_turn_and_send_response(
                session_identity=session_identity,
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                state=state,
                message_text=instruction,
                user_parts=parts,
            )
        except Exception:
            logger.exception("Failed to handle Telegram photo album")
            await self._send_photo_error(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                text="❌ Sorry, I failed to process the photo.",
            )

    async def _run_document_album_turn(self, album: _BufferedAlbum) -> None:
        """Give ADK the caption and every available document in one turn."""
        from blacki.user_files.service import sanitize_display_name

        chat_id = album.chat_id
        thread_id = album.message_thread_id
        if len(album.messages) > _MAX_ALBUM_ITEMS:
            await self.api.send_message(
                chat_id=chat_id,
                message_thread_id=thread_id,
                text=f"❌ The file group exceeds the {_MAX_ALBUM_ITEMS}-file limit.",
            )
            return

        identity = self._build_session_identity(
            chat_id=str(chat_id), message_thread_id=thread_id
        )
        sender = self._album_sender_user_id(album.messages)
        owner_id = str(sender) if sender is not None else None
        state = self._build_session_state(
            chat_id=str(chat_id),
            message_thread_id=thread_id,
            conversation_key=identity.conversation_key,
            chat_type=album.chat_type,
            sender_user_id=sender,
        )
        available: list[str] = []
        unavailable: list[str] = []
        image_parts: list[types.Part] = []
        image_bytes_total = 0
        warnings: set[str] = set()
        documents = (
            (message, document)
            for message in album.messages
            if (document := message.document) is not None
        )
        for message, document in documents:
            name = sanitize_display_name(document.file_name or "document")
            try:
                if _is_image_document(document.mime_type):
                    if (document.file_size or 0) > _MAX_NATIVE_IMAGE_BYTES:
                        raise ValueError("Telegram image exceeds the 10 MB limit")
                    image, mime_type = await self._download_image_document(
                        document.file_id
                    )
                    if image_bytes_total + len(image) > _MAX_ALBUM_BYTES:
                        raise ValueError("Document group images exceed the 20 MB limit")
                    ingest, _, _ = await self._shield_attachment_ingest(
                        state=state,
                        owner_id=owner_id,
                        display_name=name,
                        media_kind="document",
                        mime_type=mime_type,
                        telegram_file_unique_id=document.file_unique_id,
                        data=image,
                        materialize_in_sandbox=False,
                        timeout_seconds=_NATIVE_IMAGE_STORAGE_TIMEOUT_SECONDS,
                    )
                    image_parts.extend(
                        (
                            types.Part.from_text(text=f"Image file: {name}"),
                            types.Part.from_bytes(data=image, mime_type=mime_type),
                        )
                    )
                    image_bytes_total += len(image)
                    available.append(f"- {name} (attached image)")
                else:
                    ingest, path, _ = await self._ingest_telegram_file(
                        state=state,
                        owner_id=owner_id,
                        file_id=document.file_id,
                        file_unique_id=document.file_unique_id,
                        file_name=name,
                        file_size=document.file_size,
                        mime_type=document.mime_type,
                        media_kind="document",
                        sandbox_message_id=message.message_id,
                    )
                    if path is not None:
                        available.append(f"- {name} (sandbox path: {path})")
                        logger.info(
                            "File %s saved to sandbox for chat %s", name, chat_id
                        )
                    elif ingest.stored_file is not None:
                        unavailable.append(f"- {name} was saved and can be restored.")
                    else:
                        unavailable.append(f"- {name} could not be processed.")
                if ingest.warning:
                    warnings.add(ingest.warning)
            except Exception as exc:
                logger.warning(
                    "Telegram group attachment failed (%s)", type(exc).__name__
                )
                unavailable.append(f"- {name} could not be processed.")

        for warning in sorted(warnings):
            await self._send_storage_warning_best_effort(chat_id, thread_id, warning)
        status = ""
        if unavailable:
            status = "\n".join(["Files I couldn't open", *unavailable])
            await self._send_storage_warning_best_effort(chat_id, thread_id, status)
        if not available:
            return

        lines = ["User uploaded these files:", *available]
        if status:
            lines.append(status)
        lines.extend(
            f"Caption provided by user: {message.caption.strip()}"
            for message in album.messages
            if message.caption and message.caption.strip()
        )
        prompt = "\n".join(lines)
        try:
            await self._run_turn_and_send_response(
                session_identity=identity,
                chat_id=chat_id,
                message_thread_id=thread_id,
                state=state,
                message_text=prompt,
                user_parts=(
                    [types.Part.from_text(text=prompt), *image_parts]
                    if image_parts
                    else None
                ),
            )
        except Exception as exc:
            logger.warning(
                "Telegram document group turn failed (%s)", type(exc).__name__
            )
            await self.api.send_message(
                chat_id=chat_id,
                message_thread_id=thread_id,
                text="❌ I received the files, but couldn't complete the request.",
            )

    @staticmethod
    def _album_sender_user_id(messages: Sequence[Message]) -> int | None:
        """Return one sender ID only when every album member agrees on it."""
        sender_ids = {
            message.from_user.id
            for message in messages
            if message.from_user is not None
        }
        return next(iter(sender_ids)) if len(sender_ids) == 1 else None

    async def _handle_update(self, update: Update) -> None:
        """Handle an incoming update."""
        if update.message is None:
            return

        message = update.message
        token = self._chat_type_context.set(message.chat.type)
        try:
            if message.text is None:
                with wiki_turn(self._wiki_message_turn(message)):
                    await self._route_non_text_message(message)
                return

            chat_id = message.chat.id
            message_thread_id = message.message_thread_id
            user_message = message.text

            if user_message.startswith("/"):
                await self._handle_command(message, user_message)
                return

            with wiki_turn(self._wiki_message_turn(message)):
                await self._handle_message(
                    chat_id=chat_id,
                    message_thread_id=message_thread_id,
                    user_message=user_message,
                    sender_user_id=message.from_user.id if message.from_user else None,
                )
        finally:
            self._chat_type_context.reset(token)

    def _wiki_message_turn(self, message: Message) -> WikiTurn | None:
        """Return wiki access for the owner's own private chat message.

        Forwarded messages still get a turn, without a message ref, so they
        can read and search the wiki but are never attributed to the owner's
        own message.
        """
        if (
            message.chat.type != ChatType.PRIVATE
            or not message.from_user
            or message.from_user.id != message.chat.id
        ):
            return None
        locator = self._build_session_identity(
            chat_id=str(message.chat.id), message_thread_id=message.message_thread_id
        )
        return self._private_wiki_turn(
            message.chat.id,
            locator,
            message_id=None if _is_forwarded(message) else message.message_id,
        )

    def _private_wiki_turn(
        self,
        chat_id: int,
        identity: TelegramSessionIdentity,
        *,
        message_id: int | None = None,
        synthetic: bool = False,
    ) -> WikiTurn | None:
        if self.wiki_store is None:
            return None
        return WikiTurn(
            self.wiki_store,
            self.runtime.wiki_history_path(),
            chat_id,
            identity.user_id,
            message_id=message_id,
            synthetic=synthetic,
        )

    async def _handle_memory_command(self, message: Message, command: str) -> None:
        turn = self._wiki_message_turn(message)
        if turn is None or _is_forwarded(message):
            return
        try:
            reply = await self._memory_reply(turn, command.split())
        except (OSError, sqlite3.Error):
            reply = "Memory storage is unavailable."
        await self.api.send_message(
            chat_id=message.chat.id,
            text=reply,
            message_thread_id=message.message_thread_id,
            parse_mode=None,
        )

    async def _memory_reply(self, turn: WikiTurn, args: list[str]) -> str:
        if len(args) == 2 and args[1] in {"on", "off"}:
            enabled = args[1] == "on"
            await asyncio.to_thread(turn.store.set_enabled, turn.owner, enabled)
            if enabled:
                return (
                    "Memory enabled. Blacki can search your private chats "
                    "and keep wiki pages."
                )
            return "Memory paused."
        if len(args) == 2 and args[1] == "list":
            pages = await asyncio.to_thread(turn.store.list_pages, turn.owner)
            return _page_list_text(pages) or "Your wiki is empty."
        return "Use /memory on, /memory off, or /memory list."

    async def _route_non_text_message(self, message: Message) -> None:
        """Route a non-text message to the appropriate handler."""
        chat_id = message.chat.id
        message_thread_id = message.message_thread_id
        sender_user_id = message.from_user.id if message.from_user else None

        if message.photo:
            photo = max(message.photo, key=lambda item: item.width * item.height)
            await self._handle_photo_upload(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                file_id=photo.file_id,
                file_unique_id=photo.file_unique_id,
                file_size=photo.file_size,
                caption=message.caption,
                sender_user_id=sender_user_id,
            )
            return

        if message.document:
            if _is_image_document(message.document.mime_type):
                await self._handle_image_document_upload(
                    chat_id=chat_id,
                    message_thread_id=message_thread_id,
                    file_id=message.document.file_id,
                    file_unique_id=message.document.file_unique_id,
                    file_name=message.document.file_name or "image",
                    file_size=message.document.file_size,
                    mime_type=message.document.mime_type,
                    caption=message.caption,
                    sender_user_id=sender_user_id,
                )
                return
            file_id = message.document.file_id
            file_unique_id = message.document.file_unique_id
            file_name = message.document.file_name or "document"
            file_size = message.document.file_size
            mime_type = message.document.mime_type
            media_kind = "document"
        elif message.audio:
            file_id = message.audio.file_id
            file_unique_id = message.audio.file_unique_id
            file_name = message.audio.file_name or "audio.mp3"
            file_size = message.audio.file_size
            mime_type = message.audio.mime_type
            media_kind = "audio"
        elif message.video:
            file_id = message.video.file_id
            file_unique_id = message.video.file_unique_id
            file_name = message.video.file_name or "video.mp4"
            file_size = message.video.file_size
            mime_type = message.video.mime_type
            media_kind = "video"
        elif message.voice:
            await self._handle_voice_upload(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                file_id=message.voice.file_id,
                file_size=message.voice.file_size,
                mime_type=message.voice.mime_type,
                caption=message.caption,
                sender_user_id=sender_user_id,
            )
            return
        else:
            logger.debug("Unsupported non-text message from chat %s", chat_id)
            return

        await self._handle_file_upload(
            chat_id=chat_id,
            message_thread_id=message_thread_id,
            file_id=file_id,
            file_unique_id=file_unique_id,
            file_name=file_name,
            file_size=file_size,
            mime_type=mime_type,
            media_kind=media_kind,
            caption=message.caption,
            sender_user_id=sender_user_id,
        )

    async def _handle_image_document_upload(
        self,
        *,
        chat_id: int,
        message_thread_id: int | None,
        file_id: str,
        file_unique_id: str,
        file_name: str,
        file_size: int | None,
        mime_type: str | None,
        caption: str | None,
        sender_user_id: int | None,
    ) -> None:
        """Send an image Telegram document to ADK as native image input."""
        await self._handle_native_image(
            chat_id=chat_id,
            message_thread_id=message_thread_id,
            file_id=file_id,
            file_size=file_size,
            caption=caption,
            file_unique_id=file_unique_id,
            sender_user_id=sender_user_id,
            file_name=file_name,
        )

    async def _handle_voice_upload(
        self,
        *,
        chat_id: int,
        message_thread_id: int | None,
        file_id: str,
        file_size: int | None,
        mime_type: str | None,
        caption: str | None,
        sender_user_id: int | None = None,
    ) -> None:
        """Transcribe a Telegram voice note and process it as a text turn."""
        if self._voice_transcriber is None:
            await self.api.send_message(
                chat_id=chat_id,
                text=(
                    "Voice transcription is not configured. Add "
                    "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN to Blacki's "
                    "environment."
                ),
                message_thread_id=message_thread_id,
            )
            return

        if file_size is not None and file_size > MAX_CLOUDFLARE_WHISPER_AUDIO_BYTES:
            await self.api.send_message(
                chat_id=chat_id,
                text="❌ Voice notes must be 8 MB or smaller to transcribe.",
                message_thread_id=message_thread_id,
            )
            return

        try:
            async with self._voice_transcription_semaphore:
                await self.api.send_chat_action(
                    chat_id=chat_id,
                    action="typing",
                    message_thread_id=message_thread_id,
                )
                file_info = await self.api.get_file(file_id)
                file_path_api = file_info.get("file_path")
                if not file_path_api:
                    raise ValueError("Failed to get voice file path from Telegram API")

                audio_bytes = await self.api.download_file(file_path_api)
                if not audio_bytes:
                    raise ValueError("Telegram returned an empty voice note")
                if len(audio_bytes) > MAX_CLOUDFLARE_WHISPER_AUDIO_BYTES:
                    raise ValueError("Telegram voice note exceeds the 8 MB limit")

                transcript = await self._voice_transcriber.transcribe(audio_bytes)
                del audio_bytes

            user_message = transcript
            if caption and caption.strip():
                user_message = f"{caption.strip()}\n\n{transcript}"

            await self._handle_message(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                user_message=user_message,
                sender_user_id=sender_user_id,
            )
        except CloudflareWhisperError as exc:
            logger.warning(
                "Failed to transcribe Telegram voice note (%s)",
                type(exc).__name__,
            )
            await self.api.send_message(
                chat_id=chat_id,
                text=(
                    "❌ Sorry, I couldn't transcribe that voice note. Please try again."
                ),
                message_thread_id=message_thread_id,
            )
        except Exception as exc:
            logger.warning(
                "Failed to handle Telegram voice note (%s)",
                type(exc).__name__,
            )
            await self.api.send_message(
                chat_id=chat_id,
                text="❌ Sorry, I failed to process the voice note.",
                message_thread_id=message_thread_id,
            )

    async def _handle_photo_upload(
        self,
        *,
        chat_id: int,
        message_thread_id: int | None,
        file_id: str,
        file_size: int | None,
        caption: str | None,
        file_unique_id: str | None = None,
        sender_user_id: int | None = None,
        chat_type: ChatType | None = None,
    ) -> None:
        """Download a Telegram photo and send it to ADK as native image input."""
        await self._handle_native_image(
            chat_id=chat_id,
            message_thread_id=message_thread_id,
            file_id=file_id,
            file_size=file_size,
            caption=caption,
            file_unique_id=file_unique_id,
            sender_user_id=sender_user_id,
            chat_type=chat_type,
        )

    async def _handle_native_image(
        self,
        *,
        chat_id: int,
        message_thread_id: int | None,
        file_id: str,
        file_size: int | None,
        caption: str | None,
        file_unique_id: str | None,
        sender_user_id: int | None,
        file_name: str | None = None,
        chat_type: ChatType | None = None,
    ) -> None:
        label = "image" if file_name is not None else "photo"
        if file_size is not None and file_size > _MAX_NATIVE_IMAGE_BYTES:
            await self._send_photo_error(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                text=f"❌ The {label} is too large to process (10 MB maximum).",
            )
            return

        session_identity = self._build_session_identity(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
        )
        state = self._build_session_state(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
            conversation_key=session_identity.conversation_key,
            chat_type=chat_type or self._chat_type_context.get(),
            sender_user_id=sender_user_id,
        )
        action = "upload_document" if file_name is not None else "typing"
        try:
            await self.api.send_chat_action(
                chat_id=chat_id, action=action, message_thread_id=message_thread_id
            )
            if file_name is None:
                media_kind = "photo"
                file_name = f"photo-{file_unique_id or file_id}.jpg"
                image_bytes = await self._download_and_validate_photo(file_id)
                mime_type = "image/jpeg"
            else:
                media_kind = "document"
                image_bytes, mime_type = await self._download_image_document(file_id)

            ingest, _, _ = await self._shield_attachment_ingest(
                state=state,
                owner_id=str(sender_user_id) if sender_user_id is not None else None,
                display_name=file_name,
                media_kind=media_kind,
                mime_type=mime_type,
                telegram_file_unique_id=file_unique_id,
                data=image_bytes,
                materialize_in_sandbox=False,
                timeout_seconds=_NATIVE_IMAGE_STORAGE_TIMEOUT_SECONDS,
            )
            if ingest.warning:
                await self._send_storage_warning_best_effort(
                    chat_id, message_thread_id, ingest.warning
                )

            prompt = (caption or "").strip() or _DEFAULT_IMAGE_PROMPT
            await self._run_turn_and_send_response(
                session_identity=session_identity,
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                state=state,
                message_text=prompt,
                user_parts=(
                    types.Part.from_text(text=prompt),
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                ),
            )
        except Exception:
            log_kind = "image document" if label == "image" else "photo"
            logger.exception("Failed to handle Telegram %s", log_kind)
            await self._send_photo_error(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                text=f"❌ Sorry, I failed to process the {label}.",
            )

    async def _download_image_document(self, file_id: str) -> tuple[bytes, str]:
        from blacki.tools.sandbox_images import inspect_image_bytes

        file_info = await self.api.get_file(file_id)
        file_path_api = file_info.get("file_path")
        if not file_path_api:
            raise ValueError("Telegram did not return an image file path")
        image_bytes = await self.api.download_file(file_path_api)
        if not image_bytes:
            raise ValueError("Telegram returned an empty image")
        if len(image_bytes) > _MAX_NATIVE_IMAGE_BYTES:
            raise ValueError("Telegram image exceeds the 10 MB limit")
        return image_bytes, inspect_image_bytes(image_bytes).mime_type

    async def _send_photo_error(
        self,
        *,
        chat_id: int,
        message_thread_id: int | None,
        text: str,
    ) -> None:
        """Send a plain-text photo processing error."""
        await self.api.send_message(
            chat_id=chat_id,
            text=text,
            message_thread_id=message_thread_id,
        )

    async def _shield_attachment_ingest(
        self,
        *,
        state: dict[str, str],
        owner_id: str | None,
        display_name: str,
        media_kind: str,
        mime_type: str | None,
        telegram_file_unique_id: str | None,
        data: bytes,
        materialize_in_sandbox: bool = True,
        timeout_seconds: float | None = None,
        sandbox_message_id: int | None = None,
    ) -> tuple[IngestResult, str | None, str | None]:
        """Run attachment ingest, optionally bounding native-image storage."""
        from blacki.user_files.service import IngestResult

        task = asyncio.create_task(
            self._store_and_materialize_attachment(
                state=state,
                owner_id=owner_id,
                display_name=display_name,
                media_kind=media_kind,
                mime_type=mime_type,
                telegram_file_unique_id=telegram_file_unique_id,
                data=data,
                materialize_in_sandbox=materialize_in_sandbox,
                sandbox_message_id=sandbox_message_id,
            )
        )
        self._background_tasks.add(task)

        def _consume_ingest_task(done_task: asyncio.Task[Any]) -> None:
            self._background_tasks.discard(done_task)
            if done_task.cancelled():
                return
            with contextlib.suppress(asyncio.CancelledError):
                done_task.exception()

        task.add_done_callback(_consume_ingest_task)
        try:
            if timeout_seconds is None:
                return await asyncio.shield(task)
            return await asyncio.wait_for(asyncio.shield(task), timeout=timeout_seconds)
        except TimeoutError:
            task.cancel()
            return (
                IngestResult(
                    None,
                    "temporary",
                    "R2 storage timed out; this attachment is available only "
                    "temporarily.",
                ),
                None,
                None,
            )
        except asyncio.CancelledError:
            task.cancel()
            raise
        except Exception:
            if timeout_seconds is None:
                raise
            logger.exception("Native image durable storage failed")
            return (
                IngestResult(
                    None,
                    "temporary",
                    "R2 storage failed; this attachment is available only temporarily.",
                ),
                None,
                None,
            )

    async def _send_storage_warning_best_effort(
        self, chat_id: int, message_thread_id: int | None, warning: str
    ) -> None:
        """Send a storage warning without blocking the native image turn."""
        try:
            await self._send_storage_warning(chat_id, message_thread_id, warning)
        except Exception as exc:
            logger.warning(
                "Failed to send Telegram storage warning (%s)", type(exc).__name__
            )

    async def _store_and_materialize_attachment(
        self,
        *,
        state: dict[str, str],
        owner_id: str | None,
        display_name: str,
        media_kind: str,
        mime_type: str | None,
        telegram_file_unique_id: str | None,
        data: bytes,
        materialize_in_sandbox: bool = True,
        sandbox_message_id: int | None = None,
    ) -> tuple[IngestResult, str | None, str | None]:
        """Persist an attachment when configured and create its sandbox copy."""
        from blacki.sandbox.manager import get_sandbox_manager
        from blacki.user_files import get_user_file_service, user_files_enabled
        from blacki.user_files.service import IngestResult, sanitize_display_name

        if user_files_enabled():
            try:
                ingest = await get_user_file_service().ingest(
                    owner_id=owner_id,
                    display_name=display_name,
                    media_kind=media_kind,
                    mime_type=mime_type,
                    telegram_file_unique_id=telegram_file_unique_id,
                    data=data,
                )
            except Exception:
                logger.exception("Durable file service initialization failed")
                ingest = IngestResult(
                    None,
                    "temporary",
                    "R2 storage is misconfigured; this attachment is available "
                    "only temporarily.",
                )
        else:
            ingest = IngestResult(None, "temporary")

        if not materialize_in_sandbox:
            return ingest, None, None

        manager = get_sandbox_manager()
        if not manager.config.enabled:
            return ingest, None, "Sandbox is disabled"
        result = await manager.get_or_create_sandbox(state)
        sandbox = result.get("sandbox")
        if sandbox is None:
            return ingest, None, str(result.get("error") or "Sandbox is unavailable")
        safe_name = sanitize_display_name(display_name)
        if sandbox_message_id is not None:
            safe_name = f"telegram-{sandbox_message_id}-{safe_name}"
        elif ingest.stored_file is not None:
            safe_name = f"{ingest.stored_file.object_id}-{safe_name}"
        sandbox_path = f"/workspace/uploads/{safe_name}"
        try:
            await sandbox.files.write_file(sandbox_path, data)
        except Exception as exc:
            logger.warning("Sandbox attachment write failed (%s)", type(exc).__name__)
            return ingest, None, "Sandbox could not save the attachment"
        return ingest, sandbox_path, None

    async def _send_storage_warning(
        self, chat_id: int, message_thread_id: int | None, warning: str
    ) -> None:
        """Send a plain-text warning without leaking attachment metadata."""
        await self.api.send_message(
            chat_id=chat_id,
            text=f"⚠️ {warning}",
            message_thread_id=message_thread_id,
        )

    async def _download_and_validate_photo(self, file_id: str) -> bytes:
        """Download a Telegram photo and validate its size and format."""
        from blacki.tools.sandbox_images import inspect_image_bytes

        file_info = await self.api.get_file(file_id)
        file_path_api = file_info.get("file_path")
        if not file_path_api:
            raise ValueError("Telegram did not return a photo file path")

        image_bytes = await self.api.download_file(file_path_api)
        if not image_bytes:
            raise ValueError("Telegram returned an empty photo")
        if len(image_bytes) > _MAX_NATIVE_IMAGE_BYTES:
            raise ValueError("Telegram photo exceeds the 10 MB limit")
        metadata = inspect_image_bytes(image_bytes)
        if metadata.format_name != "JPEG":
            raise ValueError("Telegram photo is not a JPEG image")
        return image_bytes

    async def _handle_command(self, message: Message, command: str) -> None:
        """Handle a command message."""
        chat_id = message.chat.id
        model_argument = _model_command_argument(command)

        if command.split(maxsplit=1)[0] == "/memory":
            await self._handle_memory_command(message, command)
        elif command == "/start":
            await self._send_start_message(chat_id)
        elif command == "/help":
            await self._send_help_message(chat_id)
        elif command == "/reset":
            await self._handle_reset(chat_id, message.message_thread_id)
        elif model_argument is not None:
            if model_argument:
                await self._settings_menu.set_model(
                    chat_id, message.message_thread_id, model_argument
                )
            else:
                await self._settings_menu.send_model_menu(
                    chat_id, message.message_thread_id
                )
        elif command == "/thinking":
            await self._settings_menu.send_thinking_menu(
                chat_id, message.message_thread_id
            )
        elif command == "/app":
            await self._send_miniapp_button(chat_id)
        elif command == "/connect_health":
            await self._connect_health(message)
        elif command == "/health_summary":
            await self._send_health_summary(message)
        elif command == "/health_refresh":
            await self._refresh_health(message)
        elif command == "/disconnect_health":
            await self._request_health_disconnect(message)
        elif command == "/connect_gmail":
            await self._connect_gmail(message)
        elif command == "/disconnect_gmail":
            await self._disconnect_gmail(message)

    async def _connect_health(self, message: Message) -> None:
        """Send a short-lived Google authorization link to a private chat."""
        if not await self._connector_command_ready(
            message, "Google Health", configured=self.google_health_service is not None
        ):
            return
        service = cast(GoogleHealthService, self.google_health_service)
        try:
            url = await service.begin_authorization(f"telegram-chat-{message.chat.id}")
            await self.api.send_message(
                chat_id=message.chat.id,
                text=(
                    "Blacki imports your readable Google Health history and stores "
                    "it privately on this server. This includes available activity, "
                    "health measurements, sleep, nutrition, profile, devices, ECG, "
                    "irregular rhythm, and exercise routes. Observed versions remain "
                    "until you disconnect or change the linked account. "
                    "If you grant both Google Health nutrition permissions, Blacki "
                    "will queue the meals already saved in this private chat once "
                    "for this Google account, then automatically export future meal "
                    "logs, edits, and deletions. The nutrition read permission "
                    "also lets Blacki verify records it created and import your "
                    "nutrition and hydration history. "
                    "Read-only summaries remain available without nutrition "
                    "permissions. Existing connections must reconnect to add them. "
                    "Blacki does not receive Apple ID credentials or raw Apple Health "
                    "records. Authorize only if you want these selected categories."
                ),
                message_thread_id=message.message_thread_id,
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(
                                text="Connect Google Health",
                                url=url,
                                callback_data=None,
                            )
                        ]
                    ]
                ),
                protect_content=True,
            )
        except (GoogleHealthOAuthError, ValueError):
            logger.exception("Failed to create Google Health authorization link")
            await self._send_protected_text(
                message,
                "Google Health is not available for this chat right now.",
            )

    async def _send_health_summary(self, message: Message) -> None:
        """Send the latest normalized health summary without provider access."""
        if not await self._connector_command_ready(
            message, "Google Health", configured=self.google_health_service is not None
        ):
            return
        service = cast(GoogleHealthService, self.google_health_service)
        try:
            summary = await service.summary(f"telegram-chat-{message.chat.id}")
            await self._send_protected_text(message, format_health_summary(summary))
        except GoogleHealthOAuthError:
            await self._send_protected_text(
                message,
                "Google Health summaries are available only in a private chat.",
            )
        except Exception:
            logger.exception("Failed to read Google Health summary")
            await self._send_protected_text(
                message,
                "I couldn't read your Google Health summary right now.",
            )

    async def _refresh_health(self, message: Message) -> None:
        """Fetch a bounded window of provider data and show the result."""
        if not await self._connector_command_ready(
            message, "Google Health", configured=self.google_health_service is not None
        ):
            return
        service = cast(GoogleHealthService, self.google_health_service)
        try:
            result = await service.refresh_user(f"telegram-chat-{message.chat.id}")
            if result.status == "success":
                summary = await service.summary(f"telegram-chat-{message.chat.id}")
                text = _append_google_health_sync_counts(
                    format_health_summary(summary), result
                )
            else:
                text = _format_health_sync_result(result)
            await self._send_protected_text(message, text)
        except GoogleHealthOAuthError:
            await self._send_protected_text(
                message,
                "Google Health refreshes are available only in a private chat.",
            )
        except Exception:
            logger.exception("Failed to refresh Google Health data")
            await self._send_protected_text(
                message,
                "I couldn't refresh your Google Health data right now.",
            )

    async def _request_health_disconnect(self, message: Message) -> None:
        """Ask for a final Telegram click before disconnecting health sync."""
        if not await self._connector_command_ready(
            message, "Google Health", configured=self.google_health_service is not None
        ):
            return
        await self.api.send_message(
            chat_id=message.chat.id,
            text=(
                "Disconnect Google Health and cancel future meal sync for this "
                "chat? Blacki will remove its stored health credentials and "
                "summaries, all imported records, and import progress, but keep local "
                "calorie logs. Blacki will not delete "
                "records already sent to Google Health; requests already submitted "
                "may still finish."
            ),
            message_thread_id=message.message_thread_id,
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="Disconnect and cancel sync",
                            callback_data="health:disconnect",
                        ),
                        InlineKeyboardButton(
                            text="Cancel",
                            callback_data="health:cancel",
                        ),
                    ]
                ]
            ),
            protect_content=True,
        )

    async def _connector_command_ready(
        self, message: Message, name: str, *, configured: bool
    ) -> bool:
        """Require a private chat and a configured connector before proceeding."""
        if message.chat.type != ChatType.PRIVATE:
            text = f"{name} is available only in a private Telegram chat."
        elif not configured:
            text = f"{name} is not configured on this Blacki server yet."
        else:
            return True
        await self._send_protected_text(message, text)
        return False

    async def _send_protected_text(self, message: Message, text: str) -> None:
        """Send a text reply with Telegram forwarding protection."""
        await self.api.send_message(
            chat_id=message.chat.id,
            text=text,
            message_thread_id=message.message_thread_id,
            protect_content=True,
        )

    async def _handle_health_callback(self, query: CallbackQuery) -> None:
        """Handle the explicit disconnect confirmation from a private chat."""
        if query.message is None:
            await self.api.answer_callback_query(query.id, text="Confirmation expired")
            return
        chat = query.message.chat
        if chat.type != ChatType.PRIVATE or query.from_user.id != chat.id:
            await self.api.answer_callback_query(query.id, text="Not authorized")
            return
        if self.google_health_service is None:
            await self.api.answer_callback_query(query.id, text="Not configured")
            return
        if query.data == "health:cancel":
            await self.api.answer_callback_query(query.id, text="Cancelled")
            return

        await self.api.answer_callback_query(query.id, text="Disconnecting…")
        try:
            deleted = await self.google_health_service.disconnect(
                f"telegram-chat-{chat.id}"
            )
            text = (
                "Google Health was disconnected. Pending meal sync was cancelled, "
                "local calorie logs remain, and Blacki did not delete records already "
                "sent to Google Health. Requests already submitted may still finish."
                if deleted
                else "Google Health was already disconnected."
            )
            await self._send_protected_text(query.message, text)
        except Exception:
            logger.exception("Failed to disconnect Google Health")
            await self._send_protected_text(
                query.message,
                "I couldn't finish disconnecting Google Health. Please try again.",
            )

    async def notify_health_connection(
        self, telegram_user_id: str, *, connected: bool
    ) -> None:
        """Notify the originating private chat after OAuth callback completion."""
        chat_id = telegram_chat_id_for_health_user(telegram_user_id)
        if chat_id is None:
            return
        text = (
            "Google Health is connected. Use /health_refresh for a fresh sync or "
            "/health_summary to read the latest stored records. If both nutrition "
            "permissions were granted, meals already saved in this private chat "
            "will be queued once for this Google account, and future private meal "
            "logs, edits, and deletions will sync automatically."
            if connected
            else (
                "Google Health authorization was cancelled. No credentials were stored."
            )
        )
        await self.api.send_message(
            chat_id=chat_id,
            text=text,
            protect_content=True,
        )

    async def _connect_gmail(self, message: Message) -> None:
        """Send a short-lived Google authorization link for Gmail to a private chat."""
        if not await self._connector_command_ready(
            message, "Gmail", configured=self.gmail_oauth_service is not None
        ):
            return

        from blacki.gmail import (
            GmailAlreadyConnectedError,
            GmailCredentialError,
        )

        service = cast(Any, self.gmail_oauth_service)
        try:
            auth_url = await service.begin_authorization(
                f"telegram-chat-{message.chat.id}"
            )
        except GmailAlreadyConnectedError:
            await self._send_protected_text(
                message,
                "Gmail is already connected for this private chat. Use "
                "/disconnect_gmail before connecting another account.",
            )
            return
        except GmailCredentialError:
            logger.exception("Failed to create Gmail authorization link")
            await self._send_protected_text(
                message,
                "Gmail is not available for this chat right now.",
            )
            return
        await self.api.send_message(
            chat_id=message.chat.id,
            text=(
                "Blacki uses Google's Gmail API to search messages, read threads, "
                "manage drafts and labels, and send only after your explicit "
                "confirmation. Retrieved email content passes through Blacki's "
                "configured LLM and conversation storage. Tap below to authorize "
                "the Gmail access requested by this connector:"
            ),
            message_thread_id=message.message_thread_id,
            protect_content=True,
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="🔗 Connect Gmail",
                            url=auth_url,
                            callback_data=None,
                        )
                    ]
                ]
            ),
        )

    async def _disconnect_gmail(self, message: Message) -> None:
        """Ask for inline confirmation before disconnecting Gmail."""
        if not await self._connector_command_ready(
            message, "Gmail", configured=self.gmail_oauth_service is not None
        ):
            return

        await self.api.send_message(
            chat_id=message.chat.id,
            text=(
                "Disconnect Gmail for this private chat? Blacki will request "
                "remote revocation and remove this chat's stored credential."
            ),
            message_thread_id=message.message_thread_id,
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="Disconnect Gmail",
                            callback_data="gmail:disconnect",
                        ),
                        InlineKeyboardButton(
                            text="Cancel",
                            callback_data="gmail:cancel",
                        ),
                    ]
                ]
            ),
            protect_content=True,
        )

    async def _handle_gmail_callback(self, query: CallbackQuery) -> None:
        """Handle Gmail disconnect confirmation from its owning private chat."""
        if query.message is None:
            await self.api.answer_callback_query(query.id, text="Confirmation expired")
            return
        chat = query.message.chat
        if chat.type != ChatType.PRIVATE or query.from_user.id != chat.id:
            await self.api.answer_callback_query(query.id, text="Not authorized")
            return
        if self.gmail_oauth_service is None:
            await self.api.answer_callback_query(query.id, text="Not configured")
            return
        if query.data == "gmail:cancel":
            await self.api.answer_callback_query(query.id, text="Cancelled")
            return

        await self.api.answer_callback_query(query.id, text="Disconnecting…")
        try:
            deleted = await self.gmail_oauth_service.disconnect(
                f"telegram-chat-{chat.id}"
            )
            if deleted:
                try:
                    from blacki.sandbox.manager import get_sandbox_manager

                    session_identity = self._build_session_identity(
                        chat_id=str(chat.id),
                        message_thread_id=query.message.message_thread_id,
                    )
                    session = await self.runtime.get_or_create_session(
                        locator=SessionLocator(
                            user_id=session_identity.user_id,
                            session_id_prefix=session_identity.session_id_prefix,
                        ),
                        state=self._build_session_state(
                            chat_id=str(chat.id),
                            message_thread_id=query.message.message_thread_id,
                            conversation_key=session_identity.conversation_key,
                            chat_type=ChatType.PRIVATE,
                            sender_user_id=query.from_user.id,
                        ),
                    )
                    await get_sandbox_manager().clear_gmail_artifacts(session.state)
                except Exception as exc:
                    logger.warning(
                        "Could not clear temporary Gmail artifacts (%s)",
                        type(exc).__name__,
                    )
            text = (
                "Gmail was disconnected. Blacki requested remote revocation and "
                "removed this chat's stored credential."
                if deleted
                else "Gmail was already disconnected."
            )
        except Exception:
            logger.exception("Failed to disconnect Gmail")
            text = "I couldn't finish disconnecting Gmail. Please try again."
        await self._send_protected_text(query.message, text)

    async def notify_gmail_connected(
        self,
        telegram_user_id: str | int,
        *,
        connected: bool = True,
    ) -> None:
        """Notify the originating private chat after OAuth callback completion."""
        from blacki.gmail import canonical_gmail_user_id, gmail_user_id_for_chat

        user_id: str | None
        if isinstance(telegram_user_id, int):
            user_id = gmail_user_id_for_chat(telegram_user_id)
        else:
            user_id = canonical_gmail_user_id(telegram_user_id)
        if user_id is None:
            return
        chat_id = int(user_id.removeprefix("telegram-chat-"))
        text = (
            "✅ Gmail is connected. Blacki can use the Gmail API to search "
            "messages, read threads, create drafts, and manage labels. Gmail "
            "content retrieved for a request passes through Blacki's configured "
            "LLM and conversation storage. Sending always requires your explicit "
            "confirmation. Use /disconnect_gmail to revoke access."
            if connected
            else "Gmail authorization was cancelled. No credentials were stored."
        )
        await self.api.send_message(
            chat_id=chat_id,
            text=text,
            protect_content=True,
        )

    async def _handle_callback_query(self, query: CallbackQuery) -> None:
        """Handle incoming callback query."""
        data = query.data or ""
        if data.startswith("health:"):
            await self._handle_health_callback(query)
            return
        if data.startswith("gmail:"):
            await self._handle_gmail_callback(query)
            return
        await self._settings_menu.handle_callback(query)

    async def _load_chat_profile(self, chat_id: int | str) -> InferenceProfile:
        """Load a profile snapshot, retaining the process fallback on errors."""
        try:
            profile = await load_inference_profile(
                get_preferences_storage(), str(chat_id)
            )
        except Exception:
            logger.exception("Failed to load inference profile for chat %s", chat_id)
            return inference_profile_from_environment()
        return (
            profile
            if isinstance(profile, InferenceProfile)
            else inference_profile_from_environment()
        )

    async def _send_start_message(self, chat_id: int) -> None:
        """Send the start/welcome message."""
        health_commands = ""
        if self.google_health_service is not None:
            health_commands = (
                "\n"
                "/connect_health - Connect Google Health and optional meal sync\n"
                "/health_summary - Show the latest health summary\n"
                "/health_refresh - Refresh health data\n"
                "/disconnect_health - Disconnect and cancel meal sync"
            )
        gmail_commands = (
            "\n"
            "/connect_gmail - Connect Gmail to search emails and prepare drafts\n"
            "/disconnect_gmail - Disconnect Gmail and remove credentials"
        )
        text = escape_markdown_plain(
            "👋 Hello! I'm blacki, your AI assistant.\n\n"
            "I run through the same ADK agent as the web interface, so our "
            "conversation history stays attached to this chat.\n\n"
            "Commands:\n"
            "/help - Show available commands\n"
            "/reset - Start a fresh conversation session\n"
            "/model <model-id> - Use an OpenAI model (e.g. gpt-6.1-terra)\n"
            "/model default - Restore the configured default\n"
            "/models - Show model and thinking settings\n"
            "/thinking - Choose supported reasoning effort"
            f"{gmail_commands}"
            f"{health_commands}"
        )
        try:
            await self.api.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN_V2,
            )
        except TelegramApiError:
            logger.exception("Failed to send start message")

    async def _send_help_message(self, chat_id: int) -> None:
        """Send the help message."""
        health_commands = ""
        if self.google_health_service is not None:
            health_commands = (
                "• /connect_health \\- Connect Google Health and optional meal sync\n"
                "• /health_summary \\- Show the latest health summary\n"
                "• /health_refresh \\- Refresh health data\n"
                "• /disconnect_health \\- Disconnect and cancel meal sync\n"
            )
        gmail_commands = (
            "• /connect_gmail \\- Connect Gmail to search emails and prepare drafts\n"
            "• /disconnect_gmail \\- Disconnect Gmail and remove credentials\n"
        )
        memory_commands = (
            "• /memory on, /memory off, /memory list \\- Control private wiki memory\n"
            if self.wiki_store is not None
            else ""
        )
        text = (
            "🤖 *blacki \\- AI Assistant*\n\n"
            "I'm powered by the same Google ADK runtime used by the HTTP app\\.\n\n"
            "*Commands:*\n"
            "• /start \\- Start a conversation\n"
            "• /help \\- Show this help message\n"
            "• /reset \\- Start a fresh conversation session\n"
            "• /model \\<model\\-id\\> \\- Use an OpenAI model "
            "\\(e\\.g\\. gpt\\-6\\.1\\-terra\\)\n"
            "• /model default \\- Restore the configured default\n"
            "• /models \\- Show model and thinking settings\n"
            "• /thinking \\- Choose supported reasoning effort\n"
            f"{memory_commands}"
            f"{gmail_commands}"
            f"{health_commands}\n"
            "*Features:*\n"
            "• Conversation history is tied to this chat\n"
            "• Topic threads can keep separate sessions\n"
            "• Ask me anything \\- questions, coding help, creative tasks"
        )
        try:
            await self.api.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN_V2,
            )
        except TelegramApiError:
            logger.exception("Failed to send help message")

    async def _handle_reset(self, chat_id: int, message_thread_id: int | None) -> None:
        """Handle /reset command."""
        session_identity = self._build_session_identity(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
        )

        try:
            state = self._build_session_state(
                chat_id=str(chat_id),
                message_thread_id=message_thread_id,
                conversation_key=session_identity.conversation_key,
            )
            await self.runtime.create_next_session(
                locator=SessionLocator(
                    user_id=session_identity.user_id,
                    session_id_prefix=session_identity.session_id_prefix,
                ),
                state=state,
            )
            text = "🔄 Session reset\\. Starting a fresh ADK conversation\\."
            await self.api.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN_V2,
            )
        except Exception:
            logger.exception("Failed to reset Telegram session for chat %s", chat_id)
            text = (
                "❌ Sorry, I couldn't reset the conversation right now\\. "
                "Please try again\\."
            )
            await self.api.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN_V2,
            )

    async def _handle_file_upload(
        self,
        chat_id: int,
        message_thread_id: int | None,
        file_id: str,
        file_name: str,
        caption: str | None,
        file_unique_id: str | None = None,
        file_size: int | None = None,
        mime_type: str | None = None,
        media_kind: str = "document",
        sender_user_id: int | None = None,
        chat_type: ChatType | None = None,
    ) -> None:
        """Handle incoming file uploads, save to sandbox, and message agent."""
        from blacki.sandbox.manager import get_sandbox_manager
        from blacki.user_files import user_files_enabled

        if not user_files_enabled() and not get_sandbox_manager().config.enabled:
            await self.api.send_message(
                chat_id=chat_id,
                text="❌ Sandbox is not enabled, so the file cannot be processed.",
                message_thread_id=message_thread_id,
            )
            return

        session_identity = self._build_session_identity(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
        )
        state = self._build_session_state(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
            conversation_key=session_identity.conversation_key,
            chat_type=chat_type or self._chat_type_context.get(),
            sender_user_id=sender_user_id,
        )

        try:
            await self.api.send_chat_action(
                chat_id=chat_id,
                action="upload_document",
                message_thread_id=message_thread_id,
            )

            ingest, sandbox_path, sandbox_error = await self._ingest_telegram_file(
                state=state,
                owner_id=str(sender_user_id) if sender_user_id is not None else None,
                file_id=file_id,
                file_unique_id=file_unique_id,
                file_name=file_name,
                file_size=file_size,
                mime_type=mime_type,
                media_kind=media_kind,
            )
            if ingest.warning:
                await self._send_storage_warning(
                    chat_id, message_thread_id, ingest.warning
                )
            if sandbox_path is None:
                if ingest.stored_file is not None:
                    await self.api.send_message(
                        chat_id=chat_id,
                        text=(
                            "✅ The attachment was saved in durable storage, but the "
                            "sandbox is unavailable. Ask me to restore it later."
                        ),
                        message_thread_id=message_thread_id,
                    )
                    return
                raise RuntimeError(sandbox_error or "Sandbox is unavailable")

            user_message = (
                f"User uploaded a file which has been saved to "
                f"the sandbox at {sandbox_path}"
            )
            if _looks_like_image_attachment(file_name, mime_type):
                user_message += (
                    "\nTo inspect this image visually, call sandbox_view_image "
                    f"with path {sandbox_path}."
                )
            if caption:
                user_message += f"\nCaption provided by user: {caption}"

            logger.info("File %s saved to sandbox for chat %s", file_name, chat_id)

            await self.api.send_chat_action(
                chat_id=chat_id,
                action="typing",
                message_thread_id=message_thread_id,
            )

            await self._run_turn_and_send_response(
                session_identity=session_identity,
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                state=state,
                message_text=user_message,
            )

        except Exception:
            logger.exception("Failed to handle file upload")
            await self.api.send_message(
                chat_id=chat_id,
                text="❌ Sorry, I failed to process the uploaded file\\.",
                message_thread_id=message_thread_id,
                parse_mode=ParseMode.MARKDOWN_V2,
            )

    async def _ingest_telegram_file(
        self,
        *,
        state: dict[str, str],
        owner_id: str | None,
        file_id: str,
        file_unique_id: str | None,
        file_name: str,
        file_size: int | None,
        mime_type: str | None,
        media_kind: str,
        sandbox_message_id: int | None = None,
    ) -> tuple[IngestResult, str | None, str | None]:
        """Download one attachment within Telegram's limit and ingest it."""
        if file_size is not None and file_size > _MAX_TELEGRAM_FILE_BYTES:
            raise ValueError("Telegram attachment exceeds the 20 MB limit")
        file_info = await self.api.get_file(file_id)
        file_path = file_info.get("file_path")
        if not file_path:
            raise ValueError("Telegram did not return an attachment file path")
        data = await self.api.download_file(file_path)
        if not data:
            raise ValueError("Telegram returned an empty attachment")
        if len(data) > _MAX_TELEGRAM_FILE_BYTES:
            raise ValueError("Telegram attachment exceeds the 20 MB limit")

        return await self._shield_attachment_ingest(
            state=state,
            owner_id=owner_id,
            display_name=file_name,
            media_kind=media_kind,
            mime_type=mime_type,
            telegram_file_unique_id=file_unique_id,
            data=data,
            sandbox_message_id=sandbox_message_id,
        )

    async def _run_user_turn_with_retry(
        self,
        *,
        session_identity: TelegramSessionIdentity,
        message_text: str,
        state: dict[str, str],
        inference_profile: InferenceProfile | None,
        user_parts: Sequence[types.Part] | None = None,
    ) -> str:
        """Run a Telegram turn with one safe empty-response retry."""
        retry_count = 0
        while True:
            try:
                return await self.runtime.run_user_turn(
                    locator=SessionLocator(
                        user_id=session_identity.user_id,
                        session_id_prefix=session_identity.session_id_prefix,
                    ),
                    message_text=message_text,
                    state=state,
                    user_parts=user_parts,
                    inference_profile=inference_profile,
                )
            except EmptyModelResponseError as error:
                model = error.model or (
                    inference_profile.model if inference_profile else None
                )
                model = model or "unknown"
                provider = error.provider or "unknown"
                invocation_id = error.invocation_id
                if (
                    retry_count >= _MAX_EMPTY_RESPONSE_RETRIES
                    or not error.retryable
                    or invocation_id is None
                ):
                    logger.warning(
                        "Empty model response recovery stopped: "
                        "model=%s provider=%s conversation_id=%s "
                        "invocation_id=%s retry_count=%d retryable=%s",
                        model,
                        provider,
                        session_identity.conversation_key,
                        invocation_id or "unknown",
                        retry_count,
                        error.retryable,
                    )
                    raise

                await self.runtime.rewind_empty_model_response(
                    locator=SessionLocator(
                        user_id=session_identity.user_id,
                        session_id_prefix=session_identity.session_id_prefix,
                    ),
                    invocation_id=invocation_id,
                )
                retry_count += 1
                logger.warning(
                    "Empty model response; retrying Telegram turn: "
                    "model=%s provider=%s conversation_id=%s "
                    "invocation_id=%s retry_count=%d",
                    model,
                    provider,
                    session_identity.conversation_key,
                    invocation_id,
                    retry_count,
                )

    async def _run_turn_and_send_response(
        self,
        *,
        session_identity: TelegramSessionIdentity,
        chat_id: int,
        message_thread_id: int | None,
        state: dict[str, str],
        message_text: str,
        user_parts: Sequence[types.Part] | None = None,
    ) -> None:
        """Load the chat profile, run a turn with retry, and send the response."""
        profile = await self._load_chat_profile(chat_id)
        private_conversation = (
            session_identity.user_id
            if state.get("telegram_chat_type") == ChatType.PRIVATE
            and state.get("temp:telegram_sender_user_id") == str(chat_id)
            else None
        )
        with reminder_turn(private_conversation):
            final_response = await self._run_user_turn_with_retry(
                session_identity=session_identity,
                message_text=message_text,
                state=state,
                user_parts=user_parts,
                inference_profile=profile,
            )
        await self._send_final_response(
            chat_id=chat_id,
            message_thread_id=message_thread_id,
            response_text=final_response,
        )

    async def _handle_message(
        self,
        chat_id: int,
        message_thread_id: int | None,
        user_message: str,
        sender_user_id: int | None = None,
        chat_type: ChatType | None = None,
    ) -> None:
        """Handle a regular text message with typing + final response."""
        session_identity = self._build_session_identity(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
        )

        logger.info("Received message from chat %s", chat_id)

        try:
            await self.api.send_chat_action(
                chat_id=chat_id,
                action="typing",
                message_thread_id=message_thread_id,
            )

            state = self._build_session_state(
                chat_id=str(chat_id),
                message_thread_id=message_thread_id,
                conversation_key=session_identity.conversation_key,
                chat_type=chat_type or self._chat_type_context.get(),
                sender_user_id=sender_user_id,
            )
            await self._run_turn_and_send_response(
                session_identity=session_identity,
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                state=state,
                message_text=user_message,
            )

            logger.info("Sent ADK response to chat %s", chat_id)
        except EmptyModelResponseError:
            logger.exception("Empty model response after retry for chat %s", chat_id)
            text = (
                "❌ The model returned an empty response\\. "
                "Please try sending your message again\\."
            )
            await self.api.send_message(
                chat_id=chat_id,
                text=text,
                message_thread_id=message_thread_id,
                parse_mode=ParseMode.MARKDOWN_V2,
            )
        except Exception:
            logger.exception("Error processing message for chat %s", chat_id)
            text = (
                "❌ Sorry, I encountered an error processing your message\\. "
                "Please try again\\."
            )
            await self.api.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN_V2,
            )

    async def handle_scheduled_reminder(self, reminder: Reminder) -> None:
        """Handle an incoming scheduled reminder."""
        match = _TELEGRAM_USER_ID_PATTERN.match(reminder.user_id)
        if not match:
            logger.error("Could not extract chat_id from user_id: %s", reminder.user_id)
            return

        chat_id_str = match.group(1)
        chat_id = int(chat_id_str)
        message_thread_id = int(match.group(2)) if match.group(2) else None

        session_identity = self._build_session_identity(
            chat_id=chat_id_str,
            message_thread_id=message_thread_id,
        )

        logger.info("Handling scheduled reminder %s for chat %s", reminder.id, chat_id)

        try:
            turn_lock = self._conversation_turn_locks.setdefault(
                session_identity.conversation_key, asyncio.Lock()
            )
            async with turn_lock:
                if chat_id <= 0 or await self._private_reminder_authorized(
                    reminder, chat_id, session_identity
                ):
                    await self._run_reminder_turn(
                        reminder, chat_id, message_thread_id, session_identity
                    )
                    return
        except Exception:
            logger.exception(
                "Error processing scheduled reminder %s for chat %s",
                reminder.id,
                chat_id,
            )
        await self.api.send_message(
            chat_id=chat_id,
            text=format_for_telegram(f"⏰ *Reminder*\n\n{reminder.message}"),
            parse_mode=ParseMode.MARKDOWN_V2,
            message_thread_id=message_thread_id,
        )

    async def _private_reminder_authorized(
        self, reminder: Reminder, chat_id: int, identity: TelegramSessionIdentity
    ) -> bool:
        if not await self.miniapp_user_authorized(chat_id):
            return False
        if reminder.private_telegram is not None:
            return reminder.private_telegram
        return (
            reminder.id is not None
            and await self.runtime.has_private_reminder_receipt(
                user_id=identity.user_id,
                reminder_id=reminder.id,
                message=reminder.message,
            )
        )

    async def _run_reminder_turn(
        self,
        reminder: Reminder,
        chat_id: int,
        message_thread_id: int | None,
        identity: TelegramSessionIdentity,
    ) -> None:
        await self.api.send_chat_action(
            chat_id=chat_id, action="typing", message_thread_id=message_thread_id
        )
        private = chat_id > 0
        state = self._build_session_state(
            chat_id=str(chat_id),
            message_thread_id=message_thread_id,
            conversation_key=identity.conversation_key,
            chat_type=ChatType.PRIVATE if private else None,
            sender_user_id=chat_id if private else None,
        )
        turn = (
            self._private_wiki_turn(chat_id, identity, synthetic=True)
            if private
            else None
        )
        with wiki_turn(turn):
            try:
                await self._run_turn_and_send_response(
                    session_identity=identity,
                    chat_id=chat_id,
                    message_thread_id=message_thread_id,
                    state=state,
                    message_text=f"[Scheduled Event] {reminder.message}",
                )
            finally:
                await clear_telegram_progress_for_conversation(
                    chat_id, message_thread_id
                )

    async def _send_final_response(
        self,
        *,
        chat_id: int,
        message_thread_id: int | None,
        response_text: str,
    ) -> None:
        """Send the final assistant response, splitting long messages if needed."""
        formatted_response = format_for_telegram(response_text)
        message_chunks = split_long_message(formatted_response)

        if not message_chunks:
            message_chunks = ["I apologize, but I couldn't generate a response\\."]

        for message_chunk in message_chunks:
            try:
                await self.api.send_message(
                    chat_id=chat_id,
                    text=message_chunk,
                    parse_mode=ParseMode.MARKDOWN_V2,
                    message_thread_id=message_thread_id,
                )
            except TelegramApiError as error:
                error_text = str(error).casefold()
                parse_failure = error.error_code == 400 and (
                    "can't parse entities" in error_text
                    or "can't find end of" in error_text
                )
                if not parse_failure:
                    raise

                logger.warning(
                    "Telegram rejected MarkdownV2 entities; retrying as plain text"
                )
                await self.api.send_message(
                    chat_id=chat_id,
                    text=message_chunk,
                    parse_mode=None,
                    message_thread_id=message_thread_id,
                )

    def _build_session_identity(
        self,
        *,
        chat_id: str,
        message_thread_id: int | None,
    ) -> TelegramSessionIdentity:
        """Build the stable ADK identity for a Telegram chat or topic thread."""
        conversation_key = self._build_conversation_key(
            chat_id=chat_id,
            message_thread_id=message_thread_id,
        )
        stable_identity = f"telegram-{conversation_key}"
        return TelegramSessionIdentity(
            conversation_key=conversation_key,
            user_id=stable_identity,
            session_id_prefix=stable_identity,
        )

    def _build_conversation_key(
        self,
        *,
        chat_id: str,
        message_thread_id: int | None,
    ) -> str:
        """Build a stable Telegram conversation key."""
        if message_thread_id is None:
            return f"chat-{chat_id}"

        return f"chat-{chat_id}-thread-{message_thread_id}"

    def _build_session_state(
        self,
        *,
        chat_id: str,
        message_thread_id: int | None,
        conversation_key: str,
        chat_type: ChatType | None = None,
        sender_user_id: int | None = None,
    ) -> dict[str, str]:
        """Build explicit session state for ADK callbacks and observability."""
        session_state: dict[str, str] = {
            "user_id": f"telegram-{conversation_key}",
            "telegram_chat_id": chat_id,
            "telegram_conversation_key": conversation_key,
        }
        if message_thread_id is not None:
            session_state["telegram_thread_id"] = str(message_thread_id)
        if chat_type is not None:
            session_state["telegram_chat_type"] = chat_type.value
        if sender_user_id is not None:
            session_state["temp:telegram_sender_user_id"] = str(sender_user_id)
        return session_state


def create_telegram_bot(
    config: TelegramConfig,
    runtime: AdkRuntime,
    google_health_service: GoogleHealthService | None = None,
    gmail_oauth_service: GmailOAuthService | None = None,
) -> TelegramBot | None:
    """Create a Telegram bot instance if configured."""
    if not config.is_configured():
        logger.info("Telegram bot not configured, skipping initialization")
        return None

    return TelegramBot(
        config,
        runtime,
        google_health_service,
        gmail_oauth_service=gmail_oauth_service,
    )
