"""Buffering for Telegram media-group (photo album) messages."""

import asyncio
import contextlib
import logging
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from .types import ChatType, Message

logger = logging.getLogger(__name__)

_ALBUM_DEBOUNCE_SECONDS = 1.0
_ALBUM_MAX_WAIT_SECONDS = 15.0
_MAX_COMPLETED_ALBUMS = 256

_AlbumKey = tuple[int, int | None, str]


@dataclass(slots=True)
class _BufferedAlbum:
    """In-memory buffer for a Telegram media group (photo album)."""

    chat_id: int
    message_thread_id: int | None
    media_group_id: str
    chat_type: ChatType | None
    messages: list[Message]
    debounce_handle: asyncio.TimerHandle | None = None
    max_wait_task: asyncio.Task[None] | None = None
    future: asyncio.Future[None] | None = None
    processed: bool = False
    created_seq: int = 0


def _album_key(album: _BufferedAlbum) -> _AlbumKey:
    return (album.chat_id, album.message_thread_id, album.media_group_id)


class AlbumBuffer:
    """Buffers album messages and flushes complete albums via a callback."""

    def __init__(self, on_flush: Callable[[_BufferedAlbum], None]) -> None:
        self._on_flush = on_flush
        self._buffers: dict[_AlbumKey, _BufferedAlbum] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._inflight_message_ids: dict[_AlbumKey, set[int]] = {}
        self._completed_message_ids: OrderedDict[_AlbumKey, set[int]] = OrderedDict()

    def get_active(
        self, chat_id: int, message_thread_id: int | None
    ) -> list[_BufferedAlbum]:
        """Return active (not yet flushed) album buffers for a conversation."""
        return [
            album
            for (cid, tid, _), album in self._buffers.items()
            if cid == chat_id and tid == message_thread_id and not album.processed
        ]

    async def add_message(self, message: Message, seq: int) -> None:
        """Buffer an incoming album message until its album is flushed."""
        chat_id = message.chat.id
        message_thread_id = message.message_thread_id
        media_group_id = cast(str, message.media_group_id)
        key: _AlbumKey = (chat_id, message_thread_id, media_group_id)

        album = self._buffers.get(key)
        if album is None:
            if message.message_id in self._inflight_message_ids.get(key, ()):
                return
            completed_ids = self._completed_message_ids.get(key)
            if completed_ids is not None:
                if message.message_id in completed_ids:
                    return
                self._completed_message_ids.move_to_end(key)

            loop = asyncio.get_running_loop()
            album = _BufferedAlbum(
                chat_id=chat_id,
                message_thread_id=message_thread_id,
                media_group_id=media_group_id,
                chat_type=message.chat.type,
                messages=[message],
                future=loop.create_future(),
                created_seq=seq,
            )
            self._buffers[key] = album
            try:
                max_wait_task = asyncio.create_task(self._max_wait(album))
            except Exception:
                self._buffers.pop(key, None)
                raise
            self._background_tasks.add(max_wait_task)
            max_wait_task.add_done_callback(self._background_tasks.discard)
            album.max_wait_task = max_wait_task
        else:
            if any(item.message_id == message.message_id for item in album.messages):
                if album.future is not None:
                    await asyncio.shield(album.future)
                return
            album.messages.append(message)
            if album.debounce_handle is not None:
                album.debounce_handle.cancel()

        album.messages.sort(key=lambda item: item.message_id)
        loop = asyncio.get_running_loop()
        album.debounce_handle = loop.call_later(
            _ALBUM_DEBOUNCE_SECONDS, self._on_debounce_expired, album
        )
        if album.future is not None:
            await asyncio.shield(album.future)

    async def _max_wait(self, album: _BufferedAlbum) -> None:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(_ALBUM_MAX_WAIT_SECONDS)
            self._flush(album)

    def _on_debounce_expired(self, album: _BufferedAlbum) -> None:
        self._flush(album)

    def _flush(self, album: _BufferedAlbum) -> None:
        """Mark an album processed, release it, and flush synchronously."""
        if album.processed:
            return
        album.processed = True
        key = self._release(album)
        if message_ids := {message.message_id for message in album.messages}:
            self._inflight_message_ids[key] = message_ids
        self._on_flush(album)

    def _release(self, album: _BufferedAlbum) -> _AlbumKey:
        key = _album_key(album)
        self._buffers.pop(key, None)
        if album.debounce_handle is not None:
            album.debounce_handle.cancel()
            album.debounce_handle = None
        if album.max_wait_task is not None:
            album.max_wait_task.cancel()
            album.max_wait_task = None
        return key

    def mark_completed(self, album: _BufferedAlbum) -> None:
        """Suppress retries after the flushed album finishes successfully."""
        key = _album_key(album)
        message_ids = self._inflight_message_ids.pop(key, None)
        if not message_ids:
            return
        self._completed_message_ids[key] = message_ids
        self._completed_message_ids.move_to_end(key)
        while len(self._completed_message_ids) > _MAX_COMPLETED_ALBUMS:
            self._completed_message_ids.popitem(last=False)

    def mark_retryable(self, album: _BufferedAlbum) -> None:
        """Allow a retry after a flushed album is cancelled or fails."""
        self._inflight_message_ids.pop(_album_key(album), None)

    def cleanup(self, album: _BufferedAlbum) -> None:
        """Cancel timers and tasks and release a buffered album."""
        self._release(album)
        if album.future is not None and not album.future.done():
            album.future.cancel()

    async def shutdown(self) -> None:
        """Cancel and release all currently buffered albums and their tasks."""
        for album in list(self._buffers.values()):
            self.cleanup(album)
        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*self._background_tasks, return_exceptions=True)
