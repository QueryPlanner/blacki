# mypy: ignore-errors
"""Unit tests for the standalone Telegram album-buffering mechanics."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from blacki.surfaces.telegram.album_buffer import AlbumBuffer, _BufferedAlbum
from blacki.surfaces.telegram.types import ChatType, Message


@pytest.fixture
def on_flush() -> MagicMock:
    return MagicMock()


@pytest.fixture
def buffer(on_flush: MagicMock) -> AlbumBuffer:
    return AlbumBuffer(on_flush=on_flush)


def _album_message(message_id: int, group_id: str = "ordered") -> Message:
    return Message.model_validate(
        {
            "message_id": message_id,
            "date": "2024-01-01T00:00:00Z",
            "chat": {"id": 123, "type": "private"},
            "media_group_id": group_id,
            "photo": [
                {
                    "file_id": f"photo-{message_id}",
                    "file_unique_id": f"unique-{message_id}",
                    "width": 10,
                    "height": 10,
                }
            ],
        }
    )


def _buffered(group_id: str, **kwargs: object) -> _BufferedAlbum:
    return _BufferedAlbum(
        chat_id=123,
        message_thread_id=None,
        media_group_id=group_id,
        chat_type=ChatType.PRIVATE,
        messages=kwargs.pop("messages", []),
        **kwargs,
    )


async def test_buffer_sorts_and_deduplicates_updates(
    buffer: AlbumBuffer, on_flush: MagicMock
) -> None:
    messages = [_album_message(30), _album_message(10), _album_message(30)]
    tasks = [
        asyncio.create_task(buffer.add_message(message, seq))
        for seq, message in enumerate(messages, start=1)
    ]
    await asyncio.sleep(0)

    album = buffer._buffers[(123, None, "ordered")]
    assert [m.message_id for m in album.messages] == [10, 30]

    buffer._flush(album)
    assert album.future is not None
    album.future.set_result(None)
    await asyncio.gather(*tasks)
    assert on_flush.call_count == 1
    flushed = on_flush.call_args.args[0]
    assert [m.message_id for m in flushed.messages] == [10, 30]
    buffer.mark_completed(flushed)

    await buffer.add_message(_album_message(10), 4)
    assert on_flush.call_count == 1

    late_task = asyncio.create_task(buffer.add_message(_album_message(20), 5))
    await asyncio.sleep(0)
    late_album = buffer._buffers[(123, None, "ordered")]
    buffer._flush(late_album)
    assert late_album.future is not None
    late_album.future.set_result(None)
    await late_task
    assert on_flush.call_count == 2


async def test_flushed_album_can_be_retried_after_cancellation(
    buffer: AlbumBuffer, on_flush: MagicMock
) -> None:
    task = asyncio.create_task(buffer.add_message(_album_message(1, "retry"), 1))
    await asyncio.sleep(0)
    album = buffer._buffers[(123, None, "retry")]
    buffer._flush(album)
    await buffer.add_message(_album_message(1, "retry"), 2)
    assert on_flush.call_count == 1
    buffer.mark_retryable(album)
    assert album.future is not None
    album.future.set_result(None)
    await task

    retry_task = asyncio.create_task(buffer.add_message(_album_message(1, "retry"), 2))
    await asyncio.sleep(0)
    retry_album = buffer._buffers[(123, None, "retry")]
    assert retry_album is not album
    buffer._flush(retry_album)
    assert retry_album.future is not None
    retry_album.future.set_result(None)
    await retry_task
    assert on_flush.call_count == 2


async def test_cleanup_and_add_message_null_handle_branches(
    buffer: AlbumBuffer,
) -> None:
    done_future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    done_future.set_result(None)
    for gid, fut in (("clean-1", done_future), ("clean-2", None)):
        album = _buffered(gid, future=fut)
        buffer._buffers[(123, None, gid)] = album
        buffer.cleanup(album)
        assert (123, None, gid) not in buffer._buffers

    msg = _album_message(1, "branch-buf")
    album = _buffered("branch-buf", debounce_handle=None, future=None)
    buffer._buffers[(123, None, "branch-buf")] = album
    await buffer.add_message(msg, 1)
    assert len(album.messages) == 1
    assert album.debounce_handle is not None
    album.debounce_handle.cancel()
    await buffer.add_message(msg, 2)
    assert len(album.messages) == 1


async def test_add_message_cleans_up_on_watchdog_schedule_failure(
    buffer: AlbumBuffer,
) -> None:
    def _fail(coro):
        coro.close()
        raise RuntimeError("event loop is shutting down")

    with (
        patch(
            "blacki.surfaces.telegram.album_buffer.asyncio.create_task",
            side_effect=_fail,
        ),
        pytest.raises(RuntimeError, match="event loop is shutting down"),
    ):
        await buffer.add_message(_album_message(1, "schedule-fail"), 1)
    assert (123, None, "schedule-fail") not in buffer._buffers


async def test_max_wait_and_flush_branches(
    buffer: AlbumBuffer, on_flush: MagicMock
) -> None:
    album = _buffered("max-wait-flush")
    buffer._buffers[(123, None, "max-wait-flush")] = album
    with patch("blacki.surfaces.telegram.album_buffer._ALBUM_MAX_WAIT_SECONDS", 0.01):
        await buffer._max_wait(album)
    assert album.processed is True
    assert (123, None, "max-wait-flush") not in buffer._buffers

    buffer._flush(_buffered("flushed-already", processed=True))
    none_handles = _buffered("none-handles")
    buffer._flush(none_handles)
    assert none_handles.processed is True

    with patch("blacki.surfaces.telegram.album_buffer._MAX_COMPLETED_ALBUMS", 1):
        for group_id in ("evict-1", "evict-2"):
            item = _buffered(group_id, messages=[_album_message(1, group_id)])
            buffer._buffers[(123, None, group_id)] = item
            buffer._flush(item)
            buffer.mark_completed(item)
        assert list(buffer._completed_message_ids) == [(123, None, "evict-2")]

    on_flush.reset_mock()
    race = _buffered("race")
    buffer._buffers[(123, None, "race")] = race
    buffer._on_debounce_expired(race)
    buffer._flush(race)
    assert on_flush.call_count == 1
