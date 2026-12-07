"""Tests for OpenSandbox tools module."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opensandbox.exceptions import SandboxException

from blacki.features.sandbox.config import sandbox_enabled
from blacki.features.sandbox.tools import (
    _format_command_output,
    _is_image_file,
    sandbox_list_files,
    sandbox_read_file,
    sandbox_run_command,
    sandbox_send_file_to_user,
    sandbox_write_file,
)


def _ctx(state: dict[str, Any] | None = None) -> MagicMock:
    ctx = MagicMock()
    ctx.state = {} if state is None else dict(state)
    return ctx


def _make_execution(
    *,
    stdout: tuple[str, ...] = (),
    stderr: tuple[str, ...] = (),
    error: tuple[str, str] | None = None,
) -> MagicMock:
    execution = MagicMock()
    execution.logs.stdout = [MagicMock(text=t) for t in stdout]
    execution.logs.stderr = [MagicMock(text=t) for t in stderr]
    if error is None:
        execution.error = None
    else:
        execution.error = MagicMock()
        execution.error.name, execution.error.value = error
    return execution


@contextmanager
def _patch_sandbox(sandbox: Any = None, *, error: str | None = None) -> Any:
    manager = MagicMock()
    manager.get_or_create_sandbox = AsyncMock(
        return_value={"sandbox": sandbox, "error": error}
    )
    with patch(
        "blacki.features.sandbox.tools.get_sandbox_manager", return_value=manager
    ):
        yield sandbox


@contextmanager
def _patch_telegram_send(sandbox: Any) -> Any:
    mock_api = MagicMock()
    mock_api.send_photo = AsyncMock()
    mock_api.send_document = AsyncMock()
    with (
        _patch_sandbox(sandbox),
        patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "test-token"}),
        patch("blacki.surfaces.telegram.api.TelegramApiClient") as mock_api_cls,
    ):
        mock_api_cls.return_value.__aenter__ = AsyncMock(return_value=mock_api)
        mock_api_cls.return_value.__aexit__ = AsyncMock()
        yield mock_api


@pytest.mark.parametrize(
    ("stdout", "stderr", "error", "expected_substrings"),
    [
        (
            ("Hello", "World"),
            (),
            None,
            ["Hello\nWorld"],
        ),
        (("Output",), ("Warning",), None, ["Output\n[stderr]\nWarning"]),
        (
            ("Output",),
            (),
            ("RuntimeError", "Something went wrong"),
            ["Output", "[error]", "RuntimeError"],
        ),
        ((), (), None, ["(no output)"]),
    ],
)
def test_format_command_output(
    stdout: tuple[str, ...],
    stderr: tuple[str, ...],
    error: tuple[str, str] | None,
    expected_substrings: list[str],
) -> None:
    result = _format_command_output(
        _make_execution(stdout=stdout, stderr=stderr, error=error)
    )
    for expected in expected_substrings:
        assert expected in result


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("test.png", True),
        ("image.PNG", True),
        ("/path/to/file.png", True),
        ("photo.jpg", True),
        ("image.jpeg", True),
        ("picture.JPG", True),
        ("photo.JPEG", True),
        ("animation.gif", True),
        ("funny.GIF", True),
        ("modern.webp", True),
        ("image.WEBP", True),
        ("document.pdf", False),
        ("data.txt", False),
        ("archive.zip", False),
        ("script.py", False),
        ("README", False),
        ("", False),
    ],
)
def test_is_image_file(filename: str, expected: bool) -> None:
    assert _is_image_file(filename) is expected


@pytest.mark.parametrize("enabled", [True, False])
def test_sandbox_enabled(enabled: bool) -> None:
    with patch(
        "blacki.features.sandbox.config.load_sandbox_config",
        return_value=MagicMock(enabled=enabled),
    ):
        assert sandbox_enabled() is enabled


@pytest.mark.parametrize(
    "call",
    [
        lambda ctx: sandbox_run_command("ls", ctx),
        lambda ctx: sandbox_write_file("/tmp/test.txt", "Hello", ctx),
        lambda ctx: sandbox_read_file("/tmp/test.txt", ctx),
        lambda ctx: sandbox_list_files("/workspace", "*.py", ctx),
        lambda ctx: sandbox_send_file_to_user("/tmp/test.txt", ctx),
    ],
)
async def test_tools_return_error_when_sandbox_disabled(
    call: Callable[[MagicMock], Any],
) -> None:
    with _patch_sandbox(None, error="Sandbox tools are disabled"):
        result = await call(_ctx())
    assert result["status"] == "error"
    assert "disabled" in result["error"].lower()


@pytest.mark.parametrize(
    ("exc", "expected_prefix"),
    [
        (SandboxException("boom"), "Sandbox error"),
        (RuntimeError("Unexpected"), "Unexpected error"),
    ],
)
async def test_run_command_exceptions(exc: Exception, expected_prefix: str) -> None:
    sandbox = MagicMock()
    sandbox.commands.run = AsyncMock(side_effect=exc)
    with _patch_sandbox(sandbox):
        result = await sandbox_run_command("ls", _ctx())
    assert result["status"] == "error"
    assert expected_prefix in result["error"]


async def test_run_command_success_and_exit_error() -> None:
    sandbox = MagicMock()
    sandbox.commands.run = AsyncMock(
        return_value=_make_execution(stdout=("file1.txt\nfile2.txt",))
    )
    with _patch_sandbox(sandbox):
        result = await sandbox_run_command("ls", _ctx())
    assert result["status"] == "success"
    assert "file1.txt" in result["output"]

    sandbox.commands.run = AsyncMock(
        return_value=_make_execution(
            stderr=("Command not found",), error=("ExitError", "127")
        )
    )
    with _patch_sandbox(sandbox):
        result = await sandbox_run_command("invalidcmd", _ctx())
    assert result["status"] == "error"
    assert "Command failed" in result["error"]


@pytest.mark.parametrize(
    ("tool_fn", "args", "attr", "sandbox_prefix", "state"),
    [
        (
            sandbox_write_file,
            ("/tmp/test.txt", "Hello"),
            "write_file",
            "Failed to write file",
            {},
        ),
        (sandbox_read_file, ("/tmp/test.txt",), "read_file", "Failed to read file", {}),
        (
            sandbox_list_files,
            ("/workspace", "*.py"),
            "search",
            "Failed to list files",
            {},
        ),
        (
            sandbox_send_file_to_user,
            ("/tmp/test.txt",),
            "read_bytes",
            "Failed to read file from sandbox",
            {"telegram_chat_id": "12345"},
        ),
    ],
)
@pytest.mark.parametrize("is_sandbox_err", [True, False])
async def test_file_tools_exceptions(
    tool_fn: Callable[..., Any],
    args: tuple[Any, ...],
    attr: str,
    sandbox_prefix: str,
    state: dict[str, Any],
    is_sandbox_err: bool,
) -> None:
    sandbox = MagicMock()
    exc: Exception = (
        SandboxException("fail") if is_sandbox_err else RuntimeError("boom")
    )
    setattr(sandbox.files, attr, AsyncMock(side_effect=exc))
    with (
        _patch_sandbox(sandbox),
        patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "test-token"}),
    ):
        result = await tool_fn(*args, _ctx(state))
    assert result["status"] == "error"
    expected = sandbox_prefix if is_sandbox_err else "Unexpected error"
    assert expected in result["error"]


async def test_write_read_list_success() -> None:
    sandbox = MagicMock()
    sandbox.files.write_file = AsyncMock()
    sandbox.files.read_file = AsyncMock(return_value="File content")
    entry = MagicMock(path="/workspace/main.py", size=1024)
    entry.modified_at.isoformat.return_value = "2025-01-01T00:00:00"
    sandbox.files.search = AsyncMock(return_value=[entry])

    with _patch_sandbox(sandbox):
        write_res = await sandbox_write_file("/tmp/test.txt", "Hello", _ctx())
        read_res = await sandbox_read_file("/tmp/test.txt", _ctx())
        list_res = await sandbox_list_files("/workspace", "*.py", _ctx())

    assert write_res == {
        "status": "success",
        "path": "/tmp/test.txt",
        "bytes_written": 5,
    }
    assert read_res == {
        "status": "success",
        "content": "File content",
        "path": "/tmp/test.txt",
    }
    assert list_res["status"] == "success"
    assert list_res["files"][0]["path"] == "/workspace/main.py"


async def test_send_file_missing_session_or_token() -> None:
    with _patch_sandbox(MagicMock()):
        res = await sandbox_send_file_to_user("/tmp/test.txt", _ctx())
    assert res["status"] == "error"
    assert "Not in a Telegram session" in res["error"]

    with _patch_sandbox(MagicMock()), patch.dict("os.environ", {}, clear=True):
        res = await sandbox_send_file_to_user(
            "/tmp/test.txt", _ctx({"telegram_chat_id": "12345"})
        )
    assert res["status"] == "error"
    assert "TELEGRAM_BOT_TOKEN" in res["error"]


@pytest.mark.parametrize(
    ("path", "payload", "is_photo", "thread_id"),
    [
        ("/tmp/image.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", True, None),
        ("/tmp/photo.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF", True, None),
        ("/tmp/document.pdf", b"%PDF-1.4\n1 0 obj", False, None),
        ("/tmp/test.txt", b"Hello, World!", False, "67890"),
    ],
)
async def test_send_file_to_user_routes_photos_and_documents(
    path: str, payload: bytes, is_photo: bool, thread_id: str | None
) -> None:
    state: dict[str, Any] = {"telegram_chat_id": "12345"}
    if thread_id is not None:
        state["telegram_thread_id"] = thread_id
    sandbox = MagicMock()
    sandbox.files.read_bytes = AsyncMock(return_value=payload)

    with _patch_telegram_send(sandbox) as mock_api:
        result = await sandbox_send_file_to_user(path, _ctx(state))

    filename = path.rsplit("/", 1)[-1]
    assert result["status"] == "success"
    assert filename in result["message"]
    expected_method = mock_api.send_photo if is_photo else mock_api.send_document
    other_method = mock_api.send_document if is_photo else mock_api.send_photo
    expected_method.assert_called_once()
    other_method.assert_not_called()
    kwargs = expected_method.call_args.kwargs
    assert kwargs["filename"] == filename
    assert kwargs["photo_bytes" if is_photo else "document_bytes"] == payload
    assert kwargs["message_thread_id"] == (int(thread_id) if thread_id else None)
