"""ADK tools for OpenSandbox operations."""

from __future__ import annotations

import logging
import os
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

from google.adk.tools import ToolContext
from opensandbox.exceptions import SandboxException
from opensandbox.models.execd import RunCommandOpts
from opensandbox.models.filesystem import SearchEntry

from blacki.features.sandbox.manager import get_sandbox_manager

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def _is_image_file(filename: str) -> bool:
    """Check if file is a common image type based on extension."""
    return Path(filename).suffix.lower() in IMAGE_EXTENSIONS


def _format_command_output(execution: Any) -> str:
    """Format command execution output for tool response."""
    stdout = "\n".join(msg.text for msg in execution.logs.stdout)
    stderr = "\n".join(msg.text for msg in execution.logs.stderr)

    output = stdout.strip()
    if stderr:
        output = f"{output}\n[stderr]\n{stderr}".strip()
    if execution.error:
        output = (
            f"{output}\n[error] {execution.error.name}: {execution.error.value}".strip()
        )
    return output or "(no output)"


async def _run_with_sandbox(
    tool_context: ToolContext,
    sandbox_error_prefix: str,
    action: Callable[[Any], Awaitable[dict[str, Any]]],
    **error_defaults: Any,
) -> dict[str, Any]:
    result = await get_sandbox_manager().get_or_create_sandbox(tool_context.state)
    sandbox, error = result.get("sandbox"), result.get("error")
    if error or sandbox is None:
        return {"status": "error", "error": error, **error_defaults}
    try:
        return await action(sandbox)
    except SandboxException as e:
        error_msg = f"{sandbox_error_prefix}: {e}"
        logger.exception(error_msg)
        return {"status": "error", "error": error_msg, **error_defaults}
    except Exception as e:
        error_msg = f"Unexpected error: {e}"
        logger.exception(error_msg)
        return {"status": "error", "error": error_msg, **error_defaults}


async def sandbox_run_command(
    command: str,
    tool_context: ToolContext,
    *,
    timeout: int = 60,
) -> dict[str, Any]:
    """Execute a shell command in an isolated sandbox.

    The sandbox is created lazily and reused within the session.
    Commands run in a secure container with resource limits.

    Args:
        command: Shell command to execute (e.g., "ls -la", "pip install pandas").
        tool_context: ADK tool context for session state.
        timeout: Maximum execution time in seconds (default 60).

    Returns:
        Dictionary with status, output, and optional error.
    """

    async def _run(sandbox: Any) -> dict[str, Any]:
        opts = RunCommandOpts(timeout=timedelta(seconds=timeout))
        execution = await sandbox.commands.run(command, opts=opts)
        output = _format_command_output(execution)
        if execution.error:
            return {
                "status": "error",
                "error": f"Command failed: {execution.error.value}",
                "output": output,
            }
        return {"status": "success", "output": output}

    return await _run_with_sandbox(tool_context, "Sandbox error", _run, output=None)


async def sandbox_write_file(
    path: str,
    content: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Write content to a file in the sandbox.

    Creates the file if it doesn't exist, overwrites if it does.
    Parent directories are not created automatically.

    Args:
        path: Absolute or relative file path in the sandbox.
        content: Text content to write to the file.
        tool_context: ADK tool context for session state.

    Returns:
        Dictionary with status and optional error.
    """

    async def _run(sandbox: Any) -> dict[str, Any]:
        await sandbox.files.write_file(path, content)
        return {"status": "success", "path": path, "bytes_written": len(content)}

    return await _run_with_sandbox(tool_context, "Failed to write file", _run)


async def sandbox_read_file(
    path: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Read file contents from the sandbox.

    Args:
        path: Absolute or relative file path in the sandbox.
        tool_context: ADK tool context for session state.

    Returns:
        Dictionary with status, content, and optional error.
    """

    async def _run(sandbox: Any) -> dict[str, Any]:
        content = await sandbox.files.read_file(path)
        return {"status": "success", "content": content, "path": path}

    return await _run_with_sandbox(
        tool_context, "Failed to read file", _run, content=None
    )


async def sandbox_send_file_to_user(
    sandbox_path: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Send a file from the sandbox back to the user via Telegram.

    Reads a file from the sandbox and sends it to the user's Telegram chat.

    Args:
        sandbox_path: Absolute or relative file path in the sandbox.
        tool_context: ADK tool context for session state.

    Returns:
        Dictionary with status and optional error.
    """

    async def _run(sandbox: Any) -> dict[str, Any]:
        chat_id_str = tool_context.state.get("telegram_chat_id")
        if not chat_id_str:
            return {"status": "error", "error": "Not in a Telegram session"}

        chat_id = int(chat_id_str)
        thread_id_str = tool_context.state.get("telegram_thread_id")
        thread_id = int(thread_id_str) if thread_id_str else None

        from blacki.surfaces.telegram.api import TelegramApiClient

        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            return {"status": "error", "error": "TELEGRAM_BOT_TOKEN is not set"}

        content_bytes = await sandbox.files.read_bytes(sandbox_path)
        filename = Path(sandbox_path).name

        async with TelegramApiClient(token) as api:
            if _is_image_file(filename):
                await api.send_photo(
                    chat_id=chat_id,
                    photo_bytes=content_bytes,
                    filename=filename,
                    message_thread_id=thread_id,
                )
            else:
                await api.send_document(
                    chat_id=chat_id,
                    document_bytes=content_bytes,
                    filename=filename,
                    message_thread_id=thread_id,
                )

        return {"status": "success", "message": f"File {filename} sent to user."}

    return await _run_with_sandbox(
        tool_context, "Failed to read file from sandbox", _run
    )


async def sandbox_list_files(
    directory: str,
    pattern: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Search for files in the sandbox matching a glob pattern.

    Args:
        directory: Directory to search in (e.g., "/workspace").
        pattern: Glob pattern to match (e.g., "*.py", "**/*.txt").
        tool_context: ADK tool context for session state.

    Returns:
        Dictionary with status, files list, and optional error.
        Each file has path, size, and modified_at fields.
    """

    async def _run(sandbox: Any) -> dict[str, Any]:
        entries = await sandbox.files.search(
            SearchEntry(path=directory, pattern=pattern)
        )
        return {
            "status": "success",
            "files": [
                {
                    "path": entry.path,
                    "size": entry.size,
                    "modified_at": entry.modified_at.isoformat(),
                }
                for entry in entries
            ],
            "directory": directory,
            "pattern": pattern,
        }

    return await _run_with_sandbox(tool_context, "Failed to list files", _run, files=[])
