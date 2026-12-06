"""Agent-facing ADK tools for declarative databases."""

from __future__ import annotations

import logging
from typing import Any

from google.adk.tools import ToolContext

from blacki.declarative_db.storage import get_declarative_db_storage

logger = logging.getLogger(__name__)


def _err(message: str) -> dict[str, Any]:
    return {"status": "error", "message": message}


def _require_user_id(tool_context: ToolContext) -> str | dict[str, Any]:
    user_id = getattr(tool_context, "user_id", None) or tool_context.state.get(
        "user_id"
    )
    return str(user_id) if user_id else _err("User not identified in tool context.")


async def create_custom_table(
    table_name: str,
    columns: list[dict[str, Any]],
    tool_context: ToolContext,
    description: str | None = None,
) -> dict[str, Any]:
    """Create a new custom physical table and register its metadata.

    Args:
        table_name: Logical table name (lowercase, alphanumeric).
        columns: Column dicts with name, type (TEXT/INTEGER/REAL/BLOB),
            and optional primary_key, not_null, default keys.
        tool_context: ADK tool context.
        description: Optional table description.
    """
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id
    try:
        await get_declarative_db_storage().create_custom_table(
            user_id=user_id,
            table_name=table_name,
            columns=columns,
            description=description,
        )
        return {
            "status": "success",
            "message": (
                f"Table '{table_name}' was successfully created with "
                f"{len(columns)} columns."
            ),
        }
    except Exception as e:
        logger.exception("Failed to create custom table %s", table_name)
        return _err(f"Failed to create table: {e}")


async def delete_custom_table(
    table_name: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Physically drop a custom table and delete all its query templates."""
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id
    try:
        if await get_declarative_db_storage().delete_custom_table(user_id, table_name):
            return {
                "status": "success",
                "message": (
                    f"Table '{table_name}' and all its templates "
                    "were successfully deleted."
                ),
            }
        return _err(f"Table '{table_name}' was not found.")
    except Exception as e:
        logger.exception("Failed to delete custom table %s", table_name)
        return _err(f"Failed to delete table: {e}")


async def create_query_template(
    template_name: str,
    table_name: str,
    query_type: str,
    tool_context: ToolContext,
    select_columns: list[str] | None = None,
    filter_columns: list[str] | None = None,
    order_by_column: str | None = None,
    order_by_direction: str | None = None,
    limit_val: int | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """Save a parameterized query template against a custom user table."""
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id
    try:
        await get_declarative_db_storage().create_query_template(
            user_id=user_id,
            template_name=template_name,
            table_name=table_name,
            query_type=query_type,
            select_columns=select_columns,
            filter_columns=filter_columns,
            order_by_column=order_by_column,
            order_by_direction=order_by_direction,
            limit_val=limit_val,
            description=description,
        )
        return {
            "status": "success",
            "message": (
                f"Query template '{template_name}' was successfully "
                f"registered for table '{table_name}'."
            ),
        }
    except Exception as e:
        logger.exception("Failed to create query template %s", template_name)
        return _err(f"Failed to register query template: {e}")


async def execute_query_template(
    template_name: str,
    parameters: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Execute a saved query template securely with column-validated inputs."""
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id
    try:
        res = await get_declarative_db_storage().execute_query_template(
            user_id=user_id, template_name=template_name, parameters=parameters
        )
        return {"status": "success", "result": res}
    except Exception as e:
        logger.exception("Failed to execute query template %s", template_name)
        return _err(f"Execution failed: {e}")


async def list_custom_tables_and_templates(
    tool_context: ToolContext,
) -> dict[str, Any]:
    """List all custom tables, columns, and registered templates for the active user."""
    if isinstance(user_id := _require_user_id(tool_context), dict):
        return user_id
    try:
        schemas = await get_declarative_db_storage().list_custom_tables_and_templates(
            user_id
        )
        return {"status": "success", "tables": schemas}
    except Exception as e:
        logger.exception("Failed to list schemas")
        return _err(f"Failed to fetch custom schemas: {e}")
