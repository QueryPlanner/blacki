# mypy: disable-error-code="no-untyped-def"
"""Unit and integration tests for the declarative database tool template system."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Generator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest

from blacki.container import set_container_from_connection
from blacki.features.declarative_db.plugin import DeclarativeDbPlugin
from blacki.features.declarative_db.storage import (
    SqliteDeclarativeDbStorage,
    get_declarative_db_storage,
)
from blacki.features.declarative_db.tools import (
    create_custom_table,
    create_query_template,
    delete_custom_table,
    execute_query_template,
    list_custom_tables_and_templates,
)
from blacki.features.declarative_db.validation import (
    sanitize_schema_metadata,
    validate_column_type,
    validate_identifier,
)

ID_COL: list[dict[str, Any]] = [{"name": "id", "type": "INTEGER", "primary_key": True}]


class TestValidation:
    @pytest.mark.parametrize(
        "name", ["users", "user_todos", "_private_table", "column1"]
    )
    def test_valid_identifiers(self, name: str) -> None:
        validate_identifier(name)

    @pytest.mark.parametrize(
        ("name", "match"),
        [
            ("", "cannot be empty"),
            ("a" * 65, "exceeds maximum length"),
            ("user-todos", "is invalid"),
            ("1todos", "is invalid"),
            ("user todos", "is invalid"),
            ("SELECT", "reserved SQL keyword"),
            ("Drop", "reserved SQL keyword"),
            ("table", "reserved SQL keyword"),
        ],
    )
    def test_invalid_identifiers(self, name: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            validate_identifier(name)

    @pytest.mark.parametrize("col_type", ["TEXT", "integer", "REAL", "blob"])
    def test_valid_column_types(self, col_type: str) -> None:
        validate_column_type(col_type)

    @pytest.mark.parametrize("col_type", ["VARCHAR(50)", "DATETIME", "SERIAL"])
    def test_invalid_column_types(self, col_type: str) -> None:
        with pytest.raises(ValueError, match="is not allowed"):
            validate_column_type(col_type)

    def test_sanitizes_schema_metadata(self) -> None:
        result = sanitize_schema_metadata("Ａ\x00" + ("x" * 600))
        assert result.startswith("A") and "\x00" not in result and len(result) == 500


@pytest.fixture
async def sqlite_conn(tmp_path: Path) -> AsyncIterator[aiosqlite.Connection]:
    from blacki.core.storage.sqlite import create_connection

    conn = await create_connection(tmp_path / "test_declarative.db")
    yield conn
    await conn.close()


@pytest.fixture
async def storage(sqlite_conn: aiosqlite.Connection) -> SqliteDeclarativeDbStorage:
    store = SqliteDeclarativeDbStorage(sqlite_conn, asyncio.Lock())
    await store.initialize()
    return store


class TestStorageIntegration:
    async def test_legacy_preferences_table_handling(
        self, sqlite_conn: aiosqlite.Connection
    ) -> None:
        store = SqliteDeclarativeDbStorage(sqlite_conn, asyncio.Lock())
        await store.initialize()
        async with sqlite_conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name = 'custom_instruction_overrides'"
        ) as cur:
            assert await cur.fetchone() is None

        await sqlite_conn.execute(
            "CREATE TABLE custom_instruction_overrides "
            "(user_id TEXT NOT NULL, key TEXT NOT NULL, "
            "instructions TEXT NOT NULL, updated_at TEXT NOT NULL, "
            "PRIMARY KEY (user_id, key))"
        )
        await sqlite_conn.execute(
            "INSERT INTO custom_instruction_overrides VALUES (?, ?, ?, ?)",
            ("user_legacy", "custom_instructions", "units: metric", "2026-01-01"),
        )
        await SqliteDeclarativeDbStorage(sqlite_conn, asyncio.Lock()).initialize()
        async with sqlite_conn.execute(
            "SELECT instructions FROM custom_instruction_overrides WHERE user_id = ?",
            ("user_legacy",),
        ) as cur:
            row = await cur.fetchone()
        assert row is not None and row["instructions"] == "units: metric"

    async def test_create_overwrite_and_delete_custom_table(
        self, storage: SqliteDeclarativeDbStorage, sqlite_conn: aiosqlite.Connection
    ) -> None:
        uid = "user_123"
        cols: list[dict[str, Any]] = [
            {"name": "id", "type": "INTEGER", "primary_key": True},
            {"name": "title", "type": "TEXT", "not_null": True},
            {"name": "price", "type": "REAL", "default": 0.0},
        ]
        await storage.create_custom_table(
            uid, "items", cols, description="Item catalog"
        )
        physical = storage._get_physical_name(uid, "items")
        async with sqlite_conn.execute(f"PRAGMA table_info('{physical}')") as cur:
            rows = list(await cur.fetchall())
        assert [(r["name"], r["type"], r["pk"], r["notnull"]) for r in rows] == [
            ("id", "INTEGER", 1, 0),
            ("title", "TEXT", 0, 1),
            ("price", "REAL", 0, 0),
        ]
        assert rows[2]["dflt_value"] == "0.0"

        meta = await storage.list_custom_tables_and_templates(uid)
        assert meta["items"]["description"] == "Item catalog"
        assert len(meta["items"]["columns"]) == 3

        assert await storage.delete_custom_table(uid, "items") is True
        assert await storage.delete_custom_table(uid, "items") is False
        assert "items" not in await storage.list_custom_tables_and_templates(uid)
        async with sqlite_conn.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name=?",
            (physical,),
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == 0

    async def test_table_limits_and_overwrite_bypass(
        self, storage: SqliteDeclarativeDbStorage
    ) -> None:
        uid = "user_guard"
        with pytest.raises(ValueError, match="Table must define at least one column"):
            await storage.create_custom_table(uid, "no_cols", [])
        with pytest.raises(ValueError, match="Limit of 15 columns"):
            await storage.create_custom_table(
                uid, "big", [{"name": f"c_{i}", "type": "TEXT"} for i in range(16)]
            )
        for i in range(5):
            await storage.create_custom_table(uid, f"tbl_{i}", ID_COL)
        with pytest.raises(ValueError, match="Limit of 5 custom tables"):
            await storage.create_custom_table(uid, "tbl_5", ID_COL)

        # Overwriting an existing table bypasses the 5-table cap
        await storage.create_custom_table(
            uid,
            "tbl_0",
            [*ID_COL, {"name": "new_col", "type": "TEXT"}],
            description="ok",
        )
        meta = await storage.list_custom_tables_and_templates(uid)
        assert (
            len(meta["tbl_0"]["columns"]) == 2 and meta["tbl_0"]["description"] == "ok"
        )

    async def test_column_default_value_types(
        self, storage: SqliteDeclarativeDbStorage, sqlite_conn: aiosqlite.Connection
    ) -> None:
        class _Dummy:
            def __str__(self) -> str:
                return "dummy'value"

        cols: list[dict[str, Any]] = [
            *ID_COL,
            {"name": "bool_t", "type": "INTEGER", "default": True},
            {"name": "bool_f", "type": "INTEGER", "default": False},
            {"name": "complex_list", "type": "TEXT", "default": [1, 2, "three's"]},
            {"name": "complex_dict", "type": "TEXT", "default": {"a'b": 1}},
            {"name": "str_val", "type": "TEXT", "default": "hello'world"},
            {"name": "fallback", "type": "TEXT", "default": 42.5},
            {"name": "object_fallback", "type": "TEXT", "default": _Dummy()},
        ]
        await storage.create_custom_table("u_def", "defaults_test", cols)
        phys = storage._get_physical_name("u_def", "defaults_test")
        await sqlite_conn.execute(f'INSERT INTO "{phys}" (id) VALUES (1)')  # noqa: S608
        async with sqlite_conn.execute(f'SELECT * FROM "{phys}" WHERE id = 1') as cur:  # noqa: S608
            row = await cur.fetchone()
        assert row is not None
        assert (
            row["bool_t"],
            row["bool_f"],
            row["str_val"],
            row["object_fallback"],
        ) == (
            1,
            0,
            "hello'world",
            "dummy'value",
        )
        assert json.loads(row["complex_list"]) == [1, 2, "three's"]
        assert json.loads(row["complex_dict"]) == {"a'b": 1}
        assert float(row["fallback"]) == 42.5

    async def test_query_templates_crud_limits_and_validation(
        self, storage: SqliteDeclarativeDbStorage
    ) -> None:
        uid = "user_templates"
        await storage.create_custom_table(
            uid,
            "tasks",
            [
                *ID_COL,
                {"name": "task_name", "type": "TEXT"},
                {"name": "status", "type": "TEXT"},
            ],
        )
        await storage.create_query_template(
            uid,
            "get_by_status",
            "tasks",
            "SELECT",
            select_columns=["id", "task_name"],
            filter_columns=["status"],
            order_by_column="id",
            order_by_direction="DESC",
            limit_val=5,
            description="Fetch tasks",
        )
        await storage.create_query_template(
            uid, "get_by_status", "tasks", "SELECT", description="updated"
        )

        for kwargs, match in (
            (
                {"template_name": "bad", "table_name": "tasks", "query_type": "DROP"},
                "Query type must be",
            ),
            (
                {
                    "template_name": "bad",
                    "table_name": "tasks",
                    "query_type": "SELECT",
                    "order_by_direction": "OTHER",
                },
                "Sorting direction",
            ),
            (
                {
                    "template_name": "bad",
                    "table_name": "missing",
                    "query_type": "SELECT",
                },
                "does not exist",
            ),
            (
                {
                    "template_name": "bad",
                    "table_name": "tasks",
                    "query_type": "SELECT",
                    "select_columns": ["nope"],
                },
                "does not exist in table",
            ),
            (
                {
                    "template_name": "bad",
                    "table_name": "tasks",
                    "query_type": "SELECT",
                    "order_by_column": "nope",
                },
                "does not exist in table",
            ),
        ):
            with pytest.raises(ValueError, match=match):
                await storage.create_query_template(user_id=uid, **kwargs)

        for i in range(1, 10):
            await storage.create_query_template(uid, f"tmpl_{i}", "tasks", "INSERT")
        with pytest.raises(ValueError, match="Limit of 10 saved query templates"):
            await storage.create_query_template(uid, "tmpl_11", "tasks", "INSERT")
        # Overwriting an existing template still succeeds at the cap
        await storage.create_query_template(uid, "tmpl_1", "tasks", "SELECT")

    async def test_execute_queries_and_edge_cases(
        self, storage: SqliteDeclarativeDbStorage, sqlite_conn: aiosqlite.Connection
    ) -> None:
        await sqlite_conn.execute("PRAGMA foreign_keys = OFF")
        uid = "user_exec"
        cols = [
            *ID_COL,
            {"name": "content", "type": "TEXT"},
            {"name": "category", "type": "TEXT"},
        ]
        await storage.create_custom_table(uid, "notes", cols)
        await storage.create_query_template(uid, "add_note", "notes", "INSERT")
        await storage.create_query_template(
            uid,
            "get_notes",
            "notes",
            "SELECT",
            select_columns=["id", "content"],
            filter_columns=["category"],
        )
        await storage.create_query_template(
            uid,
            "get_ordered",
            "notes",
            "SELECT",
            select_columns=["id", "content"],
            order_by_column="content",
            limit_val=2,
        )
        await storage.create_query_template(
            uid, "update_note", "notes", "UPDATE", filter_columns=["id"]
        )
        await storage.create_query_template(uid, "update_all", "notes", "UPDATE")
        await storage.create_query_template(
            uid, "delete_notes", "notes", "DELETE", filter_columns=["category"]
        )
        await storage.create_query_template(uid, "delete_all", "notes", "DELETE")

        assert (
            await storage.execute_query_template(
                uid, "add_note", {"content": "Buy milk", "category": "shopping"}
            )
            == 1
        )
        assert (
            await storage.execute_query_template(
                uid, "add_note", {"content": "Gym", "category": "fitness"}
            )
            == 2
        )

        rows = await storage.execute_query_template(
            uid, "get_notes", {"category": "shopping"}
        )
        assert (
            isinstance(rows, list)
            and len(rows) == 1
            and rows[0]["content"] == "Buy milk"
        )
        assert "category" not in rows[0]
        assert isinstance(
            await storage.execute_query_template(uid, "get_ordered", {}), list
        )

        assert (
            await storage.execute_query_template(
                uid, "update_note", {"id": 1, "content": "Whole milk"}
            )
            == 1
        )
        assert (
            await storage.execute_query_template(
                uid, "update_all", {"content": "Updated"}
            )
            == 2
        )
        assert (
            await storage.execute_query_template(
                uid, "delete_notes", {"category": "shopping"}
            )
            == 1
        )
        assert await storage.execute_query_template(uid, "delete_all", {}) == 1

        # Injection + validation errors
        for tmpl, params, match in (
            ("non_existent", {}, "not found"),
            ("get_notes", {"category OR 1=1; --": "x"}, "is invalid"),
            ("get_notes", {"bad_col": 1}, "is not a valid column"),
            ("get_notes", {}, "Missing required filter parameter 'category'"),
            ("add_note", {}, "at least one valid parameter"),
            ("update_note", {"id": 1}, "No columns provided to update"),
            (
                "update_note",
                {"content": "x"},
                "Missing required update filter parameter 'id'",
            ),
            ("delete_notes", {}, "Missing required delete filter parameter 'category'"),
        ):
            with pytest.raises(ValueError, match=match):
                await storage.execute_query_template(uid, tmpl, params)

        # Unsupported query type & missing underlying table
        await sqlite_conn.execute(
            "UPDATE saved_query_templates SET query_type = 'INVALID' "
            "WHERE user_id = ? AND template_name = 'get_ordered'",
            (uid,),
        )
        with pytest.raises(ValueError, match="Unsupported query type: INVALID"):
            await storage.execute_query_template(uid, "get_ordered", {})

        await sqlite_conn.execute(
            "DELETE FROM custom_tables WHERE user_id = ? AND table_name = 'notes'",
            (uid,),
        )
        with pytest.raises(ValueError, match="Underlying table 'notes' does not exist"):
            await storage.execute_query_template(uid, "get_notes", {})

    async def test_storage_exceptions_rollback_and_orphans(
        self, storage: SqliteDeclarativeDbStorage, sqlite_conn: aiosqlite.Connection
    ) -> None:
        uid = "user_exceptions"
        orig_execute = sqlite_conn.execute
        with (
            patch.object(sqlite_conn, "executemany", side_effect=Exception("col fail")),
            pytest.raises(Exception, match="col fail"),
        ):
            await storage.create_custom_table(uid, "fail_tbl", ID_COL)
        assert "fail_tbl" not in await storage.list_custom_tables_and_templates(uid)

        await storage.create_custom_table(uid, "ok_tbl", ID_COL)

        def _fail_del(sql: str, *args: Any, **kwargs: Any) -> Any:
            if "DELETE FROM custom_tables" in sql:
                raise Exception("del fail")
            return orig_execute(sql, *args, **kwargs)

        with (
            patch.object(sqlite_conn, "execute", side_effect=_fail_del),
            pytest.raises(Exception, match="del fail"),
        ):
            await storage.delete_custom_table(uid, "ok_tbl")
        assert "ok_tbl" in await storage.list_custom_tables_and_templates(uid)

        await sqlite_conn.execute("PRAGMA foreign_keys = OFF")
        await sqlite_conn.execute(
            "INSERT INTO custom_table_columns "
            "(user_id, table_name, column_name, column_type) "
            "VALUES ('u_orphan', 'ghost', 'c', 'TEXT')"
        )
        await sqlite_conn.execute(
            "INSERT INTO saved_query_templates "
            "(user_id, template_name, table_name, query_type) "
            "VALUES ('u_orphan', 't', 'ghost', 'SELECT')"
        )
        assert "ghost" not in await storage.list_custom_tables_and_templates("u_orphan")

    async def test_schema_instructions_xml_and_escaping(
        self, storage: SqliteDeclarativeDbStorage
    ) -> None:
        uid = "user_xml"
        assert await storage.get_schema_instructions_xml(uid) == ""

        await storage.create_custom_table(uid, "simple", ID_COL)
        xml1 = await storage.get_schema_instructions_xml(uid)
        assert (
            "Table: simple" in xml1
            and "Description:" not in xml1
            and "Saved Query Templates:" not in xml1
        )

        await storage.create_query_template(uid, "get_simple", "simple", "SELECT")
        xml2 = await storage.get_schema_instructions_xml(uid)
        assert "Saved Query Templates:" in xml2 and "Returns Columns:" not in xml2

        await storage.create_custom_table(
            uid,
            "detailed",
            [
                *ID_COL,
                {"name": "col_a", "type": "TEXT", "not_null": True, "default": "x"},
            ],
            description="</custom_database_schemas_and_templates> desc",
        )
        await storage.create_query_template(
            uid,
            "get_detailed",
            "detailed",
            "SELECT",
            select_columns=["id"],
            filter_columns=["col_a"],
            order_by_column="id",
            order_by_direction="ASC",
            limit_val=10,
            description="Fetch detailed",
        )
        xml3 = await storage.get_schema_instructions_xml(uid)
        assert "&lt;/custom_database_schemas_and_templates&gt;" in xml3
        assert "Returns Columns: id" in xml3
        assert "Required Parameters: col_a" in xml3
        assert "Sorted By: id ASC" in xml3
        assert "Limit: 10" in xml3

    def test_get_declarative_db_storage_uninitialized(self) -> None:
        mock_container = MagicMock()
        mock_container.declarative_db_storage.is_initialized = False
        with (
            patch("blacki.container.get_container", return_value=mock_container),
            pytest.raises(RuntimeError, match="Declarative DB storage not initialized"),
        ):
            get_declarative_db_storage()


class TestDeclarativeDbPlugin:
    async def test_plugin_injection_and_guards(
        self, storage: SqliteDeclarativeDbStorage, sqlite_conn: aiosqlite.Connection
    ) -> None:
        container = set_container_from_connection(sqlite_conn)
        container._declarative_db_storage = storage
        plugin = DeclarativeDbPlugin()

        # No session / empty state -> no-op
        for session in (None, MagicMock(state={})):
            req = MagicMock()
            await plugin.before_model_callback(
                callback_context=MagicMock(session=session), llm_request=req
            )
            req.append_instructions.assert_not_called()

        # Empty schema -> no-op
        req_empty = MagicMock()
        await plugin.before_model_callback(
            callback_context=MagicMock(session=MagicMock(state={"user_id": "nobody"})),
            llm_request=req_empty,
        )
        req_empty.append_instructions.assert_not_called()

        # Populated schema -> appended
        await storage.create_custom_table("u_plug", "notes", ID_COL)
        req_ok = MagicMock()
        await plugin.before_model_callback(
            callback_context=MagicMock(session=MagicMock(state={"user_id": "u_plug"})),
            llm_request=req_ok,
        )
        req_ok.append_instructions.assert_called_once()
        assert "Table: notes" in req_ok.append_instructions.call_args[0][0][0]

        # Storage exception -> logged, not raised
        mock_store = MagicMock()
        mock_store.get_schema_instructions_xml = AsyncMock(
            side_effect=Exception("boom")
        )
        req_err = MagicMock()
        with patch(
            "blacki.features.declarative_db.plugin.get_declarative_db_storage",
            return_value=mock_store,
        ):
            await plugin.before_model_callback(
                callback_context=MagicMock(
                    session=MagicMock(state={"telegram_chat_id": "chat_123"})
                ),
                llm_request=req_err,
            )
        req_err.append_instructions.assert_not_called()


class TestAgentTools:
    @pytest.fixture(autouse=True)
    def setup_mock_container(self) -> Generator[None, None, None]:
        self.mock_storage = MagicMock()
        with patch(
            "blacki.features.declarative_db.tools.get_declarative_db_storage",
            return_value=self.mock_storage,
        ):
            yield

    async def test_tools_proxy_missing_user_and_errors(self) -> None:
        ctx = MagicMock(user_id=None, state={"user_id": "tool_user"})
        self.mock_storage.create_custom_table = AsyncMock()
        self.mock_storage.delete_custom_table = AsyncMock(return_value=True)
        self.mock_storage.create_query_template = AsyncMock()
        self.mock_storage.execute_query_template = AsyncMock(return_value=[{"id": 1}])
        self.mock_storage.list_custom_tables_and_templates = AsyncMock(return_value={})

        assert (await create_custom_table("events", ID_COL, ctx, "desc"))[
            "status"
        ] == "success"
        assert (await delete_custom_table("events", ctx))["status"] == "success"
        assert (await create_query_template("add", "events", "INSERT", ctx))[
            "status"
        ] == "success"
        assert (await execute_query_template("get", {"id": 1}, ctx))["result"] == [
            {"id": 1}
        ]
        assert (await list_custom_tables_and_templates(ctx))["tables"] == {}

        # Missing user_id across all 5 tools
        bad = MagicMock(user_id=None, state={})
        for coro in (
            create_custom_table("t", [], bad),
            delete_custom_table("t", bad),
            create_query_template("q", "t", "SELECT", bad),
            execute_query_template("q", {}, bad),
            list_custom_tables_and_templates(bad),
        ):
            res = await coro
            assert (
                res["status"] == "error"
                and "user not identified" in res["message"].lower()
            )

        # Not found + exception handling
        self.mock_storage.delete_custom_table = AsyncMock(return_value=False)
        assert "not found" in (await delete_custom_table("t", ctx))["message"].lower()

        for attr, coro, expected in (
            (
                "create_custom_table",
                create_custom_table("t", [], ctx),
                "failed to create table",
            ),
            (
                "delete_custom_table",
                delete_custom_table("t", ctx),
                "failed to delete table",
            ),
            (
                "create_query_template",
                create_query_template("q", "t", "SELECT", ctx),
                "failed to register",
            ),
            (
                "execute_query_template",
                execute_query_template("q", {}, ctx),
                "execution failed",
            ),
            (
                "list_custom_tables_and_templates",
                list_custom_tables_and_templates(ctx),
                "failed to fetch",
            ),
        ):
            setattr(self.mock_storage, attr, AsyncMock(side_effect=Exception("err")))
            res = await coro
            assert res["status"] == "error" and expected in res["message"].lower()

    def test_tool_docstrings_preserve_model_query_constraints(self) -> None:
        create_doc = create_query_template.__doc__ or ""
        for token in (
            '"SELECT", "INSERT", "UPDATE", "DELETE"',
            '"ASC" or "DESC"',
            "filter_columns",
            "WHERE",
            "parameters during execution",
        ):
            assert token in create_doc
        exec_doc = execute_query_template.__doc__ or ""
        assert "valid column" in exec_doc
