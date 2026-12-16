"""Mini App behaviour shared by the HTTP routes and Blacki's two tools."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeGuard

from blacki.container import AppContainer, get_container

from .catalog import AGENT_HOME_PAGE, BUILTIN_PAGES, TARGET_KINDS, reference_text
from .compiler import CompileError, compile_program
from .freshness import SourceSettings
from .lang import Call, LangError, Literal, Program, Statement, parse
from .sources import (
    SOURCES,
    ArchiveProjections,
    MiniAppUser,
    SourceContext,
    _today,
    resolve,
)
from .store import (
    BUILTIN_TITLES,
    CardCreate,
    MiniAppStore,
    PageDelete,
    PageMove,
    PagePin,
    PageSave,
    StaleVersionError,
    StoreWrite,
    WriteBatchError,
    builtin_source,
)

logger = logging.getLogger(__name__)

PromptHandler = Callable[[int, str], Awaitable[None]]
Authorizer = Callable[[int], Awaitable[bool]]

_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_FILE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,80}")
_READ_TARGET_RE = re.compile(r"(page|history|card)\s+([A-Za-z0-9_-]{1,40})")
_READ_VERSION_RE = re.compile(r"version\s+([a-z][a-z0-9-]{1,31})\s+(\d{1,4})")
_READ_COMMANDS = [
    "pages",
    "page <id>",
    "history <id>",
    "version <id> <n>",
    "cards",
    "card <id>",
    "sources",
    "catalog",
    'Query("health.sleep", {days: 7})',
]


def _ok(message: str | None = None, **extra: Any) -> dict[str, Any]:
    res: dict[str, Any] = {"status": "ok", **extra}
    if message is not None:
        res["message"] = message
    return res


def _err(error: str) -> dict[str, Any]:
    return {"status": "error", "error": error}


def _is_num(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass
class Hooks:
    """Callbacks the Telegram bot registers when it starts."""

    authorize: Authorizer | None = None
    send_prompt: PromptHandler | None = None
    source_settings: SourceSettings = SourceSettings()
    control_bot_id: str | None = None


hooks = Hooks()


class ActionError(ValueError):
    """An action the user asked for could not be done."""


@dataclass
class MiniAppService:
    container: AppContainer
    store: MiniAppStore
    _builtin_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    _prompt_times: dict[int, list[float]] = field(default_factory=dict)
    _projections: ArchiveProjections = field(default_factory=ArchiveProjections)

    # ------------------------------------------------------------ pages

    def builtin_ir(self, page_id: str) -> dict[str, Any]:
        if page_id not in self._builtin_cache:
            self._builtin_cache[page_id] = compile_program(
                parse(builtin_source(page_id))
            )
        return self._builtin_cache[page_id]

    async def agent_page(
        self, user: MiniAppUser, page_id: str
    ) -> dict[str, Any] | None:
        page = await self.store.get_page(user.chat_user_id, page_id)
        if page is None and page_id == AGENT_HOME_PAGE:
            source = builtin_source(AGENT_HOME_PAGE)
            ir = compile_program(parse(source))
            return {
                "id": page_id,
                "title": ir["title"],
                "kind": "agent",
                "version": 0,
                "source": source,
                "ir": ir,
            }
        return page

    def _context(self, user: MiniAppUser, page_id: str) -> SourceContext:
        return SourceContext(
            user, self.container, self.store, page_id, self._projections
        )

    async def load_initial(self, user: MiniAppUser, page_id: str) -> dict[str, Any]:
        """Open Today without waiting for the first activity archive scan."""
        return await self.load(user, page_id, initial=True)

    async def load(
        self, user: MiniAppUser, page_id: str, *, initial: bool = False
    ) -> dict[str, Any]:
        """Return a page's IR plus its resolved data for this user."""
        if page_id in BUILTIN_PAGES:
            ir = self.builtin_ir(page_id)
            meta = {
                "id": page_id,
                "title": BUILTIN_TITLES[page_id],
                "kind": "builtin",
                "version": 0,
            }
        else:
            page = await self.agent_page(user, page_id)
            if page is None:
                raise LookupError("page not found")
            ir = page["ir"]
            meta = {k: page[k] for k in ("id", "title", "kind", "version")}
            meta["pinned"] = page.get("pinned", False)
        if page_id == "today":
            # The device may use a different day from Blacki's food and health logs.
            meta["local_date"] = _today().isoformat()
        ctx = self._context(user, page_id)
        if initial and page_id in {"today", "health"} and await ctx.defer_activity():
            # The preview has no forms, meal log or pinned cards. Only send
            # the dated recovery rows used by the read-only opening view.
            query = ir["queries"]["days"]
            days = await resolve(ctx, query["source"], query["params"])
            return {**meta, "deferred": True, "data": {"days": days}}
        return {**meta, "ir": ir, "data": await self._resolve_all(ctx, ir)}

    async def load_card(self, user: MiniAppUser, card_id: str) -> dict[str, Any]:
        card = await self.store.get_card(user.chat_user_id, card_id)
        if card is None:
            raise LookupError("card not found")
        return {
            **{k: card[k] for k in ("id", "title", "pinned", "expires_at", "ir")},
            "kind": "card",
            "data": await self._resolve_all(
                self._context(user, f"card:{card_id}"), card["ir"]
            ),
        }

    async def _resolve_all(
        self, ctx: SourceContext, ir: dict[str, Any]
    ) -> dict[str, Any]:
        queries = ir.get("queries", {})
        out: dict[str, Any] = {
            name: await resolve(ctx, q["source"], q["params"])
            for name, q in queries.items()
        }
        if any(q["source"] == "cards.pinned" for q in queries.values()):
            out["_pinned_cards"] = await self._pinned_cards(ctx.user)
        return out

    async def _pinned_cards(self, user: MiniAppUser) -> list[dict[str, Any]]:
        cards = []
        for summary in await self.store.list_cards(user.chat_user_id, pinned_only=True):
            if (
                card := await self.store.get_card(user.chat_user_id, summary["id"])
            ) is None:  # noqa: E501
                continue
            data = await self._resolve_all(
                self._context(user, f"card:{card['id']}"), card["ir"]
            )
            cards.append({**{k: card[k] for k in ("id", "title", "ir")}, "data": data})
            if len(cards) == 6:
                break
        return cards

    async def nav(self, user: MiniAppUser) -> list[dict[str, Any]]:
        return [
            {
                "id": p["id"],
                "title": p["title"],
                "kind": p["kind"],
                "pinned": p.get("pinned", False),
            }
            for p in await self.store.list_pages(user.chat_user_id)
        ]

    # ------------------------------------------------------------ actions

    async def run_action(
        self, user: MiniAppUser, body: dict[str, Any]
    ) -> dict[str, Any]:
        """Run one tapped action. Saving actions only arrive from a user's tap."""
        action = str(body.get("action", ""))
        raw_args = body.get("args")
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        page_id = str(body.get("page", ""))

        if action == "SaveTarget":
            return await self._save_target(user, args)
        if action == "Log":
            return await self._log_tracker(user, args)
        if action == "AskBlacki":
            return await self._ask_blacki(user, args)
        if action == "page.pin":
            desired = args.get("pinned")
            if not isinstance(desired, bool):
                raise ActionError("choose pin or unpin")
            if not await self.store.set_page_pinned(
                user.chat_user_id, page_id, desired
            ):
                raise ActionError("dashboard not found")
            return _ok("Pinned to Today" if desired else "Unpinned", pinned=desired)
        if action == "Pin":
            pinned = bool(args.get("pinned", True))
            if not await self.store.set_card_pinned(
                user.chat_user_id, str(body.get("card", "")), pinned
            ):
                raise ActionError("card not found")
            return _ok("Pinned to Today" if pinned else "Unpinned")
        if action == "card.delete":
            if not await self.store.delete_card(
                user.chat_user_id, str(args.get("id", ""))
            ):
                raise ActionError("card not found")
            return _ok("Card removed")
        if action == "prefs.theme":
            theme = args.get("theme")
            if not isinstance(theme, dict) or len(json.dumps(theme)) > 4000:
                raise ActionError("invalid theme")
            await self.store.set_pref(user.chat_user_id, "theme", theme)
            return _ok()
        # Built-in widgets that change records only run on locked built-in pages.
        builtin_only = {
            "meal.edit": self._edit_meal,
            "meal.delete": self._delete_meal,
            "file.delete": self._delete_file,
            "workout.save": self._save_workout,
        }
        if action in builtin_only:
            if page_id not in BUILTIN_PAGES:
                raise ActionError("this action is only available on built-in pages")
            return await builtin_only[action](user, args)
        raise ActionError("unknown action")

    async def _save_target(
        self, user: MiniAppUser, args: dict[str, Any]
    ) -> dict[str, Any]:
        kind, value = args.get("kind"), args.get("value")
        if kind not in TARGET_KINDS or not _is_num(value):
            raise ActionError("invalid target")
        if not 0 <= value <= 100000:
            raise ActionError("target is out of range")
        targets = await self.store.get_pref(user.chat_user_id, "targets") or {}
        targets[kind] = round(float(value), 1)
        await self.store.set_pref(user.chat_user_id, "targets", targets)
        return _ok(f"Saved {kind.replace('_', ' ')}: {targets[kind]:g}")

    async def _log_tracker(
        self, user: MiniAppUser, args: dict[str, Any]
    ) -> dict[str, Any]:
        template, values = str(args.get("template", "")), args.get("values")
        if not _NAME_RE.fullmatch(template) or not isinstance(values, dict):
            raise ActionError("invalid tracker entry")
        if len(values) > 12 or any(
            not isinstance(v, (int, float, str, bool))
            or (isinstance(v, str) and len(v) > 500)
            for v in values.values()
        ):
            raise ActionError("tracker values are too large")
        storage = self.container.declarative_db_storage
        await storage.initialize()
        if await self._template_type(user, template) != "INSERT":
            raise ActionError("that tracker can't be logged from the app")
        try:
            await storage.execute_query_template(user.chat_user_id, template, values)
        except ValueError as exc:
            raise ActionError(str(exc)) from exc
        return _ok("Logged")

    async def _ask_blacki(
        self, user: MiniAppUser, args: dict[str, Any]
    ) -> dict[str, Any]:
        text = str(args.get("text", "")).strip()
        if not 1 <= len(text) <= 300:
            raise ActionError("message is empty or too long")
        if hooks.send_prompt is None:
            raise ActionError("Blacki's Telegram chat isn't running")
        now = time.monotonic()
        recent = [
            t for t in self._prompt_times.get(user.telegram_user_id, []) if now - t < 60
        ]
        if len(recent) >= 3 or (recent and now - recent[-1] < 10):
            raise ActionError("please wait a moment before asking again")
        self._prompt_times[user.telegram_user_id] = [*recent, now]
        await hooks.send_prompt(user.telegram_user_id, text)
        return _ok("Sent to Blacki in Telegram")

    async def _owned_meal(self, user: MiniAppUser, meal_id: Any) -> tuple[int, str]:
        if not isinstance(meal_id, int) or meal_id <= 0:
            raise ActionError("invalid meal")
        async with self.container.conn.execute(
            "SELECT user_id FROM calorie_logs WHERE id = ? AND (user_id = ? OR user_id LIKE ?)",  # noqa: E501
            (meal_id, user.chat_user_id, f"{user.chat_user_id}-thread-%"),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            raise ActionError("meal not found")
        return meal_id, str(row[0])

    async def _edit_meal(
        self, user: MiniAppUser, args: dict[str, Any]
    ) -> dict[str, Any]:
        meal_id, owner = await self._owned_meal(user, args.get("id"))
        raw = args.get("changes")
        changes: dict[str, Any] = raw if isinstance(raw, dict) else {}
        updates: dict[str, Any] = {}
        for key, col, cast in (
            ("kcal", "calories", int),
            ("protein", "protein_g", float),
            ("carbs", "carbs_g", float),
            ("fat", "fat_g", float),
        ):
            if key in changes:
                value = changes[key]
                if not _is_num(value) or not 0 <= value <= 10000:
                    raise ActionError(f"{key} is out of range")
                updates[col] = cast(value)
        if "name" in changes:
            name = str(changes["name"]).strip()
            if not 1 <= len(name) <= 300:
                raise ActionError("meal name is empty or too long")
            updates["description"] = name
        if not updates:
            raise ActionError("nothing to save")
        return await _mutate_meal(owner, meal_id, "Meal saved", updates=updates)

    async def _delete_meal(
        self, user: MiniAppUser, args: dict[str, Any]
    ) -> dict[str, Any]:
        meal_id, owner = await self._owned_meal(user, args.get("id"))
        return await _mutate_meal(owner, meal_id, "Meal deleted")

    async def _delete_file(
        self, user: MiniAppUser, args: dict[str, Any]
    ) -> dict[str, Any]:
        from blacki.features.user_files.service import get_user_file_service

        object_id = str(args.get("id", ""))
        if not _FILE_ID_RE.fullmatch(object_id):
            raise ActionError("invalid file")
        try:
            deleted = await get_user_file_service().delete(user.sender_id, object_id)
        except RuntimeError as exc:
            raise ActionError(str(exc)) from exc
        except Exception as exc:
            logger.exception("Mini App file delete failed")
            raise ActionError(
                "the file may be only partly deleted; check Files again in a moment"
            ) from exc
        if not deleted:
            raise ActionError("file not found")
        return _ok("File deleted")

    async def _save_workout(
        self, user: MiniAppUser, args: dict[str, Any]
    ) -> dict[str, Any]:
        from blacki.features.workouts.tools import log_training_for_user

        name, sets = str(args.get("exercise", "")).strip(), args.get("sets")
        if (
            not 1 <= len(name) <= 60
            or not isinstance(sets, list)
            or not 1 <= len(sets) <= 10
        ):  # noqa: E501
            raise ActionError("invalid workout")
        clean = []
        for item in sets:
            if not isinstance(item, dict):
                raise ActionError("invalid set")
            kg, reps = item.get("kg"), item.get("reps")
            if (
                not isinstance(kg, (int, float))
                or not isinstance(reps, int)
                or not 0 <= kg <= 500
                or not 1 <= reps <= 100
            ):
                raise ActionError("sets need kg 0..500 and reps 1..100")
            clean.append({"weight_kg": float(kg), "reps": reps})
        result = await log_training_for_user(
            user.chat_user_id,
            session_type="resistance",
            exercises=[{"name": name.lower(), "sets": clean}],
            notes="Logged from the Mini App",
        )
        if result.get("status") != "success":
            raise ActionError(str(result.get("message", "could not save the workout")))
        return _ok(f"Saved {len(clean)} sets of {name}")

    # ------------------------------------------------------------ Blacki's tools

    async def tool_read(self, user: MiniAppUser, code: str) -> dict[str, Any]:
        """Answer one read request from Blacki."""
        text = code.strip()
        if text in {"", "help"}:
            return _ok(commands=_READ_COMMANDS)
        if text == "catalog":
            return _ok(catalog=reference_text())
        if text == "sources":
            return _ok(
                sources=[
                    {
                        "name": s.name,
                        "doc": s.doc,
                        "fields": list(s.fields or ["(from the template)"]),
                        "settings": {k: _param_text(p) for k, p in s.params.items()},
                    }
                    for s in SOURCES.values()
                    if s.public
                ]
            )
        if text == "pages":
            return _ok(pages=await self.store.list_pages(user.chat_user_id))
        if text == "cards":
            return _ok(cards=await self.store.list_cards(user.chat_user_id))
        if match := _READ_TARGET_RE.fullmatch(text):
            return await self._read_target(user, *match.groups())
        if match := _READ_VERSION_RE.fullmatch(text):
            row = await self.store.version_source(
                user.chat_user_id, match.group(1), int(match.group(2))
            )
            return _ok(version=row) if row else _err("version not found")
        if text.startswith("Query("):
            return await self._peek(user, text)
        return _err("unknown read command; try  help")

    async def _read_target(
        self, user: MiniAppUser, verb: str, ident: str
    ) -> dict[str, Any]:
        if verb == "card":
            card = await self.store.get_card(user.chat_user_id, ident)
            return (
                _ok(card={k: card[k] for k in ("id", "title", "source", "pinned")})
                if card
                else _err("card not found")
            )
        if verb == "history":
            return _ok(versions=await self.store.history(user.chat_user_id, ident))
        if ident in BUILTIN_PAGES:
            return _ok(
                page={
                    "id": ident,
                    "kind": "builtin",
                    "locked": True,
                    "source": builtin_source(ident),
                }
            )
        page = await self.agent_page(user, ident)
        return (
            _ok(page={k: page[k] for k in ("id", "title", "kind", "version", "source")})
            if page
            else _err("page not found")
        )

    async def _peek(self, user: MiniAppUser, text: str) -> dict[str, Any]:
        try:
            ir = compile_program(
                _wrap_peek(parse(f"peek = {text}")), keep_all_queries=True
            )  # noqa: E501
        except (LangError, CompileError) as exc:
            return _err(str(exc))
        query = ir["queries"]["peek"]
        result = await resolve(
            self._context(user, "peek"),
            query["source"],
            query["params"],
        )
        rows = result.get("rows", [])
        return {**result, "rows": rows[-20:], "row_count": len(rows)}

    async def tool_write(
        self, user: MiniAppUser, code: str, base_version: int | None
    ) -> dict[str, Any]:
        """Apply one write script from Blacki: every block saves, or none does."""
        try:
            blocks = _split_blocks(code)
        except LangError as exc:
            return {"status": "error", "errors": [str(exc)]}
        prepared: list[_PreparedBlock] = []
        pages_in_script: set[str] = set()
        for block in blocks:
            try:
                if block["command"] != "card":
                    # Allow a single explicit pin immediately after its page.
                    follows_page = (
                        block["command"] == "pin"
                        and prepared
                        and isinstance(prepared[-1].write, PageSave)
                        and prepared[-1].target == block["target"]
                    )
                    if block["target"] in pages_in_script and not follows_page:
                        raise ValueError(
                            f"page {block['target']} appears twice in one write; "
                            "combine its lines into one block"
                        )
                    pages_in_script.add(block["target"])
                prepared.append(await self._prepare_block(user, block, base_version))
                continue
            except (LangError, CompileError) as exc:
                errs = exc.errors if isinstance(exc, CompileError) else [exc]
                lines = [_shift(e, block.get("offset", 0)) for e in errs]
            except (StaleVersionError, ValueError, LookupError) as exc:
                lines = [str(exc)]
            return _not_saved(
                prepared,
                {"status": "error", "target": block.get("target"), "errors": lines},
            )
        try:
            outcomes = await self.store.apply_writes([p.write for p in prepared])
        except WriteBatchError as failed:
            failing = prepared[failed.index]
            return _not_saved(
                prepared[: failed.index],
                {
                    "status": "error",
                    "target": failing.target,
                    "errors": [str(failed.cause)],
                },  # noqa: E501
            )
        for item, outcome in zip(prepared, outcomes, strict=True):
            if item.outcome_key is not None:
                item.result[item.outcome_key] = outcome
        return _ok(results=[item.result for item in prepared])

    async def _prepare_block(
        self, user: MiniAppUser, block: dict[str, Any], base_version: int | None
    ) -> _PreparedBlock:
        """Check one block and describe its write, without writing anything."""
        owner, command = user.chat_user_id, block["command"]
        if command in {"pin", "unpin"}:
            page_id = block["target"]
            pinned = command == "pin"
            return _PreparedBlock(
                page_id,
                PagePin(owner, page_id, pinned),
                _ok(target=page_id, pinned=pinned),
            )
        if command == "delete":
            page_id = block["target"]
            if page_id in BUILTIN_PAGES or page_id == AGENT_HOME_PAGE:
                raise ValueError(f"{page_id} can't be deleted")
            return _PreparedBlock(
                page_id, PageDelete(owner, page_id), _ok("deleted", target=page_id)
            )
        if command == "move":
            page_id = block["target"]
            return _PreparedBlock(
                page_id,
                PageMove(owner, page_id, block["position"]),
                _ok("moved", target=page_id),
            )
        if command == "revert":
            page_id, version = block["target"], block["version"]
            row = await self.store.version_source(owner, page_id, version)
            if row is None:
                raise LookupError(f"{page_id} has no version {version}")
            ir = compile_program(parse(row["source"]))
            write = PageSave(
                owner,
                page_id,
                ir["title"],
                row["source"],
                ir,
                base_version,
                "blacki",
                f"revert to {version}",
            )
            return _PreparedBlock(page_id, write, _ok(target=page_id), "version")
        if command == "card":
            program = parse(block["body"])
            if block.get("title"):
                _retitle(program, block["title"])
            ir = compile_program(program, kind="card")
            await self._check_templates(user, ir)
            res = _ok(target="card", title=ir["title"])
            if ir.get("unused"):
                res["warning"] = "not shown on the card: " + ", ".join(ir["unused"])
            return _PreparedBlock(
                "card",
                CardCreate(owner, ir["title"], program.to_source(), ir),
                res,
                "card_id",  # noqa: E501
            )
        page_id = block["target"]
        if page_id in BUILTIN_PAGES:
            raise ValueError(f"{page_id} is a built-in page and can't be edited")
        existing = await self.agent_page(user, page_id)
        if existing is not None and existing["version"] > 0 and base_version is None:
            raise ValueError(
                f"page {page_id} exists at version {existing['version']}; read it and pass base_version"  # noqa: E501
            )
        program = (
            Program()
            if existing is None or block["replace"]
            else parse(existing["source"])
        )
        incoming = parse(block["body"]) if block["body"].strip() else Program()
        for key in incoming.order:
            program.set(incoming.statements[key])
        for name in block["remove"]:
            if not program.remove(name):
                raise ValueError(f"there is no line named {name} to remove")
        if block.get("title"):
            _retitle(program, block["title"])
        source = program.to_source()
        ir = compile_program(parse(source))
        await self._check_templates(user, ir)
        expected = (
            (existing["version"] if existing else 0)
            if base_version is None
            else base_version
        )  # noqa: E501
        write = PageSave(
            owner,
            page_id,
            ir["title"],
            source,
            ir,
            expected,
            "blacki",
            block.get("note"),
        )
        res = _ok(target=page_id, title=ir["title"])
        if ir.get("unused"):
            res["warning"] = "not shown on the page: " + ", ".join(ir["unused"])
        return _PreparedBlock(page_id, write, res, "version")

    async def _template_type(self, user: MiniAppUser, name: str) -> str | None:
        """Return a saved template's upper-case query type, if it exists."""
        async with self.container.conn.execute(
            "SELECT query_type FROM saved_query_templates WHERE user_id = ? AND template_name = ?",  # noqa: E501
            (user.chat_user_id, name),
        ) as cursor:
            row = await cursor.fetchone()
        return None if row is None else str(row[0]).upper()

    async def _check_templates(self, user: MiniAppUser, ir: dict[str, Any]) -> None:
        """@Log needs an existing INSERT template and tracker reads a SELECT one."""
        needed = [
            (q["params"]["template"], "SELECT")
            for q in ir.get("queries", {}).values()
            if q["source"] == "tracker"
        ] + [
            (a["args"]["template"], "INSERT")
            for a in _walk_actions(ir.get("root"))
            if a.get("a") == "Log"
        ]
        if not needed:
            return
        await self.container.declarative_db_storage.initialize()
        for name, kind in needed:
            if await self._template_type(user, name) != kind:
                raise ValueError(
                    f"template {name!r} must exist and be a {kind} template"
                )


async def _mutate_meal(
    owner: str, meal_id: int, message: str, **changes: Any
) -> dict[str, Any]:
    from blacki.features.meals.service import get_meal_service

    try:
        _, status = await get_meal_service().mutate(
            owner, private=True, entry_id=meal_id, **changes
        )
    except ValueError as exc:
        raise ActionError(str(exc)) from exc
    return _ok(message, sync=status)


def _param_text(p: Any) -> str:
    if p.kind == "enum":
        return "one of " + ", ".join(p.options)
    if p.kind == "int":
        return f"whole number {p.min}..{p.max}, default {p.default}"
    return "lowercase name"


def _wrap_peek(program: Program) -> Program:
    """Wrap a lone Query so it compiles: root = Page("peek", [])."""
    wrapper = parse('root = Page("peek", [])')
    for key in program.order:
        wrapper.set(program.statements[key])
    return wrapper


def _walk_actions(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if "a" in node and "args" in node:
            found.append(node)
        for value in node.values():
            found += _walk_actions(value)
    elif isinstance(node, list):
        for item in node:
            found += _walk_actions(item)
    return found


def _retitle(program: Program, title: str) -> None:
    root = program.statements.get("root")
    if root is None or not isinstance(root.expr, Call) or root.expr.name != "Page":
        return
    args = list(root.expr.args)
    if args:
        args[0] = Literal(root.line, title)
    program.set(
        Statement(
            "root", Call(root.line, "Page", tuple(args), root.expr.kwargs), root.line
        )  # noqa: E501
    )


def _shift(error: LangError, offset: int) -> str:
    return (
        f"line {error.line + offset}: {error.message}" if error.line else error.message
    )


_COMMAND = re.compile(
    r"^(?:(page)\s+([a-z][a-z0-9-]{1,31})(?:\s+\"([^\"]{1,60})\")?(\s+replace)?"
    r"|(card)(?:\s+\"([^\"]{1,60})\")?"
    r"|(remove)\s+([A-Za-z_][A-Za-z0-9_\s,$]*)"
    r"|(delete)\s+page\s+([a-z][a-z0-9-]{1,31})"
    r"|(revert)\s+([a-z][a-z0-9-]{1,31})\s+to\s+(\d{1,4})"
    r"|(move)\s+([a-z][a-z0-9-]{1,31})\s+to\s+(\d{1,3})"
    r"|(note)\s+\"([^\"]{1,120})\")\s*$"
)


@dataclass
class _PreparedBlock:
    """A checked block waiting for the batch commit."""

    target: Any
    write: StoreWrite
    result: dict[str, Any]
    outcome_key: str | None = None


def _not_saved(
    earlier: list[_PreparedBlock], failure: dict[str, Any]
) -> dict[str, Any]:
    """Report a rejected script: earlier blocks were checked but not written."""
    return {
        "status": "error",
        "saved": False,
        "results": [{"status": "not_saved", "target": item.target} for item in earlier]
        + [failure],
        "message": "nothing was saved; fix the error and send the whole script again",
    }


def _split_blocks(code: str) -> list[dict[str, Any]]:
    """Split a write script into command blocks."""
    blocks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    body: list[str] = []

    def close() -> None:
        if current is not None:
            current["body"] = "\n".join(body)
            blocks.append(current)

    for index, raw in enumerate(code.splitlines()):
        line = raw.strip()
        if pin := re.fullmatch(r"(pin|unpin)\s+page\s+([a-z][a-z0-9-]{1,31})", line):
            close()
            current, body = None, []
            blocks.append({"command": pin[1], "target": pin[2]})
            continue
        match = (
            _COMMAND.match(line) if line and "=" not in line.split("#", 1)[0] else None
        )
        if match is None:
            if current is None:
                if line and not line.startswith("#"):
                    raise LangError(
                        'start with a command such as  page recovery "Recovery"  or  card "Title"',  # noqa: E501
                        index + 1,
                    )
                continue
            body.append(raw)
            continue
        g = match.groups()
        if g[0]:
            close()
            current, body = (
                {
                    "command": "page",
                    "target": g[1],
                    "title": g[2],
                    "replace": bool(g[3]),
                    "remove": [],
                    "offset": index + 1,
                },
                [],
            )
        elif g[4]:
            close()
            current, body = (
                {
                    "command": "card",
                    "target": "card",
                    "title": g[5],
                    "remove": [],
                    "offset": index + 1,
                },  # noqa: E501
                [],
            )
        elif g[6]:
            if current is None or current["command"] != "page":
                raise LangError("remove belongs inside a page block", index + 1)
            current["remove"].extend(n for n in re.split(r"[\s,]+", g[7]) if n)
        elif g[8] or g[10] or g[13]:
            close()
            current, body = None, []
            if g[8]:
                blocks.append({"command": "delete", "target": g[9]})
            elif g[10]:
                blocks.append(
                    {"command": "revert", "target": g[11], "version": int(g[12])}
                )  # noqa: E501
            else:
                blocks.append(
                    {"command": "move", "target": g[14], "position": int(g[15])}
                )  # noqa: E501
        else:
            if current is None:
                raise LangError("note belongs inside a page block", index + 1)
            current["note"] = g[17]
    close()
    if not blocks:
        raise LangError(
            'nothing to do; start with  page <id> "Title"  or  card "Title"'
        )
    return blocks


_service: MiniAppService | None = None


def get_miniapp_service() -> MiniAppService:
    global _service
    if _service is None:
        container = get_container()
        _service = MiniAppService(container, container.miniapp_store)
    return _service


def reset_miniapp_service() -> None:
    global _service
    _service = None
    hooks.control_bot_id = None
    hooks.source_settings = SourceSettings()
