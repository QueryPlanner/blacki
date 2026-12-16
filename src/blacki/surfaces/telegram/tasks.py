"""Short private task checkpoints. Nothing here grants authority to act."""

import re
import time
from dataclasses import dataclass
from typing import Any, cast

from blacki.core.storage.base import SqlStorage

from .prices import USAGE, amount, valid_item
from .private_skills import HELP as SKILL_HELP
from .private_skills import manage
from .quiet import GUIDE as QUIET_GUIDE
from .quiet import configure


@dataclass(frozen=True)
class Owner:
    bot: str
    chat: int
    topic: int = 0

    @property
    def key(self) -> tuple[str, int, int]:
        return self.bot, self.chat, self.topic


HELP = (
    "/task new <short goal>\n/task show ID\n"
    "/task checkpoint ID VERSION result | next step | optional decision\n"
    "/task block ID VERSION sandbox|integration\n"
    "/task pause|resume|complete|cancel|delete ID VERSION\n"
    "Use short labels only. No secrets or copied content."
)
STALE = "Task unavailable or version changed. Check /task."
BLOCKED = {
    "sandbox": "Sandbox expired. Restore the source before continuing.",
    "integration": "Integration unavailable. Reconnect before continuing.",
}
STATES = {
    "pause": ("paused", {"active", "blocked"}),
    "resume": ("active", {"paused", "blocked"}),
    "complete": ("completed", {"active"}),
    "cancel": ("cancelled", {"paused", "blocked", "active"}),
}


def command_guide() -> str:
    """Share canonical command syntax without granting the model any actions."""
    return f"""<private_telegram_commands>
These commands are available in the owner's private Telegram chat.
Explain or preview the exact command as text. Only a direct user command
executes it. Never claim a preview changed anything. Use the current ID and
version shown by the bot, or placeholders when unknown.

{HELP}
Use /task latest or "Where did we leave off?" for the last open checkpoint.
Example: /task checkpoint 7 v3 Totals verified | Compare | Approve?

{USAGE}

Quiet hours hold routine price alerts only. Urgent watches and ordinary
reminders are unaffected. Use the local start, end and IANA time zone.
{QUIET_GUIDE}

Private skills are reusable watch templates. Inspect the current version
first, then approve that version explicitly. Using a skill only previews a watch.
{SKILL_HELP}
</private_telegram_commands>"""


def label(value: str) -> bool:
    """Reject pasted multi-line data, addresses, paths and token-like values."""
    return bool(
        re.fullmatch(r"[\w ,?()\-]{1,96}", value)
        and not re.search(
            r"(?i)(?:\b(?:password|secret|credential|token|bearer|api[_ -]?key|"
            r"subject|from|sent|transcript|attachment)\b|sk-|gh[pousr]_|"
            r"[\w-]{20,}|\d{8})",
            value,
        )
    )


def describe(row: dict[str, Any]) -> str:
    return (
        f"Task {row['id']} v{row['version']} · {row['status']} · {row['goal']}\n"
        f"Last result: {row['result'] or 'None recorded'}\n"
        f"Next: {row['step'] or 'Set a checkpoint'}\n"
        f"Decision: {row['decision'] or 'None'}"
    )


def number(s: str) -> int:
    return int(s) if re.fullmatch(r"[1-9][0-9]{0,14}", s) else 0


class Tasks(SqlStorage):
    async def _create_tables(self) -> None:
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS private_tasks(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bot TEXT NOT NULL, chat INTEGER NOT NULL, topic INTEGER NOT NULL,
                goal TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'active',
                result TEXT NOT NULL DEFAULT '', step TEXT NOT NULL DEFAULT '',
                decision TEXT NOT NULL DEFAULT '',
                updated REAL NOT NULL DEFAULT (unixepoch())
            )
        """)
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS owner_tasks ON private_tasks(bot,chat,topic)"
        )

        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS price_watches(
                task INTEGER PRIMARY KEY REFERENCES private_tasks(id) ON DELETE CASCADE,
                item TEXT NOT NULL, currency TEXT NOT NULL, threshold TEXT NOT NULL,
                cadence INTEGER NOT NULL, budget INTEGER NOT NULL,
                due INTEGER NOT NULL, deadline INTEGER NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, matched INTEGER NOT NULL DEFAULT 0
            )
        """)
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS next_price ON price_watches(due)"
        )
        await self._ensure_columns(
            "price_watches", {"urgent": "INTEGER NOT NULL DEFAULT 0"}
        )
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS quiet_hours(
                bot TEXT NOT NULL,chat INTEGER NOT NULL,
                start TEXT NOT NULL,end TEXT NOT NULL,zone TEXT NOT NULL,
                PRIMARY KEY(bot,chat)
            )
        """)
        await self._ensure_columns(
            "price_watches", {"suggested": "INTEGER NOT NULL DEFAULT 0"}
        )
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS private_procedures(
                source INTEGER PRIMARY KEY, bot TEXT NOT NULL,
                chat INTEGER NOT NULL, topic INTEGER NOT NULL,
                kind TEXT NOT NULL, minutes INTEGER NOT NULL, checks INTEGER NOT NULL,
                body TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'pending',
                version INTEGER NOT NULL DEFAULT 1, preview INTEGER NOT NULL DEFAULT 0
            )
        """)

    async def cleanup(self) -> None:
        """Run the existing closed-task retention policy from maintenance only."""
        await self._execute_write(
            "DELETE FROM private_tasks WHERE status IN "
            "('cancelled','completed','expired','exhausted') "
            "AND updated < unixepoch()-2592000"
        )

    async def read(self, owner: Owner, task: int) -> dict[str, Any] | None:
        return await self._fetch_one(
            "SELECT * FROM private_tasks WHERE bot=? AND chat=? AND topic=? AND id=?",
            (*owner.key, task),
        )

    async def linked(
        self, owner: Owner | None, linked_id: int, requested: int
    ) -> dict[str, Any] | None:
        """A scheduler's trusted link cannot be replaced by model input."""
        if owner is None or linked_id != requested:
            return None
        return await self.read(owner, linked_id)

    async def create_watch(self, owner: Owner, command: str, now: int) -> str:
        args = command.split()
        if len(args) != 7:
            return USAGE
        _, item, currency, op, limit, period, total = args
        cadence = number(period) * 60
        budget = number(total)
        if not (
            op == "below"
            and valid_item(item, currency)
            and amount(limit)
            and 60 <= cadence <= 86400
            and 1 <= budget <= 90
        ):
            return USAGE
        goal = f"{item} below {currency} {limit}"
        step = f"Check every {period} min, at most {budget} attempts. Alert once."
        async with self._transaction("BEGIN IMMEDIATE"):
            task = await self._execute(
                "INSERT INTO private_tasks(bot,chat,topic,goal,step) VALUES(?,?,?,?,?)",
                (*owner.key, goal, step),
                use_lock=False,
            )
            await self._conn.execute(
                "INSERT INTO price_watches(task,item,currency,threshold,cadence,"
                "budget,due,deadline) VALUES(?,?,?,?,?,?,?,?)",
                (
                    task,
                    item,
                    currency,
                    limit,
                    cadence,
                    budget,
                    now,
                    now + cadence * budget,
                ),
            )
        return f"Task {task} v1 · {goal}\n{step}"

    async def command(self, owner: Owner, command: str) -> str:
        if command.partition(" ")[0] == "/watch":
            return await self.create_watch(owner, command, int(time.time()))
        async with self._transaction("BEGIN IMMEDIATE"):
            if command.partition(" ")[0] == "/skill":
                return await manage(self, owner, command)
            if command.partition(" ")[0] == "/quiet":
                return await configure(self, owner, command)
            return await self._apply(owner, command)

    async def _apply(self, owner: Owner, command: str) -> str:
        _, _, args = command.strip().partition(" ")
        action, _, tail = args.strip().partition(" ")
        tail = tail.strip()
        if action in ("", "latest"):
            if action == "latest":
                last = await self._fetch_one(
                    "SELECT * FROM private_tasks WHERE bot=? AND chat=? AND topic=? "
                    "AND status IN ('active','blocked','paused') "
                    "ORDER BY updated DESC,id DESC LIMIT 1",
                    owner.key,
                )
                return describe(last) if last else HELP
            rows = await self._fetch_all(
                "SELECT id,version,status,goal FROM private_tasks "
                "WHERE bot=? AND chat=? AND topic=? ORDER BY id DESC LIMIT 20",
                owner.key,
            )
            return (
                "\n".join(
                    f"{r['id']} v{r['version']} · {r['status']} · {r['goal']}"
                    for r in rows
                )
                + "\n"
                + HELP
            )
        # Multiple checkpoints can arrive during one SQLite clock tick.
        stamp = await self._fetch_all(
            "SELECT MAX(unixepoch(),COALESCE(MAX(updated),0)+0.001) AS tick "
            "FROM private_tasks WHERE bot=? AND chat=? AND topic=?",
            owner.key,
        )
        tick = stamp[0]["tick"]
        if action == "new" and label(tail):
            task = await self._execute(
                "INSERT INTO private_tasks(bot,chat,topic,goal,updated) "
                "VALUES(?,?,?,?,?)",
                (*owner.key, tail, tick),
                use_lock=False,
            )
        else:
            raw, _, rest = tail.partition(" ")
            v, _, data = rest.strip().partition(" ")
            task = number(raw)
            row = await self.read(owner, task)
            if not row:
                return STALE
            if action == "show":
                return describe(row)
            if number(v.removeprefix("v")) != row["version"]:
                return STALE
            if action == "delete" and not data:
                await self._conn.execute(
                    "DELETE FROM private_tasks WHERE id=?", (task,)
                )
                return "Task deleted."
            if action in {"checkpoint", "block", "complete"} and await self._fetch_one(
                "SELECT 1 FROM price_watches WHERE task=?", (task,)
            ):
                return "Only a verified check can update this watch."
            status = row["status"]
            result, step, decision = row["result"], row["step"], row["decision"]
            if action == "checkpoint" and status == "active":
                fields = [part.strip() for part in data.split("|")]
                if len(fields) not in (2, 3) or not all(map(label, fields)):
                    return HELP
                result, step, decision = (fields + [""])[:3]
            elif action == "block" and status == "active" and data in BLOCKED:
                status, step = "blocked", BLOCKED[data]
            elif action in STATES and not data and status in STATES[action][1]:
                status = STATES[action][0]
            else:
                return HELP
            await self._conn.execute(
                "UPDATE private_tasks SET version=version+1,"
                "updated=?,"
                "status=?,result=?,step=?,decision=? WHERE id=?",
                (tick, status, result, step, decision, task),
            )
        saved = await self.read(owner, task)
        return describe(cast(dict[str, Any], saved))
