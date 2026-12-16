"""Owner-approved text templates. There is no code loader or tool registration."""

from typing import TYPE_CHECKING, Any

from blacki.core.storage.base import SqlStorage

from .prices import amount, valid_item

if TYPE_CHECKING:
    from .tasks import Owner

HELP = (
    "Use /skill show ID before approval.\n"
    "/skill approve|reject|disable|delete ID VERSION\n"
    "/skill revise ID VERSION daily|hourly\n"
    "/skill use ID ITEM INR LIMIT to preview a new watch."
)
DENIED = "No matching approved procedure in this topic."
STALE = "Unknown skill or version. Check /skill."
PERIODS = {"daily": (1440, 14), "hourly": (60, 24)}


def template(kind: str, minutes: int, checks: int) -> str:
    source = "App Store ID" if kind == "app" else "BTC or ETH"
    return (
        f"Choose {source}, [currency] and [limit]. "
        f"Read the matching price every {minutes} min for up to {checks} checks. "
        "Ignore missing prices. Alert once below [limit], then stop.\n"
        f"/watch [item] [currency] below [limit] {minutes} {checks}"
    )


async def suggest(db: SqlStorage, task: int) -> bool:
    """Only inspect a verified, typed completion. Run in the caller's transaction."""
    row = await db._fetch_one(
        "SELECT t.bot,t.chat,t.topic,w.item,w.currency,w.cadence,w.budget "
        "FROM private_tasks t JOIN price_watches w ON w.task=t.id WHERE t.id=? "
        "AND t.status='completed' AND w.matched=1 AND w.suggested=0 "
        "AND w.attempts BETWEEN 1 AND w.budget AND w.budget BETWEEN 1 AND 90 "
        "AND w.cadence BETWEEN 60 AND 86400 AND w.cadence%60=0",
        (task,),
    )
    if not row or not valid_item(row["item"], row["currency"]):
        return False
    kind = "app" if row["item"].startswith("app-") else "spot"
    minutes = row["cadence"] // 60
    await db.conn.execute(
        "INSERT OR IGNORE INTO private_procedures(source,bot,chat,topic,kind,"
        "minutes,checks,body) VALUES(?,?,?,?,?,?,?,?)",
        (
            task,
            row["bot"],
            row["chat"],
            row["topic"],
            kind,
            minutes,
            row["budget"],
            template(kind, minutes, row["budget"]),
        ),
    )
    await db.conn.execute("UPDATE price_watches SET suggested=1 WHERE task=?", (task,))
    return True


async def load_approved(
    db: SqlStorage,
    owner: "Owner|None",
    source: str,
    item: str,
    currency: str,
    limit: str,
) -> str | None:
    """Render with fresh validated inputs only for an explicit matching request."""
    if not owner or not valid_item(item, currency) or not amount(limit):
        return None
    kind = "app" if item.startswith("app-") else "spot"
    row = await db._fetch_one(
        "SELECT body,minutes,checks FROM private_procedures "
        "WHERE bot=? AND chat=? AND topic=? AND CAST(source AS TEXT)=? "
        "AND state='approved' AND kind=?",
        (*owner.key, source, kind),
    )
    if not row or row["body"] != template(kind, row["minutes"], row["checks"]):
        return None
    return (
        str(row["body"])
        .replace("[item]", item)
        .replace("[currency]", currency)
        .replace("[limit]", limit)
    )


def title(row: dict[str, Any]) -> str:
    return f"{row['source']} v{row['version']} · {row['kind']} · {row['state']}"


async def manage(db: SqlStorage, owner: "Owner", command: str) -> str:
    args = command.split()[1:]
    if not args:
        rows = await db._fetch_all(
            "SELECT source,version,kind,state FROM private_procedures "
            "WHERE bot=? AND chat=? AND topic=? ORDER BY source DESC LIMIT 20",
            owner.key,
        )
        return "\n".join(map(title, rows)) + "\n" + HELP
    if len(args) < 2:
        return HELP
    action, source, *tail = args
    if action == "use":
        if len(tail) != 3:
            return HELP
        body = await load_approved(db, owner, source, tail[0], tail[1], tail[2])
        return "Preview only. Send the command to start.\n" + body if body else DENIED
    row = await db._fetch_one(
        "SELECT * FROM private_procedures WHERE bot=? AND chat=? AND topic=? "
        "AND CAST(source AS TEXT)=?",
        (*owner.key, source),
    )
    if not row:
        return STALE
    if action == "show":
        await db.conn.execute(
            "UPDATE private_procedures SET preview=version WHERE source=?", (source,)
        )
        return title(row) + "\n" + str(row["body"]) + "\n" + HELP
    if not tail or tail[0].removeprefix("v") != str(row["version"]):
        return STALE
    state = row["state"]
    if action == "revise" and len(tail) == 2 and tail[1] in PERIODS:
        minutes, checks = PERIODS[tail[1]]
        await db.conn.execute(
            "UPDATE private_procedures SET minutes=?,checks=?,body=?,state='pending',"
            "version=version+1,preview=0 WHERE source=?",
            (minutes, checks, template(row["kind"], minutes, checks), source),
        )
        return f"Revised. Review /skill show {source} before approving."
    if len(tail) != 1:
        return HELP
    if action == "delete":
        await db.conn.execute(
            "DELETE FROM private_procedures WHERE source=?", (source,)
        )
        return "Private skill deleted."
    if action == "approve" and state in {"pending", "disabled"}:
        if row["preview"] != row["version"]:
            return f"Review /skill show {source} first."
        new = "approved"
    elif action == "reject" and state == "pending":
        new = "rejected"
    elif action == "disable" and state == "approved":
        new = "disabled"
    else:
        return HELP
    await db.conn.execute(
        "UPDATE private_procedures SET state=?,version=version+1 WHERE source=?",
        (new, source),
    )
    return f"Skill {source} v{row['version'] + 1} · {new}"
