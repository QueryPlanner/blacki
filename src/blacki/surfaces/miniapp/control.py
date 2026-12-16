"""Private, on-demand Telegram activity. Never a model-visible page source."""

from __future__ import annotations

from typing import Any

from blacki.container import AppContainer
from blacki.surfaces.telegram.tasks import Owner

from .sources import MiniAppUser


async def control_snapshot(
    container: AppContainer, user: MiniAppUser, bot_id: str
) -> dict[str, Any]:
    """Read a bounded snapshot of the main private chat, excluding all topics.

    Telegram's Mini App signature authenticates an individual, not a topic.
    Do not look up legacy reminders by chat name alone, read ADK transcripts,
    mark private skills as previewed or expose outgoing message bodies.
    """
    owner = Owner(bot_id, user.telegram_user_id)

    async def rows(sql: str, *args: str | int) -> list[dict[str, Any]]:
        async with container.conn.execute(sql, args) as cursor:
            return [dict(row) for row in await cursor.fetchall()]

    # The scheduler and task manager share this connection and lock. Never
    # read their in-flight, potentially uncommitted multi-statement changes.
    async with container.lock:
        tasks = await rows(
            """
            SELECT t.id,t.version,t.status,t.goal,t.result,t.step,t.decision,
                   w.due,w.deadline,w.attempts,w.budget
            FROM private_tasks t LEFT JOIN price_watches w ON w.task=t.id
            WHERE t.bot=? AND t.chat=? AND t.topic=?
              AND t.status IN ('active','blocked','paused','expired','exhausted')
            ORDER BY (t.status='blocked' OR t.decision!='') DESC,
                     t.status='active' DESC, t.updated DESC, t.id DESC
            LIMIT 30
            """,
            *owner.key,
        )
        skills = await rows(
            """
            SELECT source,version,kind,minutes,checks FROM private_procedures
            WHERE bot=? AND chat=? AND topic=? AND state='pending'
            ORDER BY source DESC LIMIT 20
            """,
            *owner.key,
        )
        reminders = await rows(
            """
            SELECT id,substr(message,1,160) AS message,trigger_time,
                   recurrence_text,timezone_name
            FROM reminders r
            WHERE user_id=? AND private_telegram=1 AND is_sent=0
              AND recurrence_rule IS NOT NULL
              AND NOT EXISTS (
                SELECT 1 FROM reminder_runs s
                WHERE s.reminder_id=r.id AND s.trigger_time=r.trigger_time
              )
            ORDER BY trigger_time,id LIMIT 30
            """,
            user.chat_user_id,
        )
        failures = await rows(
            """
            SELECT r.id,substr(r.message,1,160) AS message,s.trigger_time,s.state
            FROM reminders r JOIN reminder_runs s ON s.reminder_id=r.id
            WHERE r.user_id=? AND r.private_telegram=1
              AND s.state IN (
                'failed','unknown','uncertain','expired','exhausted','denied'
              )
              AND s.created >= unixepoch()-604800
            ORDER BY s.created DESC,s.trigger_time DESC LIMIT 20
            """,
            user.chat_user_id,
        )
        deliveries = await rows(
            """
            SELECT state,COUNT(*) AS total FROM telegram_outbox
            WHERE bot=? AND chat=? AND COALESCE(topic,0)=?
              AND event NOT LIKE 'reminder:%'
              AND state IN ('failed','unknown','expired','exhausted','denied')
            GROUP BY state
            """,
            *owner.key,
        )
    return {
        "tasks": tasks,
        "skills": skills,
        "reminders": reminders,
        "failures": failures,
        "deliveries": deliveries,
    }
