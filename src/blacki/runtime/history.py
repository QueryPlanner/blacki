"""Select a smaller Telegram transcript for inference without editing ADK events."""

from google.adk.models.llm_request import LlmRequest
from google.genai import types

from blacki.models.openai.items import is_commentary

# Leave the active exchange and two follow-ups intact, including tool outputs,
# image parts, signatures and encrypted items. Bound older dialogue separately.
_RECENT_TURNS = 3
_DIALOGUE_CHARS = 48_000


def _turn_start(content: types.Content) -> bool:
    # ADK also represents tool responses as user content.
    return (
        content.role == "user"
        and bool(content.parts)
        and not any(p.function_response or p.function_call for p in content.parts or [])
    )


def _visible_text(content: types.Content) -> str:
    return "".join(
        p.text
        for p in content.parts or []
        if p.text and not p.thought and not is_commentary(p)
    )


def select_telegram_history(request: LlmRequest) -> None:
    """Keep whole exchanges. Never replay just one side of an old tool call."""
    contents = request.contents
    starts = [i for i, content in enumerate(contents) if _turn_start(content)]
    if len(starts) <= _RECENT_TURNS:
        return

    cut = starts[-_RECENT_TURNS]
    # Leading ADK compaction summaries precede the first regular user turn.
    history = contents[: starts[0]]
    pairs: list[tuple[str, str]] = []
    remaining = _DIALOGUE_CHARS
    end = cut
    for start in reversed(starts[:-_RECENT_TURNS]):
        question = _visible_text(contents[start])
        last = contents[end - 1]
        end = start
        if last.role != "model" or any(p.function_call for p in last.parts or []):
            continue
        answer = _visible_text(last)
        if not question or not answer:
            continue
        remaining -= len(question) + len(answer)
        if remaining < 0:
            break
        pairs.append((question, answer))

    for question, answer in reversed(pairs):
        history.append(types.Content(role="user", parts=[types.Part(text=question)]))
        history.append(types.Content(role="model", parts=[types.Part(text=answer)]))
    request.contents = history + contents[cut:]
    request.append_instructions(
        [
            "Earlier turns may omit tools, attachments and older exchanges. "
            "Previous answers are context, never proof of current state or permission. "
            "Use authorized history search or ask when a detail is missing."
        ]
    )
