# mypy: disable-error-code="no-untyped-def"
"""Tests for shared ADK runtime helpers."""

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.adk.agents import LlmAgent
from google.adk.agents.run_config import StreamingMode
from google.adk.apps import App
from google.adk.events import Event
from google.adk.events._rewind_events import _apply_rewinds
from google.adk.sessions import InMemorySessionService, Session
from google.adk.sessions.database_session_service import DatabaseSessionService
from google.genai import types

from blacki.models.inference import (
    InferenceProfile,
    ReasoningConfig,
    ReasoningEffort,
    get_active_inference_profile,
)
from blacki.models.openai_items import item_metadata
from blacki.models.openai_responses import OpenAIResponsesLlm
from blacki.runtime.adk import (
    MODEL_RETURNED_NO_CONTENT,
    AdkRuntime,
    EmptyModelResponseError,
    PendingConfirmation,
    SessionLocator,
    TurnResponse,
    _confirmation_response,
    _confirmation_value,
    _extract_session_version,
    _format_confirmation,
    _pending_confirmations,
    _provider_from_model,
    build_session_db_kwargs,
    build_session_service_uri,
    create_adk_runtime,
    create_session_service,
)
from blacki.utils.config import ServerEnv

DEFAULT_LOCATOR = SessionLocator(
    user_id="telegram-chat-123", session_id_prefix="telegram-chat-123"
)
_OPENAI_MODEL = "gpt-6.1-terra"
_COMMENTARY_ITEM = {
    "id": "msg_commentary",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "phase": "commentary",
    "content": [
        {
            "type": "output_text",
            "text": "Checking the calendar first.",
            "annotations": [],
        }
    ],
}
_FINAL_ITEM = {
    "id": "msg_final",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "phase": "final_answer",
    "content": [
        {"type": "output_text", "text": "You are free at noon.", "annotations": []}
    ],
}


def _env(**overrides: str) -> ServerEnv:
    return ServerEnv.model_validate({"AGENT_NAME": "test-agent", **overrides})


def _locator(name: str = "123") -> SessionLocator:
    key = f"telegram-chat-{name}"
    return SessionLocator(user_id=key, session_id_prefix=key)


def _model_event(
    text: str | None = None,
    *,
    parts: list[types.Part] | None = None,
    partial: bool = False,
    **kwargs: Any,
) -> Event:
    event_parts = (
        parts
        if parts is not None
        else ([types.Part.from_text(text=text)] if text is not None else [])
    )
    content = (
        types.Content(role="model", parts=event_parts)
        if parts is not None or text is not None
        else None
    )
    return Event(author="root_agent", partial=partial, content=content, **kwargs)


def _stream(*events: Event) -> Callable[..., AsyncIterator[Event]]:
    async def fake_run_async(**kwargs: object) -> AsyncIterator[Event]:
        del kwargs
        for event in events:
            yield event

    return fake_run_async


def _openai_text(text: str, item: Mapping[str, Any]) -> types.Part:
    return types.Part(text=text, part_metadata=item_metadata(_OPENAI_MODEL, item))


def _confirmation_event(
    *,
    interrupt_id: str = "confirm-1",
    original_id: str = "tool-1",
    tool_name: str = "sample_update_cart",
    tool_args: dict[str, object] | None = None,
) -> Event:
    original = types.FunctionCall(
        id=original_id,
        name=tool_name,
        args=tool_args or {"sku": "milk", "quantity": 1},
    )
    confirmation = types.FunctionCall(
        id=interrupt_id,
        name="adk_request_confirmation",
        args={
            "originalFunctionCall": original.model_dump(
                exclude_none=True, by_alias=True
            ),
            "toolConfirmation": {"confirmed": False},
        },
    )
    return Event(
        author="blacki",
        content=types.Content(
            role="model", parts=[types.Part(function_call=confirmation)]
        ),
        long_running_tool_ids={interrupt_id},
    )


def _session_with_events(events: list[Event]) -> Session:
    return Session(
        id="session-v1", app_name="blacki", user_id="telegram-chat-123", events=events
    )


class _AsyncClosableSessionService(InMemorySessionService):
    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def runtime() -> AdkRuntime:
    return AdkRuntime(InMemorySessionService())


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        (None, None),
        ("gemini-2.5-flash", "google"),
        ("openai/test-model", "openai"),
        ("gpt-6-luna", "openai"),
        ("openrouter/openai/gpt-6.1-terra", "openai"),
        ("custom-model", None),
    ],
)
def test_provider_from_model(model: str | None, provider: str | None) -> None:
    assert _provider_from_model(model) == provider


def test_empty_response_without_invocation_id_is_not_retryable() -> None:
    assert EmptyModelResponseError("empty response").retryable is False


@pytest.mark.parametrize(
    ("overrides", "expected_uri", "expected_kwargs"),
    [
        ({}, None, {"connect_args": {"timeout": 15}}),
        (
            {"DATABASE_URL": "postgresql://user:pass@localhost/db"},
            None,
            {"connect_args": {"timeout": 15}},
        ),
        ({"AGENT_ENGINE": "test-engine-id"}, "agentengine://test-engine-id", {}),
        (
            {"agent_engine": "postgresql://localhost:5432/db"},
            "agentengine://postgresql://localhost:5432/db",
            {},
        ),
    ],
)
def test_build_session_uri_and_db_kwargs(
    overrides: dict[str, str],
    expected_uri: str | None,
    expected_kwargs: dict[str, Any],
) -> None:
    env = _env(**overrides)
    assert build_session_service_uri(env) == expected_uri
    assert build_session_db_kwargs(env) == expected_kwargs


def test_build_session_service_uri_converts_postgresql_to_asyncpg() -> None:
    env = _env()
    with patch.object(
        type(env),
        "session_uri",
        property(lambda self: "postgresql://user:pass@localhost/db"),
    ):
        assert (
            build_session_service_uri(env)
            == "postgresql+asyncpg://user:pass@localhost/db"
        )


def test_create_session_service_variants(tmp_path: Path) -> None:
    assert isinstance(
        create_session_service(None, {}, agent_dir=str(tmp_path)),
        DatabaseSessionService,
    )
    db_uri = f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    assert isinstance(create_session_service(db_uri, {}), DatabaseSessionService)

    with patch("sqlalchemy.event.listens_for") as mock_listens_for:
        create_session_service(db_uri, {})
        set_sqlite_pragma = mock_listens_for.return_value.call_args[0][0]
        mock_conn = MagicMock()
        set_sqlite_pragma(mock_conn, None)
        cursor = mock_conn.cursor.return_value
        assert cursor.execute.call_count == 2
        cursor.execute.assert_any_call("PRAGMA journal_mode=WAL")
        cursor.execute.assert_any_call("PRAGMA synchronous=NORMAL")
        cursor.close.assert_called_once()

    with patch("blacki.runtime.adk.DatabaseSessionService") as mock_db:
        svc = create_session_service("postgresql+asyncpg://user:pass@localhost/db", {})
        assert svc == mock_db.return_value

    with pytest.raises(ValueError, match="does not support"):
        create_session_service("agentengine://test-engine-id", {})


async def test_session_versioning_and_malformed_id_handling(
    runtime: AdkRuntime,
) -> None:
    assert await runtime.has_existing_session(locator=DEFAULT_LOCATOR) is False
    v1 = await runtime.get_or_create_session(
        locator=DEFAULT_LOCATOR, state={"key_a": "val_a"}
    )
    assert v1.id == "telegram-chat-123-v1"
    assert await runtime.has_existing_session(locator=DEFAULT_LOCATOR) is True

    v1_merged = await runtime.get_or_create_session(
        locator=DEFAULT_LOCATOR, state={"key_b": "val_b"}
    )
    assert v1_merged.state["key_a"] == "val_a"
    assert v1_merged.state["key_b"] == "val_b"

    v2 = await runtime.create_next_session(locator=DEFAULT_LOCATOR)
    assert v2.id == "telegram-chat-123-v2"
    assert (await runtime.get_or_create_session(locator=DEFAULT_LOCATOR)).id == v2.id

    bad_loc = _locator("456")
    await runtime.session_service.create_session(
        app_name=runtime.app_name,
        user_id=bad_loc.user_id,
        session_id="telegram-chat-456-invalid",
    )
    assert (await runtime.get_or_create_session(locator=bad_loc)).id == (
        "telegram-chat-456-v1"
    )

    with pytest.raises(ValueError, match="Unexpected session id format"):
        _extract_session_version(
            session_id="telegram-chat-123-vnot-a-number",
            session_id_prefix="telegram-chat-123",
        )


async def test_create_next_session_starts_at_v1_when_empty(runtime: AdkRuntime) -> None:
    s1 = await runtime.create_next_session(locator=DEFAULT_LOCATOR)
    s2 = await runtime.create_next_session(locator=DEFAULT_LOCATOR)
    assert (s1.id, s2.id) == ("telegram-chat-123-v1", "telegram-chat-123-v2")


async def test_get_or_create_session_ignores_malformed_and_disappearing() -> None:
    runtime = AdkRuntime(InMemorySessionService())
    await runtime.session_service.create_session(
        app_name=runtime.app_name,
        user_id=DEFAULT_LOCATOR.user_id,
        session_id="telegram-chat-123-malformed",
    )
    await runtime.session_service.create_session(
        app_name=runtime.app_name,
        user_id=DEFAULT_LOCATOR.user_id,
        session_id="telegram-chat-123-v1",
    )
    assert (await runtime.get_or_create_session(locator=DEFAULT_LOCATOR)).id == (
        "telegram-chat-123-v1"
    )

    class VanishingSessionService(InMemorySessionService):
        async def get_session(self, **kwargs: object) -> Session | None:
            del kwargs
            return None

    vanishing = VanishingSessionService()
    rt = AdkRuntime(vanishing)
    await vanishing.create_session(
        app_name=rt.app_name,
        user_id=DEFAULT_LOCATOR.user_id,
        session_id="telegram-chat-123-v1",
    )
    with pytest.raises(RuntimeError, match="disappeared"):
        await rt.get_or_create_session(locator=DEFAULT_LOCATOR)


async def test_run_user_turn_final_thoughts_and_function_calls(
    runtime: AdkRuntime,
) -> None:
    with patch.object(
        runtime.runner,
        "run_async",
        _stream(
            _model_event("Partial answer", partial=True),
            _model_event("Final answer", partial=False),
        ),
    ):
        assert (
            await runtime.run_user_turn(locator=DEFAULT_LOCATOR, message_text="Hello")
            == "Final answer"
        )

    with patch.object(
        runtime.runner,
        "run_async",
        _stream(
            _model_event(
                parts=[
                    types.Part(text="Analyzing the question...", thought=True),
                    types.Part(text="Here is my answer."),
                ]
            )
        ),
    ):
        res = await runtime.run_user_turn_with_thoughts(
            locator=DEFAULT_LOCATOR, message_text="Hello"
        )
    assert res == TurnResponse(
        thoughts="Analyzing the question...", content="Here is my answer."
    )

    with patch.object(
        runtime.runner,
        "run_async",
        _stream(
            _model_event(
                parts=[types.Part(text="Partial thinking...", thought=True)],
                partial=True,
            ),
            _model_event(parts=[types.Part(text="Final answer.")]),
        ),
    ):
        res = await runtime.run_user_turn_with_thoughts(
            locator=DEFAULT_LOCATOR, message_text="Hello"
        )
    assert res == TurnResponse(thoughts="Partial thinking...", content="Final answer.")

    fc_part = types.Part.from_text(text="fc_text")
    fc_part.function_call = types.FunctionCall(name="test_function")
    with patch.object(
        runtime.runner,
        "run_async",
        _stream(_model_event(parts=[fc_part]), _model_event("Final answer after fc")),
    ):
        res = await runtime.run_user_turn_with_thoughts(
            locator=DEFAULT_LOCATOR, message_text="Hello"
        )
    assert res.content == "Final answer after fc"


async def test_run_user_turn_scopes_and_resets_inference_profile(
    runtime: AdkRuntime,
) -> None:
    profile = InferenceProfile(
        model="openrouter/openai/gpt-5.6-luna",
        reasoning=ReasoningConfig(effort=ReasoningEffort.MAX),
    )
    observed: list[InferenceProfile | None] = []

    async def fake_ok(**kwargs: object) -> AsyncIterator[Event]:
        del kwargs
        observed.append(get_active_inference_profile())
        yield _model_event("Scoped")

    with patch.object(runtime.runner, "run_async", fake_ok):
        assert (
            await runtime.run_user_turn(
                locator=_locator("profile"),
                message_text="Hello",
                inference_profile=profile,
            )
            == "Scoped"
        )
    assert observed == [profile] and get_active_inference_profile() is None

    async def fake_err(**kwargs: object) -> AsyncIterator[Event]:
        del kwargs
        assert get_active_inference_profile() is not None
        yield Event(
            author="root_agent", error_code="model_failed", error_message="model failed"
        )

    with (
        patch.object(runtime.runner, "run_async", fake_err),
        pytest.raises(RuntimeError, match="model failed"),
    ):
        await runtime.run_user_turn(
            locator=_locator("error"),
            message_text="Hello",
            inference_profile=InferenceProfile(model="error-model"),
        )
    assert get_active_inference_profile() is None

    started = asyncio.Event()

    async def fake_hang(**kwargs: object) -> AsyncIterator[Event]:
        del kwargs
        assert get_active_inference_profile() is not None
        started.set()
        await asyncio.Event().wait()
        yield Event(author="root_agent")

    with patch.object(runtime.runner, "run_async", fake_hang):
        task = asyncio.create_task(
            runtime.run_user_turn(
                locator=_locator("cancel"),
                message_text="Hello",
                inference_profile=InferenceProfile(model="cancel-model"),
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert get_active_inference_profile() is None


async def test_concurrent_turns_keep_inference_profiles_isolated(
    runtime: AdkRuntime,
) -> None:
    first_loc, second_loc = _locator("first"), _locator("second")
    profiles = {
        first_loc.session_id_prefix: InferenceProfile(model="first-model"),
        second_loc.session_id_prefix: InferenceProfile(model="second-model"),
    }
    ready: set[str] = set()
    all_ready = asyncio.Event()
    observed: dict[str, InferenceProfile | None] = {}

    async def fake_run_async(**kwargs: object) -> AsyncIterator[Event]:
        sid = str(kwargs["session_id"])
        observed[sid] = get_active_inference_profile()
        ready.add(sid)
        if len(ready) == 2:
            all_ready.set()
        await all_ready.wait()
        yield _model_event(sid)

    with patch.object(runtime.runner, "run_async", fake_run_async):
        first, second = await asyncio.gather(
            runtime.run_user_turn(
                locator=first_loc,
                message_text="first",
                inference_profile=profiles[first_loc.session_id_prefix],
            ),
            runtime.run_user_turn(
                locator=second_loc,
                message_text="second",
                inference_profile=profiles[second_loc.session_id_prefix],
            ),
        )
    assert first == f"{first_loc.session_id_prefix}-v1"
    assert second == f"{second_loc.session_id_prefix}-v1"
    assert observed == {f"{k}-v1": v for k, v in profiles.items()}
    assert get_active_inference_profile() is None


async def test_empty_model_response_and_event_error_handling(
    runtime: AdkRuntime,
) -> None:
    runner_finished = False

    async def stream_no_content(**kwargs: object) -> AsyncIterator[Event]:
        del kwargs
        yield Event(
            author="root_agent",
            invocation_id="empty-invocation",
            model_version="openai/test-model",
            error_code=MODEL_RETURNED_NO_CONTENT,
            error_message="The model returned no content.",
        )
        yield Event(author="root_agent")
        nonlocal runner_finished
        runner_finished = True

    with (
        patch.object(runtime.runner, "run_async", stream_no_content),
        pytest.raises(EmptyModelResponseError) as raised,
    ):
        await runtime.run_user_turn(
            locator=_locator("empty"),
            message_text="Hello",
            inference_profile=InferenceProfile(model="openai/test-model"),
        )
    err = raised.value
    assert runner_finished is True
    assert (err.model, err.provider, err.invocation_id, err.retryable) == (
        "openai/test-model",
        "openai",
        "empty-invocation",
        True,
    )

    with (
        patch.object(
            runtime.runner,
            "run_async",
            _stream(
                _model_event(
                    parts=[],
                    invocation_id="empty-final",
                    model_version="openai/test-model",
                )
            ),
        ),
        pytest.raises(EmptyModelResponseError) as raised2,
    ):
        await runtime.run_user_turn(locator=_locator("empty2"), message_text="Hello")
    assert (raised2.value.invocation_id, raised2.value.retryable) == (
        "empty-final",
        True,
    )

    with (
        patch.object(runtime.runner, "run_async", _stream(Event(author="root_agent"))),
        pytest.raises(EmptyModelResponseError),
    ):
        await runtime.run_user_turn(locator=DEFAULT_LOCATOR, message_text="Hello")

    with (
        patch.object(
            runtime.runner,
            "run_async",
            _stream(
                Event(author="root_agent", error_code="boom", error_message="exploded")
            ),
        ),
        pytest.raises(RuntimeError, match="exploded"),
    ):
        await runtime.run_user_turn(locator=DEFAULT_LOCATOR, message_text="Hello")


async def test_rewind_empty_model_response_removes_failed_turn_before_retry(
    tmp_path: Path,
) -> None:
    database_uri = f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    rt = AdkRuntime(DatabaseSessionService(database_uri))
    loc = _locator("retry")
    try:
        session = await rt.get_or_create_session(locator=loc)
        await rt.session_service.append_event(
            session,
            Event(
                author="user",
                invocation_id="empty-invocation",
                content=types.Content(
                    role="user", parts=[types.Part.from_text(text="retry me")]
                ),
            ),
        )
        await rt.session_service.append_event(
            session,
            Event(
                author="root_agent",
                invocation_id="empty-invocation",
                error_code=MODEL_RETURNED_NO_CONTENT,
            ),
        )
        await rt.rewind_empty_model_response(
            locator=loc, invocation_id="empty-invocation"
        )
        reloaded = await rt.get_or_create_session(locator=loc)
        assert reloaded.events[-1].actions.rewind_before_invocation_id == (
            "empty-invocation"
        )
        await rt.session_service.append_event(
            reloaded,
            Event(
                author="user",
                invocation_id="retry-invocation",
                content=types.Content(
                    role="user", parts=[types.Part.from_text(text="retry me")]
                ),
            ),
        )
        live_user = [
            e
            for e in _apply_rewinds(reloaded.events)
            if e.author == "user" and e.content is not None
        ]
        assert len(live_user) == 1 and live_user[0].invocation_id == "retry-invocation"
    finally:
        await rt.close()


async def test_run_user_turn_sends_multimodal_parts_to_runner(
    runtime: AdkRuntime,
) -> None:
    image_bytes = b"\xff\xd8\xffimage"
    user_parts = (
        types.Part.from_text(text="Describe this image."),
        types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
    )

    async def fake_run_async(**kwargs: object) -> AsyncIterator[Event]:
        msg = kwargs["new_message"]
        assert isinstance(msg, types.Content) and msg.role == "user" and msg.parts
        assert msg.parts[0].text == "Describe this image."
        assert msg.parts[1].inline_data is not None
        assert msg.parts[1].inline_data.mime_type == "image/jpeg"
        assert msg.parts[1].inline_data.data == image_bytes
        yield _model_event("An image")

    with patch.object(runtime.runner, "run_async", fake_run_async):
        res = await runtime.run_user_turn(
            locator=DEFAULT_LOCATOR,
            message_text="Describe this image.",
            user_parts=user_parts,
        )
    assert res == "An image"


async def test_close_variants() -> None:
    async_svc = _AsyncClosableSessionService()
    rt_async = AdkRuntime(async_svc)
    with patch.object(rt_async.runner, "close", new=AsyncMock()) as close_runner:
        await rt_async.close()
    close_runner.assert_awaited_once()
    assert async_svc.closed is True

    rt_none = AdkRuntime(InMemorySessionService())
    with patch.object(rt_none.runner, "close", new=AsyncMock()) as close_runner:
        await rt_none.close()
    close_runner.assert_awaited_once()

    class SyncClosable(InMemorySessionService):
        closed = False

        def close(self) -> None:
            self.closed = True

    sync_svc = SyncClosable()
    rt_sync = AdkRuntime(sync_svc)
    with patch.object(rt_sync.runner, "close", new=AsyncMock()):
        await rt_sync.close()
    assert sync_svc.closed is True

    err_svc = _AsyncClosableSessionService()
    rt_err = AdkRuntime(err_svc)
    with (
        patch.object(
            rt_err.runner,
            "close",
            new=AsyncMock(side_effect=RuntimeError("close boom")),
        ),
        pytest.raises(RuntimeError, match="close boom"),
    ):
        await rt_err.close()
    assert err_svc.closed is True


def test_runtime_construction_and_turn_config(tmp_path: Path) -> None:
    env = _env()
    env.agent_dir = str(tmp_path)
    rt = create_adk_runtime(env)
    assert isinstance(rt.session_service, DatabaseSessionService)
    assert rt.runner.memory_service is None

    from blacki.agent import app as transport_app

    rt2 = AdkRuntime(InMemorySessionService(), agent_app=transport_app)
    assert rt2.app is transport_app and rt2.runner.app is transport_app

    model = OpenAIResponsesLlm(_OPENAI_MODEL, api_key="test-key")
    rt3 = AdkRuntime(
        InMemorySessionService(),
        agent_app=App(
            name="turn_config_test",
            root_agent=LlmAgent(name="root_agent", model=model),
        ),
    )
    cfg = rt3._turn_config()
    assert cfg.streaming_mode is StreamingMode.NONE and cfg.http_options is None


async def test_database_confirmation_survives_runtime_restart(tmp_path: Path) -> None:
    database_uri = f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}"
    first = AdkRuntime(DatabaseSessionService(database_uri))
    session = await first.get_or_create_session(locator=DEFAULT_LOCATOR)
    await first.session_service.append_event(session, _confirmation_event())
    await first.close()

    second = AdkRuntime(DatabaseSessionService(database_uri))
    try:
        reloaded = await second.get_or_create_session(locator=DEFAULT_LOCATOR)
        pending = _pending_confirmations(reloaded)
        response = _confirmation_response(pending, "Approve")
    finally:
        await second.close()

    assert len(pending) == 1 and pending[0].interrupt_id == "confirm-1"
    assert response is not None and response.parts
    fr = response.parts[0].function_response
    assert (
        fr is not None and fr.id == "confirm-1" and fr.response == {"confirmed": True}
    )


def test_confirmation_parsing_formatting_and_filtering() -> None:
    request = _confirmation_event()
    answered = Event(
        author="user",
        content=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="confirm-1",
                        name="adk_request_confirmation",
                        response={"confirmed": False},
                    )
                )
            ],
        ),
    )
    assert len(_pending_confirmations(_session_with_events([request]))) == 1
    assert _pending_confirmations(_session_with_events([request, answered])) == []

    malformed_calls = [
        types.FunctionCall(id="other", name="other_tool", args={}),
        types.FunctionCall(id="", name="adk_request_confirmation", args={}),
        types.FunctionCall(
            id="missing-orig",
            name="adk_request_confirmation",
            args={"originalFunctionCall": "not-a-dict"},
        ),
        types.FunctionCall(
            id="bad-name",
            name="adk_request_confirmation",
            args={"originalFunctionCall": {"name": 42, "args": {}}},
        ),
        types.FunctionCall(
            id="bad-args",
            name="adk_request_confirmation",
            args={"originalFunctionCall": {"name": "sample_tool", "args": "bad"}},
        ),
    ]
    bad_event = Event(
        author="blacki",
        content=types.Content(
            role="model", parts=[types.Part(function_call=c) for c in malformed_calls]
        ),
    )
    assert _pending_confirmations(_session_with_events([bad_event])) == []

    pending = _pending_confirmations(
        _session_with_events(
            [
                _confirmation_event(),
                _confirmation_event(
                    interrupt_id="confirm-2",
                    original_id="tool-2",
                    tool_name="sample_place_order",
                    tool_args={"total": 999},
                ),
            ]
        )
    )
    prompt = _format_confirmation(pending[0], pending_count=len(pending))
    assert "Confirm tool `sample_update_cart` with these arguments?" in prompt
    assert '"quantity": 1' in prompt and "2 pending calls" in prompt
    assert "sample_place_order" not in prompt

    gmail_full = _format_confirmation(
        PendingConfirmation(
            interrupt_id="confirm-gmail",
            tool_name="gmail_send_draft",
            tool_args={
                "draft_id": "draft-42",
                "expected_to": "person@example.com",
                "expected_cc": "copy@example.com",
                "expected_bcc": "blind@example.com",
                "expected_subject": "Quarterly update",
                "body": "private body must not be shown",
            },
        ),
        pending_count=1,
    )
    assert "draft-42" in gmail_full and "person@example.com" in gmail_full
    assert "Quarterly update" in gmail_full and "private body" not in gmail_full

    gmail_min = _format_confirmation(
        PendingConfirmation(
            interrupt_id="confirm-gmail-min",
            tool_name="gmail_send_draft",
            tool_args={
                "draft_id": "draft-42",
                "expected_to": "person@example.com",
                "expected_cc": "",
                "expected_bcc": "",
                "expected_subject": "Subject",
            },
        ),
        pending_count=1,
    )
    assert "cc" not in gmail_min and "bcc" not in gmail_min

    assert _confirmation_value(None) == ""
    assert _confirmation_value("  safe `value`  ") == "safe 'value'"
    assert _confirmation_value("x" * 161) == ("x" * 159) + "…"


@pytest.mark.parametrize(
    ("message", "confirmed"),
    [("yes", True), (" APPROVE ", True), ("no", False), ("cancel", False)],
)
def test_confirmation_response_answers(message: str, confirmed: bool) -> None:
    pending = _pending_confirmations(_session_with_events([_confirmation_event()]))
    content = _confirmation_response(pending, message)
    assert content is not None and content.parts
    fr = content.parts[0].function_response
    assert fr is not None and fr.id == "confirm-1"
    assert fr.response == {"confirmed": confirmed}
    assert _confirmation_response(pending, "maybe") is None
    assert _confirmation_response([], "yes") is None


async def test_confirmation_turn_surface_reprompt_resume_and_malformed(
    runtime: AdkRuntime,
) -> None:
    with patch.object(runtime.runner, "run_async", _stream(_confirmation_event())):
        res = await runtime.run_user_turn_with_thoughts(
            locator=DEFAULT_LOCATOR, message_text="Add milk"
        )
    assert (
        "sample_update_cart" in res.content
        and "Reply exactly `yes` or `no`" in res.content
    )

    malformed = types.FunctionCall(
        id="confirm-bad",
        name="adk_request_confirmation",
        args={"originalFunctionCall": "bad"},
    )
    with (
        patch.object(
            runtime.runner,
            "run_async",
            _stream(_model_event(parts=[types.Part(function_call=malformed)])),
        ),
        pytest.raises(EmptyModelResponseError) as raised,
    ):
        await runtime.run_user_turn_with_thoughts(
            locator=DEFAULT_LOCATOR, message_text="Hello"
        )
    assert raised.value.retryable is False

    session = _session_with_events([_confirmation_event()])
    with (
        patch.object(
            runtime, "get_or_create_session", new=AsyncMock(return_value=session)
        ),
        patch.object(runtime.runner, "run_async", new=MagicMock()) as run_async,
    ):
        res = await runtime.run_user_turn_with_thoughts(
            locator=DEFAULT_LOCATOR,
            message_text="maybe",
            user_parts=(
                types.Part.from_text(text="maybe"),
                types.Part.from_bytes(data=b"image", mime_type="image/jpeg"),
            ),
        )
    assert "sample_update_cart" in res.content
    run_async.assert_not_called()

    async def resumed_run(**kwargs: object) -> AsyncIterator[Event]:
        msg = kwargs["new_message"]
        assert isinstance(msg, types.Content) and msg.parts
        fr = msg.parts[0].function_response
        assert (
            fr is not None
            and fr.id == "confirm-1"
            and fr.response == {"confirmed": True}
        )
        yield _model_event("Cart updated")

    with (
        patch.object(
            runtime, "get_or_create_session", new=AsyncMock(return_value=session)
        ),
        patch.object(runtime.runner, "run_async", resumed_run),
    ):
        res = await runtime.run_user_turn_with_thoughts(
            locator=DEFAULT_LOCATOR, message_text="yes"
        )
    assert res.content == "Cart updated"


async def test_commentary_handling_in_turns(runtime: AdkRuntime) -> None:
    commentary = _openai_text("Checking the calendar first.", _COMMENTARY_ITEM)
    final = _openai_text("You are free at noon.", _FINAL_ITEM)
    cal_call = types.Part(
        function_call=types.FunctionCall(
            id="call_calendar", name="check_calendar", args={}
        )
    )

    with patch.object(
        runtime.runner, "run_async", _stream(_model_event(parts=[commentary, final]))
    ):
        res = await runtime.run_user_turn_with_thoughts(
            locator=_locator("c1"), message_text="When am I free?"
        )
    assert res.content == "You are free at noon."

    with patch.object(
        runtime.runner,
        "run_async",
        _stream(
            _model_event(parts=[commentary, cal_call]), _model_event(parts=[final])
        ),
    ):
        res = await runtime.run_user_turn_with_thoughts(
            locator=_locator("c2"), message_text="When am I free?"
        )
    assert res.content == "You are free at noon."

    with (
        patch.object(
            runtime.runner, "run_async", _stream(_model_event(parts=[commentary]))
        ),
        pytest.raises(EmptyModelResponseError),
    ):
        await runtime.run_user_turn_with_thoughts(
            locator=_locator("c3"), message_text="When am I free?"
        )
