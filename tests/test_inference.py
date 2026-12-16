"""Tests for request-scoped model and reasoning controls."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
from typing import Any, cast

import pytest
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models.llm_request import LlmRequest
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import ValidationError

import blacki.agent as agent_module
from blacki.agent import TelegramModelOverridePlugin
from blacki.models.inference import (
    InferenceProfile,
    ReasoningConfig,
    ReasoningEffort,
    apply_inference_profile,
    get_active_inference_profile,
    inference_profile_context,
    inference_profile_from_environment,
    load_inference_profile,
    parse_inference_profile,
    update_inference_profile,
)
from blacki.models.openai.items import item_metadata
from blacki.models.openai.responses import SESSION_LABEL_KEY

_MODEL = "gpt-6-luna"
_TEST_LABEL_SECRET = b"t" * 32
_CALL_ID = "call_test_0001"
_REASONING_ITEM: dict[str, Any] = {
    "id": "rs_0001",
    "type": "reasoning",
    "summary": [{"type": "summary_text", "text": "Checked the log."}],
    "encrypted_content": "ENC_plugin_fixture",
}
_EMPTY_REASONING_ITEM: dict[str, Any] = {
    "id": "rs_0002",
    "type": "reasoning",
    "summary": [],
    "encrypted_content": "ENC_plugin_empty",
}
_FUNCTION_CALL_ITEM: dict[str, Any] = {
    "id": "fc_0001",
    "type": "function_call",
    "call_id": _CALL_ID,
    "name": "list_meals",
    "arguments": '{"date": "2026-11-12"}',
}
_MESSAGE_ITEM: dict[str, Any] = {
    "id": "msg_0001",
    "type": "message",
    "role": "assistant",
    "phase": "final_answer",
    "content": [
        {"type": "output_text", "text": "You logged lunch.", "annotations": []}
    ],
}


class _PreferenceStore:
    def __init__(self, initial: dict[tuple[str, str], object] | None = None) -> None:
        self.values: dict[tuple[str, str], object] = dict(initial or {})

    async def get(self, user_id: str, key: str, default: object = None) -> object:
        return self.values.get((user_id, key), default)

    async def update_dict(
        self,
        user_id: str,
        key: str,
        updates: dict[str, object],
        *,
        defaults: dict[str, object] | None = None,
        expected: dict[str, object] | None = None,
    ) -> dict[str, object]:
        current = self.values.get((user_id, key), {})
        merged = dict(current) if isinstance(current, dict) else {}
        for field, value in (defaults or {}).items():
            merged.setdefault(field, value)
        for field, value in (expected or {}).items():
            if merged.get(field) != value:
                raise RuntimeError("preference conflict")
        merged.update(updates)
        self.values[(user_id, key)] = merged
        return merged


def _model_turn_with_stored_items() -> types.Content:
    return types.Content(
        role="model",
        parts=[
            types.Part(
                text="Checked the log.",
                thought=True,
                part_metadata=item_metadata(_MODEL, _REASONING_ITEM),
            ),
            types.Part(
                function_call=types.FunctionCall(
                    id=_CALL_ID, name="list_meals", args={"date": "2026-11-12"}
                ),
                part_metadata=item_metadata(_MODEL, _FUNCTION_CALL_ITEM),
            ),
            types.Part(
                text="You logged lunch.",
                part_metadata=item_metadata(_MODEL, _MESSAGE_ITEM),
            ),
        ],
    )


async def _callback_context(
    *, user_id: str = "telegram-chat-1", session_id: str = "session-1"
) -> Context:
    service = InMemorySessionService()
    session = await service.create_session(
        app_name="blacki", user_id=user_id, session_id=session_id
    )
    return Context(
        InvocationContext(
            session_service=service,
            invocation_id="invocation-1",
            agent=LlmAgent(name="blacki", model="gemini-2.5-flash"),
            session=session,
        )
    )


async def _run_plugin(
    plugin: TelegramModelOverridePlugin,
    request: LlmRequest,
    *,
    context: Context | None = None,
) -> None:
    await plugin.before_model_callback(
        callback_context=context or await _callback_context(), llm_request=request
    )


@pytest.mark.parametrize("effort", list(ReasoningEffort))
def test_environment_reasoning_effort_values(effort: ReasoningEffort) -> None:
    profile = inference_profile_from_environment(
        {"ROOT_AGENT_REASONING_EFFORT": effort.value}
    )
    assert profile.reasoning is not None and profile.reasoning.effort is effort


def test_environment_invalid_unset_and_model_validation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        assert (
            inference_profile_from_environment(
                {"ROOT_AGENT_REASONING_EFFORT": "unsupported"}
            )
            == InferenceProfile()
        )
    assert "Ignoring unsupported ROOT_AGENT_REASONING_EFFORT" in caplog.text
    assert inference_profile_from_environment({}) == InferenceProfile()
    assert (
        inference_profile_from_environment({"ROOT_AGENT_REASONING_EFFORT": "  "})
        == InferenceProfile()
    )

    assert ReasoningConfig(max_tokens=512).model_dump(
        mode="json", exclude_none=True
    ) == {"max_tokens": 512}
    with pytest.raises(ValidationError):
        ReasoningConfig()
    with pytest.raises(ValidationError):
        ReasoningConfig(effort=ReasoningEffort.MAX, max_tokens=512)

    profile = InferenceProfile(model="openrouter/openai/gpt-5.6-luna")
    with pytest.raises(ValidationError):
        profile.model = "other"

    assert parse_inference_profile({"reasoning": {"effort": "invalid"}}) is None
    assert parse_inference_profile({"unknown": True}) is None
    assert parse_inference_profile(None) is None
    assert parse_inference_profile(profile) is profile


def test_apply_inference_profile_variants(caplog: pytest.LogCaptureFixture) -> None:
    orig = {"provider": {"order": ["openai"]}, "custom_flag": True}
    req = LlmRequest(
        model="old-model",
        config=types.GenerateContentConfig(
            http_options=types.HttpOptions(extra_body=orig)
        ),
    )
    apply_inference_profile(
        req,
        InferenceProfile(
            model="openrouter/openai/gpt-5.6-luna",
            reasoning=ReasoningConfig(effort=ReasoningEffort.MAX),
        ),
    )
    assert req.model == "openrouter/openai/gpt-5.6-luna"
    assert req.config.http_options is not None
    assert req.config.http_options.extra_body == {
        **orig,
        "reasoning": {"effort": "max"},
    }
    assert "reasoning" not in orig

    req_none = LlmRequest(model="model")
    apply_inference_profile(
        req_none,
        InferenceProfile(reasoning=ReasoningConfig(effort=ReasoningEffort.NONE)),
    )
    assert req_none.config.http_options is not None
    assert req_none.config.http_options.extra_body == {"reasoning": {"effort": "none"}}

    req_keep = LlmRequest(
        model="model",
        config=types.GenerateContentConfig(
            http_options=types.HttpOptions(extra_body={"reasoning": {"effort": "low"}})
        ),
    )
    apply_inference_profile(req_keep, InferenceProfile())
    assert req_keep.config.http_options is not None
    assert req_keep.config.http_options.extra_body == {"reasoning": {"effort": "low"}}

    req_bad = LlmRequest(
        model="model",
        config=types.GenerateContentConfig(
            http_options=types.HttpOptions(extra_body={"stale": True})
        ),
    )
    assert req_bad.config.http_options is not None
    req_bad.config.http_options.extra_body = cast(Any, ["not-a-mapping"])
    with caplog.at_level("WARNING"):
        apply_inference_profile(
            req_bad,
            InferenceProfile(reasoning=ReasoningConfig(effort=ReasoningEffort.MAX)),
        )
    assert req_bad.config.http_options.extra_body == {"reasoning": {"effort": "max"}}
    assert "Ignoring non-mapping LLM extra_body" in caplog.text


@pytest.mark.parametrize(
    ("stored", "env_effort", "expected"),
    [
        (
            {
                ("123", "telegram_model_override"): "old",
                ("123", "telegram_inference_profile"): None,
            },
            None,
            InferenceProfile(),
        ),
        (
            {("123", "telegram_model_override"): "old"},
            None,
            InferenceProfile(model="old"),
        ),
        (
            {
                ("123", "telegram_model_override"): "old",
                ("123", "telegram_inference_profile"): {
                    "reasoning": {"effort": "high"}
                },
            },
            None,
            InferenceProfile(
                model="old", reasoning=ReasoningConfig(effort=ReasoningEffort.HIGH)
            ),
        ),
        (
            {
                ("123", "telegram_model_override"): "old",
                ("123", "telegram_inference_profile"): {
                    "model": None,
                    "reasoning": {"effort": "high"},
                },
            },
            None,
            InferenceProfile(
                model=None, reasoning=ReasoningConfig(effort=ReasoningEffort.HIGH)
            ),
        ),
        (
            {
                ("123", "telegram_model_override"): "old",
                ("123", "telegram_inference_profile"): ["invalid"],
            },
            None,
            InferenceProfile(model="old"),
        ),
        (
            {},
            "max",
            InferenceProfile(reasoning=ReasoningConfig(effort=ReasoningEffort.MAX)),
        ),
        (
            {("123", "telegram_inference_profile"): {"model": "m1", "reasoning": None}},
            "max",
            InferenceProfile(
                model="m1", reasoning=ReasoningConfig(effort=ReasoningEffort.MAX)
            ),
        ),
        (
            {("123", "telegram_inference_profile"): {"reasoning": {"effort": "high"}}},
            "max",
            InferenceProfile(reasoning=ReasoningConfig(effort=ReasoningEffort.HIGH)),
        ),
    ],
)
async def test_load_inference_profile_matrix(
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[tuple[str, str], object],
    env_effort: str | None,
    expected: InferenceProfile,
) -> None:
    if env_effort is not None:
        monkeypatch.setenv("ROOT_AGENT_REASONING_EFFORT", env_effort)
    storage = _PreferenceStore(stored)
    assert await load_inference_profile(storage, "123") == expected  # type: ignore[arg-type]


async def test_update_inference_profile_and_context_isolation() -> None:
    storage = _PreferenceStore()
    p1 = await update_inference_profile(
        storage,  # type: ignore[arg-type]
        "123",
        {"model": "sel", "reasoning": ReasoningConfig(effort=ReasoningEffort.MAX)},
    )
    assert p1 == InferenceProfile(
        model="sel", reasoning=ReasoningConfig(effort=ReasoningEffort.MAX)
    )
    assert storage.values[("123", "telegram_inference_profile")] == {
        "model": "sel",
        "reasoning": {"effort": "max"},
        "verified_openai_model": None,
    }
    with pytest.raises(ValueError, match="Unsupported inference profile fields"):
        await update_inference_profile(storage, "123", {"provider": "openai"})  # type: ignore[arg-type]

    s2 = _PreferenceStore()
    assert await update_inference_profile(
        cast(Any, s2), "123", {"model": "sel"}
    ) == InferenceProfile(model="sel")
    assert await update_inference_profile(
        _PreferenceStore(),  # type: ignore[arg-type]
        "123",
        {"reasoning": ReasoningConfig(effort=ReasoningEffort.MAX)},
        base_profile=InferenceProfile(model="legacy"),
    ) == InferenceProfile(
        model="legacy", reasoning=ReasoningConfig(effort=ReasoningEffort.MAX)
    )
    s3 = _PreferenceStore()
    assert await update_inference_profile(
        cast(Any, s3), "123", {"reasoning": None}
    ) == InferenceProfile(reasoning=None)
    assert s3.values[("123", "telegram_inference_profile")] == {"reasoning": None}

    class _BadStore(_PreferenceStore):
        async def update_dict(self, *args: Any, **kwargs: Any) -> dict[str, object]:
            return {"reasoning": {"effort": "unsupported"}}

    with pytest.raises(ValueError, match="Stored inference profile is invalid"):
        await update_inference_profile(_BadStore(), "123", {"model": "sel"})  # type: ignore[arg-type]

    e1, e2 = asyncio.Event(), asyncio.Event()

    async def read(
        p: InferenceProfile, r: asyncio.Event, o: asyncio.Event
    ) -> InferenceProfile | None:
        with inference_profile_context(p):
            r.set()
            await o.wait()
            return get_active_inference_profile()

    p_a, p_b = InferenceProfile(model="first"), InferenceProfile(model="second")
    res_a, res_b = await asyncio.gather(read(p_a, e1, e2), read(p_b, e2, e1))
    assert (res_a, res_b, get_active_inference_profile()) == (p_a, p_b, None)


async def test_plugin_env_profile_and_legacy_selection(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("ROOT_AGENT_REASONING_EFFORT", "max")
    req_oa = LlmRequest(model="gpt-6-luna")
    await _run_plugin(TelegramModelOverridePlugin(root_is_openai=True), req_oa)
    assert req_oa.model == "gpt-6-luna" and req_oa.config.http_options is not None
    assert req_oa.config.http_options.extra_body == {"reasoning": {"effort": "max"}}

    req_nat = LlmRequest(model="gemini-2.5-flash")
    with caplog.at_level(logging.INFO, logger="blacki.agent"):
        await _run_plugin(TelegramModelOverridePlugin(), req_nat)
    assert req_nat.config.http_options is None
    assert "Ignoring reasoning controls for native model" in caplog.text

    req_ov = LlmRequest(model="gpt-6-luna")
    with inference_profile_context(
        InferenceProfile(model="gpt-6.1-terra", reasoning=None)
    ):
        await _run_plugin(TelegramModelOverridePlugin(root_is_openai=True), req_ov)
    assert req_ov.model == "gpt-6.1-terra" and req_ov.config.http_options is None

    req_leg = LlmRequest(model="gpt-6-luna")
    with inference_profile_context(
        InferenceProfile(model="openrouter/openai/gpt-6.1-terra")
    ):
        await _run_plugin(TelegramModelOverridePlugin(root_is_openai=True), req_leg)
    assert req_leg.model == "gpt-6.1-terra"

    req_def = LlmRequest(model="gpt-6-luna")
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger="blacki.agent"),
        inference_profile_context(InferenceProfile(model="default")),
    ):
        await _run_plugin(TelegramModelOverridePlugin(root_is_openai=True), req_def)
    assert req_def.model == "gpt-6-luna" and caplog.text == ""


@pytest.mark.parametrize(
    ("root_is_openai", "root_model", "saved_model"),
    [
        (True, "gpt-6-luna", "openrouter/google/gemini-2.5-flash"),
        (True, "gpt-6-luna", "gemini-2.5-flash"),
        (True, "gpt-6-luna", "openrouter/anthropic/claude-x"),
        (True, "gpt-6-luna", "openrouter/openai/gpt-not-in-catalog"),
        (False, "gemini-2.5-flash", "gpt-6-luna"),
    ],
)
async def test_incompatible_saved_model_selection_is_ignored(
    root_is_openai: bool,
    root_model: str,
    saved_model: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    request = LlmRequest(model=root_model)
    with (
        caplog.at_level(logging.WARNING, logger="blacki.agent"),
        inference_profile_context(InferenceProfile(model=saved_model)),
    ):
        await _run_plugin(
            TelegramModelOverridePlugin(root_is_openai=root_is_openai), request
        )
    assert request.model == root_model
    assert "Ignoring saved model selection" in caplog.text
    assert saved_model not in caplog.text


@pytest.mark.parametrize(
    ("reasoning", "expected_extra_body"),
    [
        (
            ReasoningConfig(effort=ReasoningEffort.HIGH),
            {"reasoning": {"effort": "high"}},
        ),
        (ReasoningConfig(effort=ReasoningEffort.NONE), None),
        (ReasoningConfig(max_tokens=512), {"reasoning": {"max_tokens": 512}}),
    ],
)
async def test_saved_effort_checked_against_selected_model(
    reasoning: ReasoningConfig,
    expected_extra_body: dict[str, Any] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    request = LlmRequest(model="gpt-6-luna")
    with (
        caplog.at_level(logging.WARNING, logger="blacki.agent"),
        inference_profile_context(
            InferenceProfile(model="gpt-6.1-sol", reasoning=reasoning)
        ),
    ):
        await _run_plugin(TelegramModelOverridePlugin(root_is_openai=True), request)
    assert request.model == "gpt-6.1-sol"
    if expected_extra_body is None:
        assert (
            request.config.http_options is None and "does not accept it" in caplog.text
        )
    else:
        assert request.config.http_options is not None
        assert request.config.http_options.extra_body == expected_extra_body
        assert caplog.text == ""


async def test_session_labels_and_native_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent_module, "_SESSION_LABEL_SECRET", _TEST_LABEL_SECRET)
    req = LlmRequest(model="gpt-6-luna")
    await _run_plugin(
        TelegramModelOverridePlugin(root_is_openai=True),
        req,
        context=await _callback_context(user_id="chat-7", session_id="session-9"),
    )
    expected = hmac.new(
        _TEST_LABEL_SECRET,
        json.dumps(["blacki", "chat-7", "session-9"]).encode(),
        hashlib.sha256,
    ).hexdigest()
    assert req.config.labels == {SESSION_LABEL_KEY: expected}

    labels: list[str] = []
    for uid, sid in (
        ("chat-1", "s1"),
        ("chat-1", "s1"),
        ("chat-1", "s2"),
        ("chat-2", "s1"),
    ):
        r = LlmRequest(model="gpt-6-luna")
        await _run_plugin(
            TelegramModelOverridePlugin(root_is_openai=True),
            r,
            context=await _callback_context(user_id=uid, session_id=sid),
        )
        labels.append((r.config.labels or {})[SESSION_LABEL_KEY])
    assert labels[0] == labels[1] and len(set(labels)) == 3
    assert all(
        re.fullmatch(r"[0-9a-f]{64}", lbl) and "chat-1" not in lbl for lbl in labels
    )

    req_keep = LlmRequest(
        model="gpt-6-luna",
        contents=[_model_turn_with_stored_items()],
        config=types.GenerateContentConfig(labels={"adk_agent_name": "blacki"}),
    )
    await _run_plugin(TelegramModelOverridePlugin(root_is_openai=True), req_keep)
    assert (req_keep.config.labels or {})["adk_agent_name"] == "blacki"
    assert SESSION_LABEL_KEY in (req_keep.config.labels or {})
    assert [p.part_metadata is not None for p in req_keep.contents[0].parts or []] == [
        True
    ] * 3

    req_drop = LlmRequest(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            labels={"adk_agent_name": "blacki", SESSION_LABEL_KEY: "stale"}
        ),
    )
    await _run_plugin(TelegramModelOverridePlugin(), req_drop)
    assert req_drop.config.labels == {"adk_agent_name": "blacki"}

    empty_reasoning = types.Part(
        text="",
        thought=True,
        part_metadata=item_metadata(_MODEL, _EMPTY_REASONING_ITEM),
    )
    signed_thought = types.Part(text="", thought=True, thought_signature=b"sig")
    req_nat = LlmRequest(
        model="gemini-2.5-flash",
        contents=[
            types.Content(role="user", parts=[types.Part.from_text(text="Log lunch")]),
            types.Content(role="model", parts=[empty_reasoning]),
            _model_turn_with_stored_items(),
            types.Content(role="model", parts=[signed_thought]),
        ],
    )
    await _run_plugin(TelegramModelOverridePlugin(), req_nat)
    assert len(req_nat.contents) == 3
    turn = req_nat.contents[1].parts or []
    assert [p.part_metadata for p in turn] == [None, None, None]
    assert turn[0].text == "Checked the log." and turn[0].thought is True
    assert turn[1].function_call == types.FunctionCall(
        id=_CALL_ID, name="list_meals", args={"date": "2026-11-12"}
    )
    assert turn[2].text == "You logged lunch." and req_nat.contents[2].parts == [
        signed_thought
    ]

    empty_req = LlmRequest(model="gemini-2.5-flash")
    await _run_plugin(TelegramModelOverridePlugin(), empty_req)
    assert empty_req.contents == [] and empty_req.config.labels is None

    empty_turn = types.Content(role="user", parts=[])
    req_et = LlmRequest(model="gemini-2.5-flash", contents=[empty_turn])
    await _run_plugin(TelegramModelOverridePlugin(), req_et)
    assert req_et.contents == [empty_turn]


async def test_private_history_keeps_recent_tool_chains_and_old_corrections() -> None:
    from blacki.models.openai.request import build_responses_request

    def text(role: str, value: str) -> types.Content:
        return types.Content(role=role, parts=[types.Part(text=value)])

    call = types.Content(
        role="model",
        parts=[types.Part.from_function_call(name="lookup", args={"key": "one"})],
    )
    response = types.Content(
        role="user",
        parts=[
            types.Part.from_function_response(
                name="lookup", response={"large": "x" * 100_000}
            )
        ],
    )
    recent = [
        text("user", "one"),
        text("model", "done"),
        text("user", "two"),
        text("model", "ok"),
        text("user", "check"),
        call,
        response,
    ]
    summary = text("model", "ADK summary")
    correction = types.Content(
        role="model",
        parts=[
            types.Part(text="reasoning", thought=True),
            types.Part(
                text="progress",
                part_metadata=item_metadata(
                    "gpt-6-luna", {"type": "message", "phase": "commentary"}
                ),
            ),
            types.Part(text="Corrected time"),
        ],
    )
    request = LlmRequest(
        model="gpt-6-luna",
        contents=[
            summary,
            text("user", "retired"),
            text("model", "earlier"),
            text("user", "x" * 49000),
            text("model", "over budget"),
            types.Content(
                role="user",
                parts=[types.Part.from_bytes(data=b"old", mime_type="image/png")],
            ),
            text("model", "old upload"),
            text("user", "unfinished"),
            call,
            text("user", "no reply"),
            call,
            response,
            text("user", "change time"),
            call,
            response,
            correction,
            *recent,
        ],
        config=types.GenerateContentConfig(system_instruction="Keep rules"),
    )
    original = request.model_copy(deep=True)
    plugin = TelegramModelOverridePlugin(root_is_openai=True)
    context = await _callback_context()
    await _run_plugin(plugin, request, context=context)
    assert request.contents == original.contents
    context.session.state["telegram_chat_type"] = "private"
    await _run_plugin(plugin, request, context=context)
    assert request.contents == [
        summary,
        text("user", "change time"),
        text("model", "Corrected time"),
        *recent,
    ]
    assert "Keep rules" in str(request.config.system_instruction)
    assert "history search" in str(request.config.system_instruction)
    assert len(original.contents) > len(request.contents)
    assert correction.parts and len(correction.parts) == 3
    inputs = build_responses_request(request, model="gpt-6-luna").input
    assert [i["type"] for i in inputs if i.get("type", "").startswith("function")] == [
        "function_call",
        "function_call_output",
    ]
    assert len(str(inputs)) < len(str(original.contents))


async def test_short_private_history_is_verbatim() -> None:
    context = await _callback_context()
    context.session.state["telegram_chat_type"] = "private"
    parts = [types.Content(role="user", parts=[types.Part(text="current")])]
    request = LlmRequest(model="gpt-6-luna", contents=parts)
    await _run_plugin(
        TelegramModelOverridePlugin(root_is_openai=True), request, context=context
    )
    assert request.contents == parts
    assert request.config.system_instruction is None


def test_history_keeps_all_small_dialogue_pairs_in_order() -> None:
    from blacki.runtime.history import select_telegram_history

    exchange = [
        types.Content(role=role, parts=[types.Part(text=f"{role} {n}")])
        for n in range(12)
        for role in ("user", "model")
    ]
    request = LlmRequest(contents=exchange)
    select_telegram_history(request)
    assert request.contents == exchange
