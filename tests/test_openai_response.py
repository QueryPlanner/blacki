"""Tests for converting OpenAI Responses payloads into ADK responses."""

from __future__ import annotations

import copy
import logging
from typing import Any

import pytest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from blacki.models.openai_items import StoredItem, is_commentary, stored_item
from blacki.models.openai_response import (
    OpenAIResponseError,
    OpenAIStreamAccumulator,
    response_to_llm_response,
)

LOGGER_NAME = "blacki.models.openai_response"
REQUESTED_MODEL = "gpt-6.1-terra"
DATED_MODEL = "gpt-6.1-terra-2026-06-01"
ENCRYPTED = "ENC_fixture_reasoning_blob_must_not_be_logged"
INVALID_ARGUMENTS_MESSAGE = "OpenAI returned invalid JSON in tool arguments."
NON_OBJECT_ARGUMENTS_MESSAGE = (
    "OpenAI returned tool arguments that are not a JSON object."
)
MESSAGE_TEXT = "You logged two meals today."

REASONING_ITEM: dict[str, Any] = {
    "id": "rs_0a1b2c3d",
    "type": "reasoning",
    "summary": [{"type": "summary_text", "text": "Checking the meal log first."}],
    "encrypted_content": ENCRYPTED,
}
MESSAGE_ITEM: dict[str, Any] = {
    "id": "msg_4e5f6a7b",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "phase": "final_answer",
    "content": [{"type": "output_text", "text": MESSAGE_TEXT, "annotations": []}],
}
COMMENTARY_ITEM: dict[str, Any] = {
    "id": "msg_9c8d7e6f",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "phase": "commentary",
    "content": [
        {
            "type": "output_text",
            "text": "Let me pull today's entries.",
            "annotations": [],
        }
    ],
}
FUNCTION_CALL_ITEM: dict[str, Any] = {
    "id": "fc_7g8h9i0j",
    "type": "function_call",
    "call_id": "call_AbC123xyz",
    "name": "list_meals",
    "arguments": '{"date": "2026-11-12"}',
    "status": "completed",
}
USAGE: dict[str, Any] = {
    "input_tokens": 1200,
    "input_tokens_details": {"cached_tokens": 1024},
    "output_tokens": 340,
    "output_tokens_details": {"reasoning_tokens": 256},
    "total_tokens": 1540,
}
BASE_RESPONSE: dict[str, Any] = {
    "id": "resp_0f1e2d3c",
    "object": "response",
    "created_at": 1789200000,
    "model": DATED_MODEL,
    "status": "completed",
    "output": [],
    "usage": USAGE,
    "store": False,
}
INCOMPLETE_MAX_TOKENS: dict[str, Any] = {
    "status": "incomplete",
    "incomplete_details": {"reason": "max_output_tokens"},
}


def _response(output: Any, **overrides: Any) -> dict[str, Any]:
    return {**BASE_RESPONSE, "output": output, **overrides}


def _event(event_type: str, **fields: Any) -> dict[str, Any]:
    return {"type": event_type, **fields}


def _parts(response: LlmResponse) -> list[types.Part]:
    assert response.content is not None and response.content.parts is not None
    return response.content.parts


def _stored(part: types.Part) -> StoredItem:
    stored = stored_item(part)
    assert stored is not None
    return stored


def test_one_part_per_item_and_commentary_metadata() -> None:
    raw = _response([REASONING_ITEM, MESSAGE_ITEM, FUNCTION_CALL_ITEM])
    before = copy.deepcopy(raw)
    response = response_to_llm_response(raw, model=REQUESTED_MODEL)
    assert (
        raw == before
        and response.content is not None
        and response.content.role == "model"
    )
    reasoning, message, call = _parts(response)
    assert (
        reasoning.thought is True and reasoning.text == "Checking the meal log first."
    )
    assert message.text == MESSAGE_TEXT and message.thought is None
    assert call.function_call == types.FunctionCall(
        id="call_AbC123xyz", name="list_meals", args={"date": "2026-11-12"}
    )
    for part, item in zip(
        _parts(response),
        [REASONING_ITEM, MESSAGE_ITEM, FUNCTION_CALL_ITEM],
        strict=True,
    ):
        assert _stored(part) == StoredItem(model=REQUESTED_MODEL, item=item)
    assert (
        response.model_version,
        response.partial,
        response.finish_reason,
        response.error_code,
    ) == (
        DATED_MODEL,
        False,
        types.FinishReason.STOP,
        None,
    )

    c_parts = _parts(
        response_to_llm_response(
            _response([COMMENTARY_ITEM, FUNCTION_CALL_ITEM]), model=REQUESTED_MODEL
        )
    )
    assert c_parts[0].text == "Let me pull today's entries."
    assert is_commentary(c_parts[0]) is True and is_commentary(c_parts[1]) is False
    assert _stored(c_parts[0]).item["phase"] == "commentary"


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        ({**REASONING_ITEM, "summary": []}, ""),
        ({k: v for k, v in REASONING_ITEM.items() if k != "summary"}, ""),
        (
            {
                **REASONING_ITEM,
                "summary": [
                    {"type": "summary_text", "text": "First. "},
                    {"type": "other", "text": "ignored"},
                    {"type": "summary_text", "text": None},
                    "not a mapping",
                    {"type": "summary_text", "text": "Second."},
                ],
            },
            "First. Second.",
        ),
    ],
)
def test_reasoning_summary_variants(item: dict[str, Any], expected: str) -> None:
    parts = _parts(response_to_llm_response(_response([item]), model=REQUESTED_MODEL))
    assert parts[0].thought is True and parts[0].text == expected
    assert _stored(parts[0]) == StoredItem(model=REQUESTED_MODEL, item=item)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([{"type": "refusal", "refusal": "I can't help."}], "I can't help."),
        (
            [
                {"type": "output_text", "text": "Hi. "},
                {"type": "refusal", "refusal": "No."},
            ],
            "Hi. No.",
        ),
        (
            [
                {"type": "output_text", "text": "Kept. "},
                {"type": "image", "url": "ignored"},
                "not a mapping",
                {"type": "output_text", "text": None},
            ],
            "Kept. ",
        ),
        (None, ""),
    ],
)
def test_message_text_extracts_output_text_and_refusal(
    content: Any, expected: str
) -> None:
    item = {**MESSAGE_ITEM, "content": content}
    parts = _parts(response_to_llm_response(_response([item]), model=REQUESTED_MODEL))
    assert [p.text for p in parts] == [expected] and parts[0].thought is None
    assert _stored(parts[0]).item == item


@pytest.mark.parametrize(
    ("arguments", "expected_msg", "overrides"),
    [
        (
            '{"date": "2026-11-12", "note": "private lunch',
            INVALID_ARGUMENTS_MESSAGE,
            {},
        ),
        ("{not json", INVALID_ARGUMENTS_MESSAGE, {}),
        (5, INVALID_ARGUMENTS_MESSAGE, {}),
        ("[1, 2]", NON_OBJECT_ARGUMENTS_MESSAGE, {}),
        ("null", NON_OBJECT_ARGUMENTS_MESSAGE, {}),
        ('"private lunch"', NON_OBJECT_ARGUMENTS_MESSAGE, {}),
        ("5", NON_OBJECT_ARGUMENTS_MESSAGE, {}),
        ("[1, 2]", NON_OBJECT_ARGUMENTS_MESSAGE, INCOMPLETE_MAX_TOKENS),
    ],
)
def test_invalid_tool_arguments_raise_without_echoing(
    arguments: Any, expected_msg: str, overrides: dict[str, Any]
) -> None:
    item = {**FUNCTION_CALL_ITEM, "arguments": arguments}
    with pytest.raises(OpenAIResponseError) as excinfo:
        response_to_llm_response(_response([item], **overrides), model=REQUESTED_MODEL)
    assert excinfo.value.message == expected_msg
    assert excinfo.value.code is None and excinfo.value.__cause__ is None
    assert "private lunch" not in str(excinfo.value)


@pytest.mark.parametrize(
    "item",
    [
        {**FUNCTION_CALL_ITEM, "arguments": ""},
        {**FUNCTION_CALL_ITEM, "arguments": "  \n"},
        {k: v for k, v in FUNCTION_CALL_ITEM.items() if k != "arguments"},
    ],
)
def test_empty_or_missing_arguments_become_empty_dict(
    item: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        response = response_to_llm_response(_response([item]), model=REQUESTED_MODEL)
    call = _parts(response)[0].function_call
    assert call is not None and call.args == {}
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


def test_max_tokens_truncated_and_valid_tool_calls() -> None:
    trunc_item = {**FUNCTION_CALL_ITEM, "arguments": '{"date": "2026-11-'}
    trunc_res = response_to_llm_response(
        _response([REASONING_ITEM, trunc_item], **INCOMPLETE_MAX_TOKENS),
        model=REQUESTED_MODEL,
    )
    assert _parts(trunc_res) == []
    assert trunc_res.finish_reason == types.FinishReason.MAX_TOKENS
    assert trunc_res.error_code == types.FinishReason.MAX_TOKENS
    assert (
        trunc_res.error_message is not None and "truncated" in trunc_res.error_message
    )
    assert (
        trunc_res.usage_metadata is not None
        and trunc_res.usage_metadata.prompt_token_count == 1200
    )
    assert trunc_res.custom_metadata == {"openai_usage": USAGE}

    valid_res = response_to_llm_response(
        _response([FUNCTION_CALL_ITEM], **INCOMPLETE_MAX_TOKENS), model=REQUESTED_MODEL
    )
    fc = _parts(valid_res)[0].function_call
    assert fc is not None and fc.args == {"date": "2026-11-12"}
    assert valid_res.finish_reason == types.FinishReason.MAX_TOKENS
    assert valid_res.error_message == "Maximum tokens reached"


def test_unknown_invalid_and_missing_output_items(
    caplog: pytest.LogCaptureFixture,
) -> None:
    web = {"id": "ws_1", "type": "web_search_call", "action": {"query": "private meal"}}
    fs = {"id": "fs_1", "type": "file_search_call", "queries": ["private file"]}
    raw = _response([web, MESSAGE_ITEM, web, fs, {"id": "no_type"}])
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        response = response_to_llm_response(raw, model=REQUESTED_MODEL)
    assert [p.text for p in _parts(response)] == [MESSAGE_TEXT]
    assert [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME] == [
        "Skipping OpenAI output item of type web_search_call.",
        "Skipping OpenAI output item of type file_search_call.",
        "Skipping OpenAI output item of type unknown.",
    ]
    assert "private meal" not in caplog.text and "private file" not in caplog.text

    with pytest.raises(OpenAIResponseError, match="invalid output item"):
        response_to_llm_response(_response(["not an item"]), model=REQUESTED_MODEL)

    for bad_out in (None, "text", {"type": "message"}):
        assert (
            _parts(response_to_llm_response(_response(bad_out), model=REQUESTED_MODEL))
            == []
        )
    no_output = {k: v for k, v in BASE_RESPONSE.items() if k != "output"}
    assert _parts(response_to_llm_response(no_output, model=REQUESTED_MODEL)) == []


@pytest.mark.parametrize(
    ("item", "message"),
    [
        (
            {k: v for k, v in FUNCTION_CALL_ITEM.items() if k != "name"},
            "without a name",
        ),
        ({**FUNCTION_CALL_ITEM, "name": ""}, "without a name"),
        (
            {k: v for k, v in FUNCTION_CALL_ITEM.items() if k != "call_id"},
            "without a call_id",
        ),
        ({**FUNCTION_CALL_ITEM, "call_id": None}, "without a call_id"),
    ],
)
def test_function_call_missing_fields_raise(item: dict[str, Any], message: str) -> None:
    with pytest.raises(OpenAIResponseError, match=message):
        response_to_llm_response(_response([item]), model=REQUESTED_MODEL)


def test_usage_mapping_edge_cases() -> None:
    full = response_to_llm_response(_response([MESSAGE_ITEM]), model=REQUESTED_MODEL)
    u = full.usage_metadata
    assert u is not None
    assert (
        u.prompt_token_count,
        u.candidates_token_count,
        u.total_token_count,
        u.cached_content_token_count,
        u.thoughts_token_count,
    ) == (1200, 340, 1540, 1024, 256)
    assert full.custom_metadata == {"openai_usage": USAGE}

    no_total = response_to_llm_response(
        _response(
            [MESSAGE_ITEM],
            usage={k: v for k, v in USAGE.items() if k != "total_tokens"},
        ),
        model=REQUESTED_MODEL,
    )
    assert (
        no_total.usage_metadata is not None
        and no_total.usage_metadata.total_token_count == 1540
    )

    zero_thoughts = response_to_llm_response(
        _response(
            [MESSAGE_ITEM],
            usage={**USAGE, "output_tokens_details": {"reasoning_tokens": 0}},
        ),
        model=REQUESTED_MODEL,
    )
    assert (
        zero_thoughts.usage_metadata is not None
        and zero_thoughts.usage_metadata.thoughts_token_count is None
    )

    partial_bad = response_to_llm_response(
        _response(
            [MESSAGE_ITEM],
            usage={
                "input_tokens": -5,
                "output_tokens": 7,
                "total_tokens": None,
                "input_tokens_details": {"cached_tokens": -1},
                "output_tokens_details": "not a mapping",
            },
        ),
        model=REQUESTED_MODEL,
    )
    assert partial_bad.usage_metadata is not None
    assert (
        partial_bad.usage_metadata.prompt_token_count,
        partial_bad.usage_metadata.candidates_token_count,
        partial_bad.usage_metadata.total_token_count,
        partial_bad.usage_metadata.cached_content_token_count,
        partial_bad.usage_metadata.thoughts_token_count,
    ) == (0, 7, 7, None, None)

    for usage, expected_custom in (
        (None, None),
        ({}, None),
        ({"unknown": 1}, {"openai_usage": {"unknown": 1}}),
        (
            {"input_tokens": -5, "output_tokens": True},
            {"openai_usage": {"input_tokens": -5, "output_tokens": True}},
        ),
    ):
        res = response_to_llm_response(
            _response([MESSAGE_ITEM], usage=usage), model=REQUESTED_MODEL
        )
        assert res.usage_metadata is None and res.custom_metadata == expected_custom

    no_usage = response_to_llm_response(
        {k: v for k, v in BASE_RESPONSE.items() if k != "usage"}, model=REQUESTED_MODEL
    )
    assert no_usage.usage_metadata is None and no_usage.custom_metadata is None


@pytest.mark.parametrize(
    ("overrides", "expected_reason", "error_code", "error_message"),
    [
        ({"status": "completed"}, types.FinishReason.STOP, None, None),
        (
            INCOMPLETE_MAX_TOKENS,
            types.FinishReason.MAX_TOKENS,
            "MAX_TOKENS",
            "Maximum tokens reached",
        ),
        (
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            },
            types.FinishReason.SAFETY,
            "SAFETY",
            "Finished with SAFETY",
        ),
        (
            {"status": "incomplete", "incomplete_details": {"reason": "new_reason"}},
            types.FinishReason.OTHER,
            "OTHER",
            "Finished with OTHER",
        ),
        (
            {"status": "incomplete"},
            types.FinishReason.OTHER,
            "OTHER",
            "Finished with OTHER",
        ),
        (
            {"status": "in_progress"},
            types.FinishReason.OTHER,
            "OTHER",
            "Finished with OTHER",
        ),
        ({"status": None}, None, None, None),
    ],
)
def test_finish_reason_and_error_fields(
    overrides: dict[str, Any],
    expected_reason: types.FinishReason | None,
    error_code: str | None,
    error_message: str | None,
) -> None:
    res = response_to_llm_response(
        _response([MESSAGE_ITEM], **overrides), model=REQUESTED_MODEL
    )
    assert (res.finish_reason, res.error_code, res.error_message) == (
        expected_reason,
        error_code,
        error_message,
    )


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (
            {"code": "server_error", "message": "The model failed."},
            "server_error",
            "The model failed.",
        ),
        (None, None, "OpenAI returned an error."),
        ("boom", None, "OpenAI returned an error."),
        ({"code": "", "message": ""}, None, "OpenAI returned an error."),
        ({"code": 500}, None, "OpenAI returned an error."),
        ({"message": "x" * 5000}, None, "x" * 1000),
    ],
)
def test_failed_response_raises(error: Any, code: str | None, message: str) -> None:
    with pytest.raises(OpenAIResponseError) as excinfo:
        response_to_llm_response(
            _response([], status="failed", error=error), model=REQUESTED_MODEL
        )
    assert (excinfo.value.code, excinfo.value.message, str(excinfo.value)) == (
        code,
        message,
        message,
    )


@pytest.mark.parametrize(
    ("model", "expected"), [(DATED_MODEL, DATED_MODEL), ("", None), (7, None)]
)
def test_model_version(model: Any, expected: str | None) -> None:
    res = response_to_llm_response(
        _response([MESSAGE_ITEM], model=model), model=REQUESTED_MODEL
    )
    assert (
        res.model_version == expected
        and _stored(_parts(res)[0]).model == REQUESTED_MODEL
    )
    no_model = response_to_llm_response(
        {k: v for k, v in BASE_RESPONSE.items() if k != "model"}, model=REQUESTED_MODEL
    )
    assert no_model.model_version is None


def test_stream_accumulator_full_turn_and_edge_cases() -> None:
    final_raw = _response([REASONING_ITEM, COMMENTARY_ITEM, FUNCTION_CALL_ITEM])
    in_progress = {**BASE_RESPONSE, "status": "in_progress", "output": []}
    events = [
        _event("response.created", response=in_progress),
        _event("response.in_progress", response=in_progress),
        _event("response.reasoning_summary_text.delta", delta="Checking "),
        _event("response.reasoning_summary_text.delta", delta="the meal log."),
        _event("response.output_text.delta", delta="Let me pull "),
        _event("response.output_text.delta", delta="today's entries."),
        _event("response.output_text.delta", delta=""),
        _event("response.reasoning_summary_text.delta", delta=None),
        _event("response.function_call_arguments.delta", delta="{"),
        {},
        _event("response.completed", response=final_raw),
    ]
    acc = OpenAIStreamAccumulator(REQUESTED_MODEL)
    partials = [p for ev in events for p in acc.add(ev)]
    assert len(partials) == 4 and all(p.partial is True for p in partials)
    assert [_parts(p)[0].text for p in partials] == [
        "Checking ",
        "the meal log.",
        "Let me pull ",
        "today's entries.",
    ]
    assert [_parts(p)[0].thought for p in partials] == [True, True, None, None]
    assert all(_parts(p)[0].part_metadata is None for p in partials)
    final = acc.finish()
    assert final.partial is False
    assert final == response_to_llm_response(final_raw, model=REQUESTED_MODEL)
    assert [_stored(p).item for p in _parts(final)] == [
        REASONING_ITEM,
        COMMENTARY_ITEM,
        FUNCTION_CALL_ITEM,
    ]

    # Events after terminal event are ignored
    for late in (
        _event("response.output_text.delta", delta="late"),
        _event("error", code="late", message="late"),
        _event("response.failed", response=_response([], status="failed", error=None)),
        _event("response.completed", response=_response([FUNCTION_CALL_ITEM])),
    ):
        assert acc.add(late) == []
    assert acc.finish() is final


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("max_output_tokens", types.FinishReason.MAX_TOKENS),
        ("content_filter", types.FinishReason.SAFETY),
    ],
)
def test_stream_incomplete_terminal_event(
    reason: str, expected: types.FinishReason
) -> None:
    final_raw = _response(
        [MESSAGE_ITEM], status="incomplete", incomplete_details={"reason": reason}
    )
    acc = OpenAIStreamAccumulator(REQUESTED_MODEL)
    assert len(acc.add(_event("response.output_text.delta", delta="You logged"))) == 1
    assert acc.add(_event("response.incomplete", response=final_raw)) == []
    final = acc.finish()
    assert final.finish_reason == expected
    assert final == response_to_llm_response(final_raw, model=REQUESTED_MODEL)


@pytest.mark.parametrize(
    ("event", "code", "message"),
    [
        (
            _event(
                "response.failed",
                response=_response(
                    [],
                    status="failed",
                    error={"code": "server_error", "message": "The model failed."},
                ),
            ),
            "server_error",
            "The model failed.",
        ),
        (
            _event(
                "response.failed", response=_response([], status="failed", error=None)
            ),
            None,
            "OpenAI returned an error.",
        ),
        (_event("response.failed"), None, "OpenAI returned an error."),
        (
            _event("error", code="rate_limit_exceeded", message="Rate limit reached."),
            "rate_limit_exceeded",
            "Rate limit reached.",
        ),
        (_event("error"), None, "OpenAI returned an error."),
    ],
)
def test_stream_failed_and_error_events_raise(
    event: dict[str, Any], code: str | None, message: str
) -> None:
    with pytest.raises(OpenAIResponseError) as excinfo:
        OpenAIStreamAccumulator(REQUESTED_MODEL).add(event)
    assert (excinfo.value.code, excinfo.value.message) == (code, message)


def test_stream_malformed_and_truncated_terminal_events() -> None:
    acc1 = OpenAIStreamAccumulator(REQUESTED_MODEL)
    bad_call = {**FUNCTION_CALL_ITEM, "arguments": '{"note": "private lunch'}
    with pytest.raises(OpenAIResponseError) as excinfo:
        acc1.add(_event("response.completed", response=_response([bad_call])))
    assert excinfo.value.message == INVALID_ARGUMENTS_MESSAGE
    assert "private lunch" not in str(excinfo.value)
    with pytest.raises(OpenAIResponseError, match="ended without a final response"):
        acc1.finish()

    with pytest.raises(OpenAIResponseError, match="not a JSON object"):
        OpenAIStreamAccumulator(REQUESTED_MODEL).add(
            _event(
                "response.completed",
                response=_response([{**FUNCTION_CALL_ITEM, "arguments": "[1, 2]"}]),
            )
        )

    trunc_raw = _response(
        [REASONING_ITEM, {**FUNCTION_CALL_ITEM, "arguments": '{"note": "private'}],
        **INCOMPLETE_MAX_TOKENS,
    )
    acc_trunc = OpenAIStreamAccumulator(REQUESTED_MODEL)
    assert acc_trunc.add(_event("response.incomplete", response=trunc_raw)) == []
    assert acc_trunc.finish() == response_to_llm_response(
        trunc_raw, model=REQUESTED_MODEL
    )

    with pytest.raises(OpenAIResponseError, match="without a response"):
        OpenAIStreamAccumulator(REQUESTED_MODEL).add(_event("response.completed"))

    acc_unfin = OpenAIStreamAccumulator(REQUESTED_MODEL)
    acc_unfin.add(_event("response.output_text.delta", delta="partial"))
    with pytest.raises(OpenAIResponseError, match="ended without a final response"):
        acc_unfin.finish()
