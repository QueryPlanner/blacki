"""Tests for the OpenAI Responses ADK adapter."""

from __future__ import annotations

import copy
import json
import logging
import re
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import httpx
import pytest
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from openai import AsyncOpenAI

from blacki.core.exceptions import (
    ConfigurationError,
    ProviderAuthenticationError,
    ProviderError,
    ProviderPermissionError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderServerError,
)
from blacki.core.openai_identity import workload_identity
from blacki.core.validation import validate_api_keys
from blacki.models.factory import build_model
from blacki.models.openai.items import StoredItem, item_metadata, stored_item
from blacki.models.openai.request import OpenAIRequestError
from blacki.models.openai.responses import (
    DEFAULT_BASE_URL,
    SESSION_LABEL_KEY,
    OpenAIResponsesLlm,
)
from blacki.runtime.lifecycle import attach_cost_metadata, begin_cost_capture

MODEL = "gpt-6.1-terra"
DATED_MODEL = "gpt-6.1-terra-2026-06-01"
KEY = "test-key"
REQUEST_ID = "req_test_0001"
CALL_ID = "call_AbC123xyz"
PROMPT_MARKER = "PROMPT-SECRET-TEXT"
ENCRYPTED = "ENC_fixture_reasoning_blob"
REASONING_SUMMARY = "Checking the meal log first."
MESSAGE_TEXT = "You logged two meals."
TOOL_OUTPUT = '{"meals": []}'
ADAPTER_PROMPT = "Handle the requests as specified in the System Instruction."
LOGGER_NAME = "blacki.models.openai.responses"

REASONING_ITEM: dict[str, Any] = {
    "id": "rs_0a1b2c3d",
    "type": "reasoning",
    "summary": [{"type": "summary_text", "text": REASONING_SUMMARY}],
    "encrypted_content": ENCRYPTED,
}
FUNCTION_CALL_ITEM: dict[str, Any] = {
    "id": "fc_7g8h9i0j",
    "type": "function_call",
    "call_id": CALL_ID,
    "name": "list_meals",
    "arguments": '{"date": "2026-11-12"}',
    "status": "completed",
}
MESSAGE_ITEM: dict[str, Any] = {
    "id": "msg_4e5f6a7b",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "phase": "final_answer",
    "content": [{"type": "output_text", "text": MESSAGE_TEXT, "annotations": []}],
}
USAGE: dict[str, Any] = {
    "input_tokens": 1200,
    "input_tokens_details": {"cached_tokens": 1024},
    "output_tokens": 340,
    "output_tokens_details": {"reasoning_tokens": 256},
    "total_tokens": 1540,
}


def _response(
    output: list[dict[str, Any]],
    *,
    status: str = "completed",
    incomplete_reason: str | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "resp_0123",
        "object": "response",
        "created_at": 1_790_000_000,
        "model": DATED_MODEL,
        "status": status,
        "output": output,
        "usage": USAGE,
        "error": error,
        "incomplete_details": {"reason": incomplete_reason}
        if incomplete_reason
        else None,
        "store": False,
    }


def _event(event_type: str, sequence: int, **fields: Any) -> dict[str, Any]:
    return {"type": event_type, "sequence_number": sequence, **fields}


def _text_delta(seq: int, delta: str, *, output_index: int = 0) -> dict[str, Any]:
    return _event(
        "response.output_text.delta",
        seq,
        item_id=MESSAGE_ITEM["id"],
        output_index=output_index,
        content_index=0,
        delta=delta,
    )


def _stream_turn(final: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _event("response.created", 0, response=_response([], status="in_progress")),
        _event(
            "response.reasoning_summary_text.delta",
            1,
            item_id=REASONING_ITEM["id"],
            output_index=0,
            summary_index=0,
            delta="Checking ",
        ),
        _event(
            "response.reasoning_summary_text.delta",
            2,
            item_id=REASONING_ITEM["id"],
            output_index=0,
            summary_index=0,
            delta="the meal log first.",
        ),
        _event("response.output_item.done", 3, output_index=0, item=REASONING_ITEM),
        _text_delta(4, "You logged ", output_index=1),
        _text_delta(5, "two meals.", output_index=1),
        _event("response.output_item.done", 6, output_index=1, item=MESSAGE_ITEM),
        _event("response.output_item.done", 7, output_index=2, item=FUNCTION_CALL_ITEM),
        _event("response.completed", 8, response=final),
    ]


def _json_reply(body: dict[str, Any], status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=body, headers={"x-request-id": REQUEST_ID})


def _error_reply(
    status: int,
    *,
    code: str | None,
    param: str | None = None,
    message: str = "Request failed.",
) -> httpx.Response:
    return _json_reply(
        {
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": param,
                "code": code,
            }
        },
        status,
    )


def _sse_text(events: list[dict[str, Any]]) -> str:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def _sse_reply(events: list[dict[str, Any]]) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, text=_sse_text(events)
    )


class _TrackedBody(httpx.AsyncByteStream):
    def __init__(self, text: str) -> None:
        self._data = text.encode()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._data

    async def aclose(self) -> None:
        self.closed = True


class _Server:
    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self._replies = list(replies)
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(json.loads(request.content))
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class _Transport(httpx.AsyncBaseTransport):
    def __init__(self, server: _Server) -> None:
        self._mock = httpx.MockTransport(server)
        self.closes = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._mock.handle_async_request(request)

    async def aclose(self) -> None:
        self.closes += 1
        await self._mock.aclose()


def _llm(
    server: _Server,
    *,
    transports: list[_Transport] | None = None,
    captures: list[tuple[float, int]] | None = None,
    max_retries: int = 0,
    model: str = MODEL,
    standby_key: str = "",
    ledger_path: Path | None = None,
) -> OpenAIResponsesLlm:
    def factory(timeout: float, retries: int) -> AsyncOpenAI:
        if captures is not None:
            captures.append((timeout, retries))
        transport = _Transport(server)
        if transports is not None:
            transports.append(transport)
        return AsyncOpenAI(
            api_key=KEY,
            base_url=DEFAULT_BASE_URL,
            http_client=httpx.AsyncClient(transport=transport),
            timeout=timeout,
            max_retries=retries,
        )

    return OpenAIResponsesLlm(
        model,
        api_key=KEY,
        standby_key=standby_key,
        max_retries=max_retries,
        client_factory=factory,
        ledger_path=ledger_path,
    )


def _user_text(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def _user_message(text: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "input_text", "text": text}]}


def _tool_result() -> types.Content:
    return types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=CALL_ID, name="list_meals", response={"meals": []}
                )
            )
        ],
    )


def _history() -> list[types.Content]:
    return [
        _user_text("Log my lunch"),
        types.Content(
            role="model",
            parts=[
                types.Part(
                    text=REASONING_SUMMARY,
                    thought=True,
                    part_metadata=item_metadata(MODEL, REASONING_ITEM),
                ),
                types.Part(
                    function_call=types.FunctionCall(
                        id=CALL_ID, name="list_meals", args={"date": "2026-11-12"}
                    ),
                    part_metadata=item_metadata(MODEL, FUNCTION_CALL_ITEM),
                ),
            ],
        ),
        _tool_result(),
    ]


def _request(
    contents: list[types.Content] | None = None,
    *,
    model: str | None = None,
    config: types.GenerateContentConfig | None = None,
) -> LlmRequest:
    return LlmRequest(
        model=model,
        contents=[_user_text("hello")] if contents is None else contents,
        config=types.GenerateContentConfig() if config is None else config,
    )


def _labelled_request(
    label: str, contents: list[types.Content] | None = None
) -> LlmRequest:
    return _request(
        contents, config=types.GenerateContentConfig(labels={SESSION_LABEL_KEY: label})
    )


async def _collect(
    llm: OpenAIResponsesLlm, request: LlmRequest, *, stream: bool = False
) -> list[LlmResponse]:
    return [r async for r in llm.generate_content_async(request, stream=stream)]


def _reasoning_items(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in body["input"] if item.get("type") == "reasoning"]


async def test_init_validation_credential_isolation_and_client_urls() -> None:
    for kwargs, msg in (
        ({"api_key": ""}, "OpenAI API key is required."),
        ({"api_key": "   "}, "OpenAI API key is required."),
        ({"api_key": KEY, "timeout_seconds": 0}, "OpenAI timeout must be positive."),
        (
            {"api_key": KEY, "max_retries": -1},
            "OpenAI max_retries must be non-negative.",
        ),
    ):
        with pytest.raises(ValueError, match=re.escape(msg)):
            OpenAIResponsesLlm(MODEL, **kwargs)

    llm = OpenAIResponsesLlm(MODEL, api_key=KEY)
    for cand in (llm, copy.deepcopy(llm), llm.model_copy(deep=True)):
        assert KEY not in repr(cand) and KEY not in str(cand.model_dump())
        assert cand.model == MODEL

    custom = OpenAIResponsesLlm(
        MODEL, api_key=KEY, base_url="https://proxy.example.test/v1/"
    )
    for instance, expected in (
        (llm, DEFAULT_BASE_URL),
        (custom, "https://proxy.example.test/v1"),
    ):
        client = instance._create_client(5.0, 0)
        try:
            assert isinstance(client, AsyncOpenAI)
            assert str(client.base_url).rstrip("/") == expected
        finally:
            await client.close()


async def test_non_streamed_and_streamed_turns_match() -> None:
    server = _Server(_json_reply(_response([REASONING_ITEM, FUNCTION_CALL_ITEM])))
    cfg = types.GenerateContentConfig(
        system_instruction="Be brief.",
        http_options=types.HttpOptions(extra_body={"reasoning": {"effort": "high"}}),
    )
    [res] = await _collect(
        _llm(server), _request([_user_text("Log my lunch")], config=cfg)
    )
    assert str(server.requests[0].url) == f"{DEFAULT_BASE_URL}/responses"
    assert server.requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert server.bodies[0] == {
        "model": MODEL,
        "input": [_user_message("Log my lunch")],
        "instructions": "Be brief.",
        "reasoning": {"effort": "high", "summary": "auto"},
        "include": ["reasoning.encrypted_content"],
        "store": False,
        "stream": False,
    }
    assert res.partial is False and res.model_version == DATED_MODEL
    assert res.content is not None and res.content.parts is not None
    thought, call = res.content.parts
    assert thought.thought is True and thought.text == REASONING_SUMMARY
    assert call.function_call == types.FunctionCall(
        id=CALL_ID, name="list_meals", args={"date": "2026-11-12"}
    )
    assert stored_item(thought) == StoredItem(model=MODEL, item=REASONING_ITEM)
    assert stored_item(call) == StoredItem(model=MODEL, item=FUNCTION_CALL_ITEM)
    assert res.usage_metadata is not None
    assert (
        res.usage_metadata.prompt_token_count,
        res.usage_metadata.cached_content_token_count,
        res.usage_metadata.candidates_token_count,
        res.usage_metadata.thoughts_token_count,
    ) == (1200, 1024, 340, 256)

    final = _response([REASONING_ITEM, MESSAGE_ITEM, FUNCTION_CALL_ITEM])
    streamed = await _collect(
        _llm(_Server(_sse_reply(_stream_turn(final)))), _request(), stream=True
    )
    plain = await _collect(_llm(_Server(_json_reply(final))), _request())
    *partials, last = streamed
    assert [r.partial for r in partials] == [True] * 4
    assert [
        (bool(r.content.parts[0].thought), r.content.parts[0].text)
        for r in partials
        if r.content and r.content.parts
    ] == [
        (True, "Checking "),
        (True, "the meal log first."),
        (False, "You logged "),
        (False, "two meals."),
    ]
    assert last.partial is False and last.content == plain[0].content
    assert last.usage_metadata == plain[0].usage_metadata


@pytest.mark.parametrize(
    ("reason", "finish"),
    [
        ("max_output_tokens", types.FinishReason.MAX_TOKENS),
        ("content_filter", types.FinishReason.SAFETY),
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_incomplete_turn_finish_reason(
    reason: str, finish: types.FinishReason, stream: bool
) -> None:
    body = _response([MESSAGE_ITEM], status="incomplete", incomplete_reason=reason)
    reply = (
        _sse_reply(
            [_text_delta(1, "Partial"), _event("response.incomplete", 2, response=body)]
        )
        if stream
        else _json_reply(body)
    )
    responses = await _collect(_llm(_Server(reply)), _request(), stream=stream)
    assert [r.partial for r in responses] == ([True, False] if stream else [False])
    assert responses[-1].finish_reason == finish and responses[-1].error_code == finish


async def test_refusal_failed_status_and_early_stream_close() -> None:
    refusal = {
        "id": "msg_refusal",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": "final_answer",
        "content": [{"type": "refusal", "refusal": "I can't help with that."}],
    }
    srv = _Server(_json_reply(_response([refusal])))
    [res] = await _collect(_llm(srv), _request())
    assert (
        res.content
        and res.content.parts
        and res.content.parts[0].text == "I can't help with that."
    )
    assert len(srv.bodies) == 1

    failed_body = _response(
        [],
        status="failed",
        error={"code": "server_error", "message": f"Internal {PROMPT_MARKER}"},
    )
    with pytest.raises(ProviderError) as info:
        await _collect(_llm(_Server(_json_reply(failed_body))), _request())
    assert info.value.code == "server_error" and info.value.status is None
    assert PROMPT_MARKER not in str(info.value)

    err_payload = {"error": {"message": PROMPT_MARKER, "code": "server_error"}}
    sdk_err = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=f"data: {json.dumps(err_payload)}\n\n",
    )
    with pytest.raises(ProviderError) as info2:
        await _collect(_llm(_Server(sdk_err)), _request(), stream=True)
    assert type(info2.value) is ProviderError and info2.value.code == "server_error"
    assert PROMPT_MARKER not in str(info2.value)

    transports: list[_Transport] = []
    body = _TrackedBody(_sse_text(_stream_turn(_response([MESSAGE_ITEM]))))
    s_close = _Server(
        httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)
    )
    responses = _llm(s_close, transports=transports).generate_content_async(
        _request(), stream=True
    )
    first = await anext(responses)
    await responses.aclose()
    assert (
        first.partial is True
        and body.closed is True
        and [t.closes for t in transports] == [1]
    )


@pytest.mark.parametrize(
    ("events", "partials", "code"),
    [
        (
            [
                _text_delta(1, "Hel"),
                _event(
                    "response.failed",
                    2,
                    response=_response(
                        [],
                        status="failed",
                        error={
                            "code": "server_error",
                            "message": f"Internal {PROMPT_MARKER}",
                        },
                    ),
                ),
            ],
            ["Hel"],
            "server_error",
        ),
        (
            [
                _event(
                    "error",
                    1,
                    code="rate_limit_exceeded",
                    message=f"Slow {PROMPT_MARKER}",
                    param=None,
                )
            ],
            [],
            "rate_limit_exceeded",
        ),
        ([_text_delta(1, "Hi")], ["Hi"], None),
    ],
)
async def test_stream_failures_raise_after_partials(
    events: list[dict[str, Any]], partials: list[str], code: str | None
) -> None:
    llm = _llm(_Server(_sse_reply(events)))
    received: list[str | None] = []
    with pytest.raises(ProviderError) as info:
        async for r in llm.generate_content_async(_request(), stream=True):
            assert r.content and r.content.parts
            received.append(r.content.parts[0].text)
    assert (
        received == partials and info.value.code == code and info.value.status is None
    )
    assert PROMPT_MARKER not in str(info.value)


async def test_reasoning_replay_retry_and_session_scoping(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Unchanged replay across turns
    srv_replay = _Server(
        _json_reply(_response([REASONING_ITEM, FUNCTION_CALL_ITEM])),
        _json_reply(_response([MESSAGE_ITEM])),
    )
    llm_replay = _llm(srv_replay)
    [first] = await _collect(llm_replay, _request([_user_text("Log my lunch")]))
    assert first.content is not None
    await _collect(
        llm_replay,
        _request([_user_text("Log my lunch"), first.content, _tool_result()]),
    )
    assert srv_replay.bodies[1]["input"] == [
        _user_message("Log my lunch"),
        REASONING_ITEM,
        FUNCTION_CALL_ITEM,
        {"type": "function_call_output", "call_id": CALL_ID, "output": TOOL_OUTPUT},
    ]

    # Retry once then skip for subsequent calls, without logging secrets
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)
    srv_retry = _Server(
        _error_reply(
            400, code="invalid_encrypted_content", message=f"Invalid {PROMPT_MARKER}"
        ),
        _json_reply(_response([MESSAGE_ITEM])),
        _json_reply(_response([MESSAGE_ITEM])),
    )
    llm_retry = _llm(srv_retry)
    await _collect(llm_retry, _request(_history()))
    await _collect(llm_retry, _request(_history()))
    assert [_reasoning_items(b) for b in srv_retry.bodies] == [[REASONING_ITEM], [], []]
    assert "code=invalid_encrypted_content" in caplog.text
    for secret in (PROMPT_MARKER, ENCRYPTED, REASONING_SUMMARY):
        assert secret not in caplog.text

    # Streamed retry
    srv_stream = _Server(
        _error_reply(400, code="invalid_encrypted_content"),
        _sse_reply(_stream_turn(_response([MESSAGE_ITEM]))),
    )
    stream_res = await _collect(_llm(srv_stream), _request(_history()), stream=True)
    assert stream_res[-1].partial is False
    assert [_reasoning_items(b) for b in srv_stream.bodies] == [[REASONING_ITEM], []]
    assert srv_stream.bodies[1]["stream"] is True

    # Failed retry does not downgrade; new adapter instance resets downgrade
    srv_fail = _Server(
        _error_reply(400, code="invalid_encrypted_content"),
        _error_reply(400, code="invalid_prompt"),
        _json_reply(_response([MESSAGE_ITEM])),
    )
    llm_fail = _llm(srv_fail)
    with pytest.raises(ProviderRequestError) as info:
        await _collect(llm_fail, _request(_history()))
    assert info.value.code == "invalid_prompt" and len(srv_fail.bodies) == 2
    await _collect(llm_fail, _request(_history()))
    assert _reasoning_items(srv_fail.bodies[2]) == [REASONING_ITEM]

    srv_new = _Server(
        _error_reply(400, code="invalid_encrypted_content"),
        _json_reply(_response([MESSAGE_ITEM])),
        _json_reply(_response([MESSAGE_ITEM])),
    )
    await _collect(_llm(srv_new), _request(_history()))
    await _collect(_llm(srv_new), _request(_history()))
    assert _reasoning_items(srv_new.bodies[2]) == [REASONING_ITEM]

    # Session-scoped downgrade & unlabelled model downgrade; label never sent
    for r1, r2, r3 in (
        (
            _labelled_request("session-a", _history()),
            _labelled_request("session-a", _history()),
            _labelled_request("session-b", _history()),
        ),
        (
            _request(_history()),
            _request(_history()),
            _labelled_request("session-a", _history()),
        ),
    ):
        srv_s = _Server(
            _error_reply(400, code="invalid_encrypted_content"),
            _json_reply(_response([MESSAGE_ITEM])),
            _json_reply(_response([MESSAGE_ITEM])),
            _json_reply(_response([MESSAGE_ITEM])),
        )
        llm_s = _llm(srv_s)
        for req in (r1, r2, r3):
            await _collect(llm_s, req)
        assert [_reasoning_items(b) for b in srv_s.bodies] == [
            [REASONING_ITEM],
            [],
            [],
            [REASONING_ITEM],
        ]
        assert "labels" not in srv_s.bodies[0] and "session-a" not in json.dumps(
            srv_s.bodies[0]
        )


@pytest.mark.parametrize(
    ("code", "param", "should_retry"),
    [
        ("invalid_encrypted_content", None, True),
        ("invalid_prompt", "input[1]", True),
        ("invalid_prompt", "input[1].encrypted_content", True),
        ("invalid_prompt", "input[0]", False),
        ("invalid_prompt", "input[2]", False),
        ("invalid_prompt", "input[99]", False),
        ("invalid_prompt", "instructions", False),
        ("invalid_prompt", None, False),
    ],
)
async def test_reasoning_rejection_detection_matrix(
    code: str, param: str | None, should_retry: bool
) -> None:
    replies: list[httpx.Response] = [_error_reply(400, code=code, param=param)]
    if should_retry:
        replies.append(_json_reply(_response([MESSAGE_ITEM])))
    srv = _Server(*replies)
    if should_retry:
        [res] = await _collect(_llm(srv), _request(_history()))
        assert (
            res.content
            and res.content.parts
            and res.content.parts[0].text == MESSAGE_TEXT
        )
        assert len(srv.bodies) == 2 and _reasoning_items(srv.bodies[1]) == []
    else:
        with pytest.raises(ProviderRequestError) as info:
            await _collect(_llm(srv), _request(_history()))
        assert (
            len(srv.bodies) == 1
            and info.value.status == 400
            and info.value.code == code
        )


async def test_invalid_encrypted_content_without_reasoning_not_retried() -> None:
    srv = _Server(_error_reply(400, code="invalid_encrypted_content"))
    with pytest.raises(ProviderRequestError) as info:
        await _collect(_llm(srv), _request())
    assert len(srv.bodies) == 1 and info.value.code == "invalid_encrypted_content"


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (401, ProviderAuthenticationError),
        (403, ProviderPermissionError),
        (404, ProviderRequestError),
        (429, ProviderRateLimitError),
        (500, ProviderServerError),
        (302, ProviderError),
    ],
)
async def test_http_errors_map_without_leaking_secrets(
    status: int, error_type: type[ProviderError]
) -> None:
    if status == 302:
        reply = httpx.Response(302, headers={"x-request-id": REQUEST_ID})
    else:
        code = "invalid_api_key" if status == 401 else f"status_{status}"
        reply = _error_reply(
            status, code=code, message=f"Key: {KEY}. Prompt: {PROMPT_MARKER}"
        )
    with pytest.raises(error_type) as info:
        await _collect(_llm(_Server(reply)), _request([_user_text(PROMPT_MARKER)]))
    err = info.value
    assert type(err) is error_type and err.status == status and err.provider == "openai"
    assert KEY not in str(err) and PROMPT_MARKER not in str(err)


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("refused"), httpx.ReadTimeout("timed out")],
)
async def test_connection_failures_map_to_server_error(
    failure: httpx.HTTPError,
) -> None:
    with pytest.raises(ProviderServerError) as info:
        await _collect(_llm(_Server(failure)), _request())
    assert (info.value.status, info.value.code, info.value.request_id) == (
        None,
        None,
        None,
    )
    assert str(info.value) == "openai server or network error."


async def test_preflight_validation_empty_history_model_normalization_and_options() -> (
    None
):
    srv_bad = _Server()
    with pytest.raises(OpenAIRequestError, match="response_mime_type"):
        await _collect(
            _llm(srv_bad),
            _request(
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            ),
        )
    assert srv_bad.bodies == []

    srv_empty = _Server(_json_reply(_response([MESSAGE_ITEM])))
    await _collect(_llm(srv_empty), _request([]))
    assert srv_empty.bodies[0]["input"] == [_user_message(ADAPTER_PROMPT)]

    for req_model, expected in (
        (None, "gpt-6-luna"),
        ("openrouter/openai/GPT-6.1-Terra", MODEL),
    ):
        srv_m = _Server(_json_reply(_response([MESSAGE_ITEM])))
        await _collect(_llm(srv_m, model="gpt-6-luna"), _request(model=req_model))
        assert srv_m.bodies[0]["model"] == expected

    captures: list[tuple[float, int]] = []
    srv_opt = _Server(
        _json_reply(_response([MESSAGE_ITEM])), _json_reply(_response([MESSAGE_ITEM]))
    )
    tuned = types.GenerateContentConfig(
        http_options=types.HttpOptions(
            timeout=5_000, retry_options=types.HttpRetryOptions(attempts=4)
        )
    )
    await _collect(_llm(srv_opt, captures=captures), _request(config=tuned))
    await _collect(_llm(srv_opt, captures=captures, max_retries=2), _request())
    assert captures == [(5.0, 3), (120.0, 2)]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_final_response_hook_and_ledger_recording(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stream: bool
) -> None:
    reply_fn = lambda: (  # noqa: E731
        _sse_reply(_stream_turn(_response([MESSAGE_ITEM])))
        if stream
        else _json_reply(_response([MESSAGE_ITEM]))
    )
    ledger_path = tmp_path / f"costs_{stream}.db"
    begin_cost_capture(user_id="u", session_id="s", invocation_id="inv")
    responses = await _collect(
        _llm(_Server(reply_fn()), ledger_path=ledger_path), _request(), stream=stream
    )
    assert attach_cost_metadata(responses[-1]) is not None
    with closing(sqlite3.connect(ledger_path)) as conn:
        rows = conn.execute(
            "SELECT cost_kind, estimated_cost_nano_usd FROM llm_usage_ledger"
        ).fetchall()
    assert len(rows) == 1 and rows[0][0] == "estimate" and rows[0][1] > 0

    hooked: list[tuple[LlmResponse, str]] = []

    async def record(
        self: OpenAIResponsesLlm, response: LlmResponse, *, model: str
    ) -> None:
        hooked.append((response, model))

    monkeypatch.setattr(OpenAIResponsesLlm, "_after_final_response", record)
    res2 = await _collect(
        _llm(_Server(reply_fn())),
        _request(model="openrouter/openai/GPT-6.1-Terra"),
        stream=stream,
    )
    assert len(hooked) == 1 and hooked[0] == (res2[-1], MODEL)


async def test_client_closure_and_missing_usage(tmp_path: Path) -> None:
    for replies, stream in (
        ([_json_reply(_response([MESSAGE_ITEM]))], False),
        ([_sse_reply(_stream_turn(_response([MESSAGE_ITEM])))], True),
        (
            [
                _error_reply(400, code="invalid_encrypted_content"),
                _json_reply(_response([MESSAGE_ITEM])),
            ],
            False,
        ),
    ):
        transports: list[_Transport] = []
        await _collect(
            _llm(_Server(*replies), transports=transports),
            _request(_history()),
            stream=stream,
        )
        assert [t.closes for t in transports] == [1]

    err_transports: list[_Transport] = []
    with pytest.raises(ProviderAuthenticationError):
        await _collect(
            _llm(
                _Server(_error_reply(401, code="invalid_api_key")),
                transports=err_transports,
            ),
            _request(),
        )
    assert [t.closes for t in err_transports] == [1]

    llm = _llm(
        _Server(_json_reply(_response([MESSAGE_ITEM]))), ledger_path=tmp_path / "c.db"
    )
    await llm._after_final_response(LlmResponse(partial=False), model=MODEL)
    assert not (tmp_path / "c.db").exists()


@pytest.mark.parametrize("mode", ["normal", "stream", "verify"])
async def test_same_model_standby_after_rejected_key(
    mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    final = _response([MESSAGE_ITEM])
    final["model"] = "gpt-6-luna"
    success = (
        _sse_reply(_stream_turn(final)) if mode == "stream" else _json_reply(final)
    )
    srv = _Server(_error_reply(401, code="expired_secret_key"), success)
    llm = _llm(srv, model="gpt-6-luna", standby_key=" second-key ")
    if mode == "verify":
        await llm.verify_chat_model("gpt-6-luna")
    else:
        await _collect(llm, _request(), stream=mode == "stream")
    assert srv.bodies[0] == srv.bodies[1]
    assert srv.bodies[1]["model"] == "gpt-6-luna"
    assert [req.headers["authorization"] for req in srv.requests] == [
        f"Bearer {KEY}",
        "Bearer second-key",
    ]
    assert llm._api_key == "second-key"
    assert "second-key" not in caplog.text + repr(llm) + str(llm.model_dump())


@pytest.mark.parametrize(
    ("status", "standby", "attempts"),
    [(401, KEY, 1), (401, "other", 2), (403, "other", 1)],
)
async def test_standby_never_loops_or_bypasses_permission_denial(
    status: int, standby: str, attempts: int
) -> None:
    srv = _Server(*[_error_reply(status, code="denied") for _ in range(attempts)])
    llm = _llm(srv, model="gpt-6-luna", standby_key=standby)
    with pytest.raises(
        ProviderAuthenticationError if status == 401 else ProviderPermissionError
    ):
        await _collect(llm, _request())
    assert len(srv.requests) == attempts and llm._api_key == KEY


@pytest.fixture
def projected_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    token = tmp_path / "token"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ROOT_AGENT_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_IDENTITY_PROVIDER_ID", "provider-test")
    monkeypatch.setenv("OPENAI_SERVICE_ACCOUNT_ID", "user-test")
    monkeypatch.setenv("OPENAI_SUBJECT_TOKEN_FILE", str(token))
    return token


@pytest.mark.parametrize(
    "missing", ["OPENAI_IDENTITY_PROVIDER_ID", "OPENAI_SERVICE_ACCOUNT_ID"]
)
def test_partial_identity_cannot_fall_back(
    projected_token: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.delenv(missing)
    with pytest.raises(ConfigurationError, match=missing):
        build_model()


@pytest.mark.parametrize("conflict", ["OPENAI_CUSTOM_HEADERS", "OPENAI_ADMIN_KEY"])
def test_reject_identity_overrides(
    projected_token: Path, monkeypatch: pytest.MonkeyPatch, conflict: str
) -> None:
    monkeypatch.setenv(conflict, "override")
    with pytest.raises(ConfigurationError, match="Remove custom"):
        validate_api_keys()


@pytest.mark.parametrize(
    "kwargs",
    [{"api_key": KEY}, {"standby_key": KEY}, {"base_url": "https://example.org"}],
)
def test_identity_requires_direct_endpoint_and_no_keys(
    projected_token: Path, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="OpenAI endpoint"):
        OpenAIResponsesLlm(model="gpt-6-luna", identity=workload_identity(), **kwargs)


@pytest.mark.parametrize("fail_again", [True, False])
async def test_identity_uses_cached_access_and_renews_only_rejected_request(
    projected_token: Path, monkeypatch: pytest.MonkeyPatch, fail_again: bool
) -> None:
    validate_api_keys()
    monkeypatch.setenv("OPENAI_API_KEY", "unused-primary")
    monkeypatch.setenv("OPENAI_API_KEY_STANDBY", "unused-standby")
    model = build_model()
    assert isinstance(model, OpenAIResponsesLlm)
    assert model.model == "gpt-6-luna" and not model._api_key and not model._standby_key
    projected_token.write_text("signed-one")
    exchanged: list[str] = []
    delivered: list[str] = []

    def exchange(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://auth.openai.com/oauth/token"
        payload = json.loads(request.content)
        assert payload["identity_provider_id"] == "provider-test"
        assert payload["service_account_id"] == "user-test"
        exchanged.append(payload["subject_token"])
        return _json_reply(
            {"access_token": f"access-{len(exchanged)}", "expires_in": 3600}
        )

    async def deliver(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert json.loads(request.content)["model"] == "gpt-6-luna"
        delivered.append(request.headers["authorization"])
        if len(delivered) == 2 or (len(delivered) == 3 and fail_again):
            return _error_reply(
                401, code="invalid_token", message="private-provider-text"
            )
        return _json_reply(
            {**_response([MESSAGE_ITEM]), "model": "gpt-6-luna", "usage": None}
        )

    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        create_autospec(
            httpx.HTTPTransport.handle_request, spec_set=True, side_effect=exchange
        ),
    )
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport,
        "handle_async_request",
        create_autospec(
            httpx.AsyncHTTPTransport.handle_async_request,
            spec_set=True,
            side_effect=deliver,
        ),
    )
    await model.verify_chat_model("gpt-6-luna")
    fresh = projected_token.with_suffix(".next")
    fresh.write_text("signed-two")
    fresh.replace(projected_token)
    if fail_again:
        with pytest.raises(ProviderAuthenticationError, match="workload_identity"):
            await _collect(model, _request())
    else:
        assert (await _collect(model, _request()))[0].content
        await model.verify_chat_model("gpt-6-luna")
    assert exchanged == ["signed-one", "signed-two"]
    assert delivered == ["Bearer access-1", "Bearer access-1", "Bearer access-2"] + (
        [] if fail_again else ["Bearer access-2"]
    )
    redacted = repr(model) + model.model_dump_json()
    assert all(
        x not in redacted for x in ("access-", "signed-", "unused-", "provider-test")
    )


@pytest.mark.parametrize(
    "failure", ["missing", "empty", "denied", "transport", "invalid"]
)
async def test_workload_failure_is_redacted_without_key_retry(
    projected_token: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    if failure != "missing":
        projected_token.write_text("" if failure == "empty" else "private-assertion")
    model = build_model()
    assert isinstance(model, OpenAIResponsesLlm)
    reply = create_autospec(httpx.HTTPTransport.handle_request, spec_set=True)
    if failure == "transport":
        reply.side_effect = httpx.ConnectError("private-assertion")
    else:
        reply.return_value = _json_reply(
            {"error": "invalid_grant", "error_description": "private-assertion"},
            400 if failure == "denied" else 200,
        )
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
    send = create_autospec(httpx.AsyncHTTPTransport.handle_async_request, spec_set=True)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    with pytest.raises(ProviderAuthenticationError, match="workload_identity") as error:
        await model.verify_chat_model("gpt-6-luna")
    assert "private-assertion" not in str(error.value) + caplog.text
    assert reply.call_count == (0 if failure in {"missing", "empty"} else 1)
    send.assert_not_called()
