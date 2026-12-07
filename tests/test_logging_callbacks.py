# mypy: disable-error-code="no-untyped-def"
"""Unit tests for observability lifecycle callbacks."""

import logging
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import pytest
from conftest import (
    MockBaseTool,
    MockContent,
    MockLlmRequest,
    MockLlmResponse,
    MockLoggingCallbackContext,
    MockState,
    MockToolContext,
)
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from blacki.models.openai_items import item_metadata
from blacki.observability.lifecycle import LoggingCallbacks

_ENCRYPTED_FIXTURE = "ENC_fixture_reasoning_blob"
_REASONING_ITEM = {
    "id": "rs_redaction",
    "type": "reasoning",
    "summary": [{"type": "summary_text", "text": "Checking the meal log."}],
    "encrypted_content": _ENCRYPTED_FIXTURE,
}
_ANSWER_ITEM = {
    "id": "msg_redaction",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "phase": "final_answer",
    "content": [
        {"type": "output_text", "text": "Two meals logged.", "annotations": []}
    ],
}
_LEAKED_FRAGMENTS = (
    _ENCRYPTED_FIXTURE,
    "encrypted_content",
    "blacki_openai",
    "part_metadata",
    "thought_signature",
)


def _replayed_content() -> types.Content:
    return types.Content(
        role="model",
        parts=[
            types.Part(
                text="Checking the meal log.",
                thought=True,
                thought_signature=b"signature-bytes",
                part_metadata=item_metadata("gpt-6.1-terra", _REASONING_ITEM),
            ),
            types.Part(
                text="Two meals logged.",
                part_metadata=item_metadata("gpt-6.1-terra", _ANSWER_ITEM),
            ),
        ],
    )


def test_logger_injection_and_levels(
    mock_logging_callback_context: MockLoggingCallbackContext,
    caplog: pytest.LogCaptureFixture,
) -> None:
    default_cb = LoggingCallbacks()
    assert default_cb.logger.name == "blacki.callbacks"

    custom = logging.getLogger("test.custom.logger")
    custom.setLevel(logging.DEBUG)
    cb = LoggingCallbacks(logger=custom)
    assert cb.logger is custom

    caplog.set_level(logging.DEBUG, logger="test.custom.logger")
    cb.before_agent(mock_logging_callback_context)  # type: ignore[arg-type]
    cb.after_agent(mock_logging_callback_context)  # type: ignore[arg-type]
    recs = [r.message for r in caplog.records if r.name == "test.custom.logger"]
    assert any("Starting agent" in m for m in recs)
    assert any("Leaving agent" in m for m in recs)

    caplog.set_level(logging.INFO)
    caplog.clear()
    default_cb.before_agent(mock_logging_callback_context)  # type: ignore[arg-type]
    assert [r.levelname for r in caplog.records] == ["INFO"]
    assert "Starting agent" in caplog.records[0].message


def test_full_lifecycle_callbacks_capture_content_and_return_none(
    mock_logging_callback_context: MockLoggingCallbackContext,
    mock_tool_context: MockToolContext,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.DEBUG)
    cb = LoggingCallbacks()
    ctx = MockLoggingCallbackContext(
        agent_name="my_agent",
        invocation_id="inv-789",
        user_content=MockContent({"text": "private-user-message"}),
    )
    req = MockLlmRequest(
        [
            MockContent({"role": "system", "text": "sys"}),
            MockContent({"role": "user", "text": "private-model-request"}),
        ]
    )
    resp = MockLlmResponse(MockContent({"text": "private-model-response"}))
    tctx = MockToolContext(user_content=MockContent({"text": "private-tool-context"}))
    tool = MockBaseTool(name="calculator")

    monkeypatch.setattr(
        "blacki.observability.lifecycle.attach_cost_metadata",
        lambda _r: {
            "cost_usd": 0.01,
            "upstream_cost_usd": 0.009,
            "cost_kind": "reported",
        },
    )
    cb.before_agent(ctx)  # type: ignore[arg-type]
    cb.after_agent(ctx)  # type: ignore[arg-type]
    cb.before_model(ctx, req)  # type: ignore[arg-type]
    cb.after_model(ctx, resp)  # type: ignore[arg-type]
    assert cast(Any, cb.before_tool)(tool, {"x": "private-arg"}, tctx) is None
    assert (
        cast(Any, cb.after_tool)(tool, {"x": "private-arg"}, tctx, {"r": "private-res"})
        is None
    )

    for expected in (
        "*** Starting agent 'my_agent' with invocation_id 'inv-789' ***",
        "*** Leaving agent 'my_agent' with invocation_id 'inv-789' ***",
        "*** Before LLM call for agent 'my_agent'",
        "*** After LLM call for agent 'my_agent'",
        "*** Before invoking tool 'calculator'",
        "*** After invoking tool 'calculator'",
        "LLM request contains 2 messages:",
        "Content 1: {'role': 'system'",
        "EventActions:",
        "LLM cost captured",
        "private-user-message",
        "private-model-request",
        "private-model-response",
        "private-tool-context",
        "private-arg",
        "private-res",
    ):
        assert expected in caplog.text


def test_callbacks_skip_absent_content_and_log_state_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    cb = LoggingCallbacks()
    ctx = MockLoggingCallbackContext(state=MockState({}), user_content=None)
    tctx = MockToolContext(user_content=None)
    tool = MockBaseTool()

    cb.before_agent(ctx)  # type: ignore[arg-type]
    cb.after_agent(ctx)  # type: ignore[arg-type]
    cb.before_model(ctx, MockLlmRequest())  # type: ignore[arg-type]
    cb.after_model(ctx, MockLlmResponse(content=None))  # type: ignore[arg-type]
    cb.before_tool(tool, {}, tctx)  # type: ignore[arg-type]
    cb.after_tool(tool, {}, tctx, {"ok": True})  # type: ignore[arg-type]

    assert "User Content:" not in caplog.text
    assert "LLM response:" not in caplog.text
    assert "State keys: dict_keys([])" in caplog.text
    assert "Tool response: {'ok': True}" in caplog.text

    caplog.clear()
    mock_content = Mock(spec=MockContent)
    mock_content.model_dump = MagicMock(return_value={"mocked": "data"})
    nested_ctx = MockLoggingCallbackContext(
        state=MockState({"user": {"id": "1"}, "session": {}}),
        user_content=mock_content,
    )
    cb.before_agent(nested_ctx)  # type: ignore[arg-type]
    mock_content.model_dump.assert_called_once_with(exclude_none=True, mode="json")
    assert "State keys: dict_keys(['user', 'session'])" in caplog.text
    assert "User Content: {'mocked': 'data'}" in caplog.text


def test_model_debug_logs_omit_encrypted_reasoning(
    mock_logging_callback_context: MockLoggingCallbackContext,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    cb = LoggingCallbacks()
    cb.before_model(
        cast(Any, mock_logging_callback_context),
        LlmRequest(contents=[_replayed_content()]),
    )
    cb.after_model(
        cast(Any, mock_logging_callback_context),
        LlmResponse(content=_replayed_content()),
    )
    assert "Two meals logged." in caplog.text
    assert "Checking the meal log." in caplog.text
    for fragment in _LEAKED_FRAGMENTS:
        assert fragment not in caplog.text
