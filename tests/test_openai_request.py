"""Tests for translating ADK requests into OpenAI Responses requests."""

from __future__ import annotations

import base64
import json
import logging
from typing import Any

import pytest
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from blacki.models.openai_items import item_metadata
from blacki.models.openai_request import (
    OpenAIRequestError,
    ResponsesRequest,
    _system_instruction_text,
    _tool_declarations,
    build_responses_request,
)

LUNA, TERRA, SOL, ASTRA = "gpt-6-luna", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra"
LOGGER = "blacki.models.openai_request"
MISSING_OUTPUT = '{"error":"Missing tool response."}'
REASONING_ITEM: dict[str, Any] = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [],
    "encrypted_content": "enc",
}


def _txt(text: str) -> types.Part:
    return types.Part.from_text(text=text)


def _user(*parts: types.Part) -> types.Content:
    return types.Content(role="user", parts=list(parts))


def _model(*parts: types.Part) -> types.Content:
    return types.Content(role="model", parts=list(parts))


def _call(name: str = "lookup", *, call_id: str | None = "call-1") -> types.Part:
    return types.Part(
        function_call=types.FunctionCall(
            id=call_id, name=name, args={"query": "weather"}
        )
    )


def _response(
    name: str = "lookup",
    *,
    call_id: str | None = "call-1",
    payload: dict[str, Any] | None = None,
) -> types.Part:
    return types.Part(
        function_response=types.FunctionResponse(
            id=call_id, name=name, response=payload or {"result": "sunny"}
        )
    )


def _call_item(call_id: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": "lookup",
        "arguments": json.dumps({"day": "monday"}),
        "status": "completed",
    }


def _stored_call(call_id: str, *, model: str = LUNA) -> types.Part:
    return types.Part(
        function_call=types.FunctionCall(
            id=call_id, name="lookup", args={"day": "monday"}
        ),
        part_metadata=item_metadata(model, _call_item(call_id)),
    )


def _message_item(text: str, *, phase: str = "final_answer") -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _stored_message(
    text: str, *, model: str = LUNA, phase: str = "final_answer"
) -> types.Part:
    return types.Part(
        text=text,
        part_metadata=item_metadata(model, _message_item(text, phase=phase)),
    )


def _reasoning_part(
    *, model: str = LUNA, item: dict[str, Any] | None = None
) -> types.Part:
    return types.Part(
        text="",
        thought=True,
        part_metadata=item_metadata(model, item or REASONING_ITEM),
    )


def _output(call_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": json.dumps(payload),
    }


def _lookup_tool() -> types.Tool:
    return types.Tool(function_declarations=[types.FunctionDeclaration(name="lookup")])


def _http_options(**fields: Any) -> types.HttpOptions:
    options = types.HttpOptions()
    for name, value in fields.items():
        setattr(options, name, value)
    return options


def _build(
    *contents: types.Content,
    model: str = LUNA,
    config: types.GenerateContentConfig | None = None,
    replay_reasoning: bool = True,
) -> ResponsesRequest:
    return build_responses_request(
        LlmRequest(
            contents=list(contents),
            config=config or types.GenerateContentConfig(),
        ),
        model=model,
        replay_reasoning=replay_reasoning,
    )


# User content


def test_user_text_thought_order_and_tool_outputs() -> None:
    assert _build(_user(_txt("hello"), _txt(" world"))).input == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "hello"},
                {"type": "input_text", "text": " world"},
            ],
        }
    ]
    assert (
        _build(
            _user(types.Part(text="hidden", thought=True), types.Part(text=""))
        ).input
        == []
    )

    mixed = _build(
        _user(_txt("what?"), types.Part.from_bytes(data=b"png", mime_type="image/png"))
    )
    assert [i["type"] for i in mixed.input[0]["content"]] == [
        "input_text",
        "input_image",
    ]

    req = _build(
        _model(_call(call_id="call-1")),
        _user(_response(call_id="call-1"), _txt("continue")),
    )
    assert req.input == [
        {
            "type": "function_call",
            "call_id": "call-1",
            "name": "lookup",
            "arguments": '{"query": "weather"}',
        },
        _output("call-1", {"result": "sunny"}),
        {"role": "user", "content": [{"type": "input_text", "text": "continue"}]},
    ]

    empty_resp = types.Part(
        function_response=types.FunctionResponse(
            id="call-1", name="lookup", response=None
        )
    )
    assert _build(_model(_call(call_id="call-1")), _user(empty_resp)).input[1] == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": "{}",
    }

    circular: dict[str, Any] = {}
    circular["self"] = circular
    with pytest.raises(OpenAIRequestError, match="could not be serialized"):
        _build(_model(_call()), _user(_response(payload=circular)))


@pytest.mark.parametrize(
    ("mime_type", "expected_mime"),
    [
        ("image/png", "image/png"),
        ("image/jpg", "image/jpeg"),
        ("IMAGE/JPG", "image/jpeg"),
        ("image/webp", "image/webp"),
    ],
)
def test_inline_images_become_data_urls(mime_type: str, expected_mime: str) -> None:
    req = _build(_user(types.Part.from_bytes(data=b"img-bytes", mime_type=mime_type)))
    encoded = base64.b64encode(b"img-bytes").decode("ascii")
    assert req.input == [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": f"data:{expected_mime};base64,{encoded}",
                    "detail": "auto",
                }
            ],
        }
    ]


@pytest.mark.parametrize(
    ("part", "message"),
    [
        (
            types.Part.from_bytes(data=b"%PDF", mime_type="application/pdf"),
            "Unsupported inline media type: application/pdf",
        ),
        (
            types.Part(inline_data=types.Blob(data=b"x", mime_type=None)),
            "Unsupported inline media type: unknown",
        ),
        (
            types.Part(inline_data=types.Blob(data=None, mime_type="image/png")),
            "Inline image data is missing",
        ),
        (
            types.Part(
                file_data=types.FileData(file_uri="gs://b/f.png", mime_type="image/png")
            ),
            "File URI content",
        ),
    ],
)
def test_unsupported_user_media_is_rejected(part: types.Part, message: str) -> None:
    with pytest.raises(OpenAIRequestError, match=message):
        _build(_user(part))


# Model content without stored items


def test_unstored_model_content_and_validation() -> None:
    req = _build(
        _model(
            types.Part(text="private", thought=True),
            _txt("answer"),
            _call(call_id="c1"),
        ),
        _user(_response(call_id="c1")),
    )
    assert req.input == [
        {"role": "assistant", "content": "answer"},
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "lookup",
            "arguments": '{"query": "weather"}',
        },
        _output("c1", {"result": "sunny"}),
    ]
    assert (
        _build(types.Content(role="model", parts=[]), _model(types.Part(text=""))).input
        == []
    )

    no_args = types.Part(
        function_call=types.FunctionCall(id="c1", name="ping", args=None)
    )
    assert _build(_model(no_args), _user(_response(call_id="c1"))).input[0] == {
        "type": "function_call",
        "call_id": "c1",
        "name": "ping",
        "arguments": "{}",
    }
    with pytest.raises(OpenAIRequestError, match="missing its name"):
        _build(_model(types.Part(function_call=types.FunctionCall(name=None, args={}))))

    circular: dict[str, Any] = {}
    circular["self"] = circular
    with pytest.raises(OpenAIRequestError, match="argument could not be serialized"):
        _build(
            _model(
                types.Part(
                    function_call=types.FunctionCall(
                        id="c1", name="lookup", args=circular
                    )
                )
            )
        )


@pytest.mark.parametrize(
    "part",
    [
        types.Part.from_bytes(data=b"png", mime_type="image/png"),
        types.Part(
            file_data=types.FileData(file_uri="gs://b/f.png", mime_type="image/png")
        ),
    ],
)
def test_assistant_media_is_rejected(part: types.Part) -> None:
    with pytest.raises(OpenAIRequestError, match="Assistant media"):
        _build(_model(part))


# Replay of stored items


def test_stored_item_replay_and_portability() -> None:
    req = _build(
        _model(_reasoning_part(), _stored_call("call_a"), _stored_call("call_b")),
        _user(
            _response(call_id="call_a", payload={"meal": "oats"}),
            _response(call_id="call_b", payload={"meal": "eggs"}),
        ),
    )
    assert req.input == [
        REASONING_ITEM,
        _call_item("call_a"),
        _call_item("call_b"),
        _output("call_a", {"meal": "oats"}),
        _output("call_b", {"meal": "eggs"}),
    ]
    assert _build(_model(_reasoning_part(), _stored_message("answer"))).input == [
        REASONING_ITEM,
        _message_item("answer"),
    ]
    assert _build(
        _model(
            _stored_message("let me check", phase="commentary"), _stored_call("call_a")
        )
    ).input[0] == _message_item("let me check", phase="commentary")

    # Copies are isolated from part_metadata
    part = _stored_message("answer")
    copied = _build(_model(part))
    copied.input[0]["id"] = "changed"
    assert part.part_metadata is not None
    assert part.part_metadata["blacki_openai"]["item"]["id"] == "msg_1"

    # Model normalization matches stored items
    norm = _build(
        _model(_reasoning_part(model=LUNA), _stored_message("answer", model=LUNA)),
        model="openrouter/openai/GPT-6-Luna",
    )
    assert norm.model == LUNA and norm.input == [
        REASONING_ITEM,
        _message_item("answer"),
    ]

    # Different model falls back to portable representation
    diff = _build(
        _model(_reasoning_part(), _stored_message("answer"), _stored_call("call_a")),
        _user(_response(call_id="call_a", payload={"meal": "oats"})),
        model=TERRA,
    )
    assert diff.input == [
        {"role": "assistant", "content": "answer"},
        {
            "type": "function_call",
            "call_id": "call_a",
            "name": "lookup",
            "arguments": '{"day": "monday"}',
        },
        _output("call_a", {"meal": "oats"}),
    ]

    # replay_reasoning=False drops reasoning only
    assert _build(
        _model(_reasoning_part(), _stored_message("answer")), replay_reasoning=False
    ).input == [_message_item("answer")]

    # Missing type or missing call_id falls back to portable
    no_type = types.Part(text="answer", part_metadata=item_metadata(LUNA, {"id": "x"}))
    assert _build(_model(no_type)).input == [{"role": "assistant", "content": "answer"}]

    no_cid = types.Part(
        function_call=types.FunctionCall(id="call-1", name="lookup", args={"q": "w"}),
        part_metadata=item_metadata(
            LUNA, {"type": "function_call", "name": "lookup", "arguments": "{}"}
        ),
    )
    assert _build(
        _model(no_cid), _user(_response(call_id="call-1", payload={"ok": 1}))
    ).input == [
        {
            "type": "function_call",
            "call_id": "call-1",
            "name": "lookup",
            "arguments": '{"q": "w"}',
        },
        _output("call-1", {"ok": 1}),
    ]


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        ((_model(_reasoning_part()),), []),
        (
            (_model(_reasoning_part(), _txt("answer")),),
            [{"role": "assistant", "content": "answer"}],
        ),
        (
            (_model(_reasoning_part(), _call(call_id="call-x")),),
            [
                {
                    "type": "function_call",
                    "call_id": "call-x",
                    "name": "lookup",
                    "arguments": '{"query": "weather"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call-x",
                    "output": MISSING_OUTPUT,
                },
            ],
        ),
        (
            (_model(_reasoning_part()), _model(_stored_message("answer"))),
            [_message_item("answer")],
        ),
        (
            (
                _model(
                    _reasoning_part(item=REASONING_ITEM),
                    _reasoning_part(
                        item={**REASONING_ITEM, "id": "rs_2", "encrypted_content": "e2"}
                    ),
                    _stored_message("answer"),
                ),
            ),
            [
                REASONING_ITEM,
                {**REASONING_ITEM, "id": "rs_2", "encrypted_content": "e2"},
                _message_item("answer"),
            ],
        ),
    ],
)
def test_orphaned_reasoning_is_dropped(
    contents: tuple[types.Content, ...], expected: list[dict[str, Any]]
) -> None:
    assert _build(*contents).input == expected


# Call and result pairing


def test_call_and_result_pairing_and_missing_placeholders(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Exact id match
    assert _build(
        _model(_call(call_id="c1")),
        _user(_response(call_id="c1", payload={"ok": True})),
    ).input[1] == _output("c1", {"ok": True})

    # Synthetic ids paired by order
    syn = _build(
        _model(_call(call_id=None), _call(call_id=None)),
        _user(
            _response(call_id=None, payload={"n": 1}),
            _response(call_id=None, payload={"n": 2}),
        ),
    )
    id1, id2 = syn.input[0]["call_id"], syn.input[1]["call_id"]
    assert (
        id1.startswith("call_blacki_") and id2.startswith("call_blacki_") and id1 != id2
    )
    assert syn.input[2:] == [_output(id1, {"n": 1}), _output(id2, {"n": 2})]

    # Match by name out of order
    by_name = _build(
        _model(_call("lookup", call_id="c1"), _call("search", call_id="c2")),
        _user(_response("search", call_id=None), _response("lookup", call_id=None)),
    )
    assert [i["call_id"] for i in by_name.input] == ["c1", "c2", "c2", "c1"]

    # Unmatched id falls back to name then first pending
    for rid, rname in (("adk-resp-1", "lookup"), ("other-id", "weather")):
        assert (
            _build(
                _model(_call("lookup", call_id="c1")),
                _user(_response(rname, call_id=rid)),
            ).input[-1]["call_id"]
            == "c1"
        )

    # Orphan response keeps id or generates synthetic id
    assert _build(_user(_response(call_id="c9"))).input == [
        _output("c9", {"result": "sunny"})
    ]
    assert (
        _build(_user(_response(call_id=None)))
        .input[0]["call_id"]
        .startswith("call_blacki_")
    )

    # Missing tool result before next message & at end & partial parallel
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        healed = _build(_model(_call(call_id="c1")), _user(_txt("continue")))
    assert healed.input[1] == {
        "type": "function_call_output",
        "call_id": "c1",
        "output": MISSING_OUTPUT,
    }
    assert "Missing tool results" in caplog.text
    assert _build(_model(_call(call_id="c1"))).input[-1]["output"] == MISSING_OUTPUT

    par = _build(
        _model(_call(call_id="c1"), _call(call_id="c2")),
        _user(_response(call_id="c1"), _txt("next")),
    )
    assert [i.get("call_id") for i in par.input[:4]] == ["c1", "c2", "c1", "c2"]
    assert par.input[3]["output"] == MISSING_OUTPUT
    assert par.input[4] == {
        "role": "user",
        "content": [{"type": "input_text", "text": "next"}],
    }


# Tools and tool choice


def test_tool_declarations_and_validation() -> None:
    tool_schema = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="lookup",
                description="Look something up",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(type=types.Type.STRING),
                        "type": types.Schema(
                            type=types.Type.STRING, enum=["meal", "snack"]
                        ),
                    },
                    required=["query"],
                ),
            )
        ]
    )
    req = _build(
        _user(_txt("hi")), config=types.GenerateContentConfig(tools=[tool_schema])
    )
    assert req.tools == [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look something up",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "type": {"type": "string", "enum": ["meal", "snack"]},
                },
                "required": ["query"],
            },
            "strict": False,
        }
    ]

    raw_schema = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    }
    req_json = _build(
        _user(_txt("hi")),
        config=types.GenerateContentConfig(
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name="j", parameters_json_schema=raw_schema
                        ),
                        types.FunctionDeclaration(name="ping"),
                    ]
                ),
                types.Tool(),
            ]
        ),
    )
    assert req_json.tools[0]["parameters"] == raw_schema
    assert req_json.tools[1]["parameters"] == {"type": "object", "properties": {}}

    with pytest.raises(OpenAIRequestError, match="missing its name"):
        _build(
            _user(_txt("hi")),
            config=types.GenerateContentConfig(
                tools=[
                    types.Tool(
                        function_declarations=[types.FunctionDeclaration(name=None)]
                    )
                ]
            ),
        )
    with pytest.raises(OpenAIRequestError, match="function tools only"):
        _build(
            _user(_txt("hi")),
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())]
            ),
        )
    with pytest.raises(OpenAIRequestError, match="Unsupported tool type: object"):
        _tool_declarations([object()])


@pytest.mark.parametrize(
    ("mode", "allowed_names", "expected"),
    [
        (types.FunctionCallingConfigMode.AUTO, None, "auto"),
        (types.FunctionCallingConfigMode.NONE, None, "none"),
        (types.FunctionCallingConfigMode.ANY, None, "required"),
        (
            types.FunctionCallingConfigMode.ANY,
            ["lookup"],
            {"type": "function", "name": "lookup"},
        ),
        (
            types.FunctionCallingConfigMode.ANY,
            ["lookup", "search"],
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [
                    {"type": "function", "name": "lookup"},
                    {"type": "function", "name": "search"},
                ],
            },
        ),
        (types.FunctionCallingConfigMode.AUTO, ["lookup"], "auto"),
        (types.FunctionCallingConfigMode.MODE_UNSPECIFIED, None, None),
    ],
)
def test_tool_config_maps_to_tool_choice(
    mode: types.FunctionCallingConfigMode,
    allowed_names: list[str] | None,
    expected: object,
) -> None:
    cfg = types.GenerateContentConfig(
        tools=[_lookup_tool()],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=mode, allowed_function_names=allowed_names
            )
        ),
    )
    assert _build(_user(_txt("hi")), config=cfg).tool_choice == expected


@pytest.mark.parametrize(
    "config",
    [
        types.GenerateContentConfig(
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY
                )
            )
        ),
        types.GenerateContentConfig(tools=[_lookup_tool()]),
        types.GenerateContentConfig(
            tools=[_lookup_tool()], tool_config=types.ToolConfig()
        ),
    ],
)
def test_tool_choice_is_omitted_without_tools_or_calling_config(
    config: types.GenerateContentConfig,
) -> None:
    assert _build(_user(_txt("hi")), config=config).tool_choice is None


# Request kwargs, system instructions, reasoning, sampling, HTTP options


def test_create_kwargs_and_responses_request_invariants() -> None:
    base = _build(_user(_txt("hi")))
    for stream in (False, True):
        kw = base.create_kwargs(stream=stream)
        assert kw == {
            "model": LUNA,
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}
            ],
            "include": ["reasoning.encrypted_content"],
            "store": False,
            "stream": stream,
            "reasoning": {"summary": "auto"},
        }
        assert "previous_response_id" not in kw and "conversation" not in kw

    assert ResponsesRequest(model=LUNA, input=[]).create_kwargs(stream=False) == {
        "model": LUNA,
        "input": [],
        "include": ["reasoning.encrypted_content"],
        "store": False,
        "stream": False,
    }

    full_cfg = types.GenerateContentConfig(
        system_instruction="Be concise",
        tools=[_lookup_tool()],
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO
            )
        ),
        max_output_tokens=321,
        temperature=0.2,
        top_p=0.9,
        http_options=_http_options(
            extra_body={"reasoning": {"effort": "none"}, "custom": 1},
            headers={"X-Test": "yes"},
        ),
    )
    assert _build(_user(_txt("hi")), config=full_cfg).create_kwargs(stream=True) == {
        "model": LUNA,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
        "include": ["reasoning.encrypted_content"],
        "store": False,
        "stream": True,
        "instructions": "Be concise",
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "description": "",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
            }
        ],
        "tool_choice": "auto",
        "reasoning": {"effort": "none", "summary": "auto"},
        "max_output_tokens": 321,
        "temperature": 0.2,
        "top_p": 0.9,
        "extra_body": {"custom": 1},
        "extra_headers": {"X-Test": "yes"},
    }

    for overrides, msg in (
        ({"store": True}, "never asks OpenAI to store"),
        ({"include": ["x"]}, "include must contain reasoning.encrypted_content"),
    ):
        with pytest.raises(OpenAIRequestError, match=msg):
            ResponsesRequest(model=LUNA, input=[], **overrides)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("  hello  ", "hello"),
        ("   ", None),
        (types.Content(role="system", parts=[_txt("hi")]), "hi"),
        (types.Content(role="system", parts=[]), None),
        (
            types.Content(
                role="system",
                parts=[types.Part(text="secret", thought=True), _txt("shown")],
            ),
            "shown",
        ),
        ([_txt("a"), _txt("b")], "ab"),
        ((_txt("t"),), "t"),
    ],
)
def test_system_instruction_variants(value: object, expected: str | None) -> None:
    assert _system_instruction_text(value) == expected


def test_system_instruction_rejects_media_and_unknown_types() -> None:
    media = types.Content(
        role="system", parts=[types.Part.from_bytes(data=b"png", mime_type="image/png")]
    )
    with pytest.raises(OpenAIRequestError, match="Media parts"):
        _system_instruction_text(media)
    with pytest.raises(OpenAIRequestError, match="Unsupported system_instruction"):
        _system_instruction_text(object())


@pytest.mark.parametrize(
    "extra_body", [None, {}, {"reasoning": None}, {"reasoning": {}}]
)
def test_reasoning_without_effort_requests_summaries_only(
    extra_body: dict[str, Any] | None,
) -> None:
    cfg = types.GenerateContentConfig(http_options=_http_options(extra_body=extra_body))
    assert _build(_user(_txt("hi")), config=cfg).reasoning == {"summary": "auto"}


@pytest.mark.parametrize(
    ("reasoning", "message"),
    [
        ("high", "reasoning must be a mapping"),
        ({"effort": ""}, "non-empty string"),
        ({"effort": 3}, "non-empty string"),
    ],
)
def test_invalid_reasoning_settings_are_rejected(
    reasoning: object, message: str
) -> None:
    cfg = types.GenerateContentConfig(
        http_options=_http_options(extra_body={"reasoning": reasoning})
    )
    with pytest.raises(OpenAIRequestError, match=message):
        _build(_user(_txt("hi")), config=cfg)


def test_reasoning_extraction_and_unused_keys_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = types.GenerateContentConfig(
        http_options=_http_options(
            extra_body={
                "reasoning": {"effort": "high", "max_tokens": 512},
                "flag": True,
            }
        )
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        req = _build(_user(_txt("hi")), model=TERRA, config=cfg)
    assert req.reasoning == {"effort": "high", "summary": "auto"}
    assert req.extra_body == {"flag": True}
    assert "max_tokens" in caplog.text and "Dropping" not in caplog.text


@pytest.mark.parametrize(
    ("model", "effort", "kept"),
    [
        (LUNA, "none", True),
        (TERRA, "none", True),
        (SOL, "none", False),
        (ASTRA, "none", False),
        (LUNA, "high", False),
        (LUNA, None, False),
        ("gpt-5", "none", False),
    ],
)
def test_sampling_params_acceptance(
    model: str, effort: str | None, kept: bool, caplog: pytest.LogCaptureFixture
) -> None:
    http_opts = (
        _http_options(extra_body={"reasoning": {"effort": effort}}) if effort else None
    )
    cfg = types.GenerateContentConfig(
        temperature=0.2, top_p=0.9, http_options=http_opts
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        kw = _build(_user(_txt("hi")), model=model, config=cfg).create_kwargs(
            stream=False
        )
    if kept:
        assert kw["temperature"] == 0.2 and kw["top_p"] == 0.9
    else:
        assert "temperature" not in kw and "top_p" not in kw
        assert "Dropping temperature, top_p" in caplog.text


@pytest.mark.parametrize(
    "key",
    [
        "model",
        "input",
        "instructions",
        "stream",
        "tools",
        "tool_choice",
        "store",
        "previous_response_id",
        "conversation",
        "include",
        "text",
        "max_output_tokens",
        "temperature",
        "top_p",
        "STORE",
    ],
)
def test_reserved_extra_body_keys_are_filtered(
    key: str, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = types.GenerateContentConfig(
        http_options=_http_options(extra_body={key: "override", "custom": 1})
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        req = _build(_user(_txt("hi")), config=cfg)
    assert req.extra_body == {"custom": 1}
    assert f"reserved extra_body key {key!r}" in caplog.text


def test_http_options_headers_timeout_and_retries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = types.GenerateContentConfig(
        http_options=_http_options(
            headers={
                "X-Test": "yes",
                "Authorization": "Bearer secret",
                "content-type": "text/plain",
            },
            timeout=60_000,
            retry_options=types.HttpRetryOptions(attempts=3),
        )
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        req = _build(_user(_txt("hi")), config=cfg)
    assert req.extra_headers == {"X-Test": "yes"}
    assert req.timeout_seconds == 60.0 and req.max_retries == 2
    assert "Authorization" in caplog.text and "content-type" in caplog.text
    assert "Bearer secret" not in caplog.text

    empty_retry = _build(
        _user(_txt("hi")),
        config=types.GenerateContentConfig(
            http_options=_http_options(retry_options=types.HttpRetryOptions())
        ),
    )
    assert empty_retry.timeout_seconds is None and empty_retry.max_retries is None


@pytest.mark.parametrize(
    "options",
    [
        {"extra_body": ["not", "a", "mapping"]},
        {"headers": ["not", "a", "mapping"]},
        {"timeout": 0},
        {"retry_options": types.HttpRetryOptions(attempts=0)},
    ],
)
def test_invalid_http_options_are_rejected(options: dict[str, Any]) -> None:
    cfg = types.GenerateContentConfig(http_options=_http_options(**options))
    with pytest.raises(OpenAIRequestError):
        _build(_user(_txt("hi")), config=cfg)


@pytest.mark.parametrize(
    "config",
    [
        types.GenerateContentConfig(response_schema={"type": "object"}),
        types.GenerateContentConfig(response_json_schema={"type": "object"}),
        types.GenerateContentConfig(response_mime_type="application/json"),
        types.GenerateContentConfig(
            safety_settings=[
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                )
            ]
        ),
        types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0)
        ),
        types.GenerateContentConfig(candidate_count=2),
    ],
)
def test_unsupported_configuration_is_rejected(
    config: types.GenerateContentConfig,
) -> None:
    with pytest.raises(OpenAIRequestError, match="does not support|only supports"):
        _build(config=config)


@pytest.mark.parametrize(
    ("config", "name"),
    [
        (types.GenerateContentConfig(top_k=5), "top_k"),
        (types.GenerateContentConfig(stop_sequences=["END"]), "stop_sequences"),
        (types.GenerateContentConfig(presence_penalty=0.1), "presence_penalty"),
        (types.GenerateContentConfig(frequency_penalty=0.2), "frequency_penalty"),
        (types.GenerateContentConfig(seed=7), "seed"),
    ],
)
def test_ignored_generation_settings_warn(
    config: types.GenerateContentConfig, name: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        kw = _build(_user(_txt("hi")), config=config).create_kwargs(stream=False)
    assert kw.keys().isdisjoint(
        {"top_k", "stop", "presence_penalty", "frequency_penalty", "seed"}
    )
    assert name in caplog.text
