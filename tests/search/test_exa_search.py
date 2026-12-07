"""Tests for the Exa-backed web search tool."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from typing import Any, cast
from unittest.mock import AsyncMock, create_autospec, patch

import httpx
import pytest
from conftest import MockState, MockToolContext
from google.adk.tools import FunctionTool, ToolContext

import blacki.features.search.tools as exa
from blacki.features.search.tools import (
    EXA_SEARCH_API_URL,
    _get_shared_exa_search_client,
    exa_search,
    reset_exa_search_client_cache,
)


def _response(status_code: int, data: Any) -> httpx.Response:
    return httpx.Response(
        status_code, json=data, request=httpx.Request("POST", EXA_SEARCH_API_URL)
    )


def _client(
    response: httpx.Response | None = None, side_effect: Any = None
) -> AsyncMock:
    client = cast(
        AsyncMock, create_autospec(httpx.AsyncClient, instance=True, spec_set=True)
    )
    if side_effect is not None:
        client.post.side_effect = side_effect
    else:
        client.post.return_value = response
    return client


def _ctx() -> ToolContext:
    return cast(ToolContext, MockToolContext(state=MockState({})))


@pytest.fixture(autouse=True)
async def reset_client() -> AsyncGenerator[None, None]:
    await reset_exa_search_client_cache()
    yield
    await reset_exa_search_client_cache()


async def test_shared_exa_client_lifecycle(caplog: pytest.LogCaptureFixture) -> None:
    first = await _get_shared_exa_search_client()
    assert first is await _get_shared_exa_search_client()
    await reset_exa_search_client_cache()
    assert first.is_closed and exa._exa_search_client is None
    await reset_exa_search_client_cache()  # None client safe

    bad = create_autospec(httpx.AsyncClient, instance=True, spec_set=True)
    bad.aclose.side_effect = RuntimeError("close failed")
    exa._exa_search_client = bad
    with caplog.at_level(logging.ERROR):
        await reset_exa_search_client_cache()
    assert exa._exa_search_client is None
    assert "Error while closing shared Exa Search client" in caplog.text


class TestExaSearch:
    def test_adk_declaration_exposes_only_model_arguments(self) -> None:
        decl = FunctionTool(exa_search)._get_declaration()
        assert decl is not None and decl.parameters_json_schema is not None
        assert set(decl.parameters_json_schema["properties"]) == {
            "query",
            "num_results",
        }
        assert decl.parameters_json_schema["required"] == ["query", "num_results"]

    async def test_missing_api_key_and_empty_query(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        assert await exa_search("test query", 5, _ctx()) == {
            "status": "error",
            "error": "EXA_API_KEY is not set. Add an Exa API key to the environment.",
            "query": "test query",
            "results": [],
        }
        monkeypatch.setenv("EXA_API_KEY", "test-key")
        empty = await exa_search("   ", 5, _ctx())
        assert (
            empty["status"] == "error"
            and "non-empty" in empty["error"]
            and empty["results"] == []
        )

    async def test_success_normalizes_results(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EXA_API_KEY", "test-key")
        client = _client(
            _response(
                200,
                {
                    "searchType": "auto",
                    "results": [
                        {
                            "title": "First result",
                            "url": "https://example.com/first",
                            "publishedDate": "2026-07-19T00:00:00.000Z",
                            "author": "Example Author",
                            "highlights": ["Useful excerpt", 42],
                            "text": "Raw page text must not be returned",
                        },
                        {"title": None, "url": 42, "highlights": "invalid shape"},
                        "invalid result",
                    ],
                    "costDollars": {"total": 0.01},
                },
            )
        )
        with patch(
            "blacki.features.search.tools._get_shared_exa_search_client",
            new=AsyncMock(return_value=client),
        ):
            result = await exa_search("  current AI news  ", 3, _ctx())

        client.post.assert_awaited_once_with(
            EXA_SEARCH_API_URL,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "x-api-key": "test-key",
            },
            json={
                "query": "current AI news",
                "type": "auto",
                "numResults": 3,
                "contents": {"highlights": True},
            },
        )
        assert result == {
            "status": "success",
            "query": "current AI news",
            "search_type": "auto",
            "results": [
                {
                    "title": "First result",
                    "url": "https://example.com/first",
                    "published_date": "2026-07-19T00:00:00.000Z",
                    "author": "Example Author",
                    "highlights": ["Useful excerpt"],
                },
                {
                    "title": "",
                    "url": "",
                    "published_date": None,
                    "author": None,
                    "highlights": [],
                },
            ],
        }

    @pytest.mark.parametrize(("requested", "expected"), [(-5, 1), (101, 100)])
    async def test_clamps_result_count_and_defaults_search_type(
        self, monkeypatch: pytest.MonkeyPatch, requested: int, expected: int
    ) -> None:
        monkeypatch.setenv("EXA_API_KEY", "test-key")
        client = _client(_response(200, {"searchType": 7, "results": []}))
        with patch(
            "blacki.features.search.tools._get_shared_exa_search_client",
            new=AsyncMock(return_value=client),
        ):
            res = await exa_search("query", requested, _ctx())
        assert client.post.await_args.kwargs["json"]["numResults"] == expected
        assert res["search_type"] == "auto"

    @pytest.mark.parametrize(
        ("status_code", "expected_error"),
        [
            (401, "Invalid EXA_API_KEY"),
            (403, "Invalid EXA_API_KEY"),
            (429, "rate limit"),
            (400, "rejected"),
            (422, "rejected"),
        ],
    )
    async def test_known_http_errors(
        self, monkeypatch: pytest.MonkeyPatch, status_code: int, expected_error: str
    ) -> None:
        monkeypatch.setenv("EXA_API_KEY", "test-key")
        client = _client(_response(status_code, {"error": "provider detail"}))
        with patch(
            "blacki.features.search.tools._get_shared_exa_search_client",
            new=AsyncMock(return_value=client),
        ):
            res = await exa_search("query", 5, _ctx())
        assert (
            res["status"] == "error"
            and expected_error in res["error"]
            and "provider detail" not in res["error"]
        )

    async def test_server_timeout_and_malformed_errors(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        sensitive_value = "sensitive-test-value"
        monkeypatch.setenv("EXA_API_KEY", sensitive_value)
        with (
            patch(
                "blacki.features.search.tools._get_shared_exa_search_client",
                new=AsyncMock(
                    return_value=_client(_response(500, {"error": sensitive_value}))
                ),
            ),
            caplog.at_level(logging.ERROR),
        ):
            r500 = await exa_search("query", 5, _ctx())
        assert (
            r500["status"] == "error"
            and "request failed" in r500["error"]
            and sensitive_value not in caplog.text
        )

        with patch(
            "blacki.features.search.tools._get_shared_exa_search_client",
            new=AsyncMock(
                return_value=_client(side_effect=httpx.TimeoutException("timed out"))
            ),
        ):
            rt = await exa_search("query", 5, _ctx())
        assert rt["status"] == "error" and rt["results"] == []

        bad_json = httpx.Response(
            200, content=b"not-json", request=httpx.Request("POST", EXA_SEARCH_API_URL)
        )
        with patch(
            "blacki.features.search.tools._get_shared_exa_search_client",
            new=AsyncMock(return_value=_client(bad_json)),
        ):
            rb = await exa_search("query", 5, _ctx())
        assert rb["status"] == "error" and "request failed" in rb["error"]

    @pytest.mark.parametrize("payload", [[], {}, {"results": None}])
    async def test_invalid_response_shape(
        self, monkeypatch: pytest.MonkeyPatch, payload: Any
    ) -> None:
        monkeypatch.setenv("EXA_API_KEY", "test-key")
        client = _client(_response(200, payload))
        with patch(
            "blacki.features.search.tools._get_shared_exa_search_client",
            new=AsyncMock(return_value=client),
        ):
            res = await exa_search("query", 5, _ctx())
        assert res["status"] == "error" and "invalid response" in res["error"]
