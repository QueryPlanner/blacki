"""Tests for Brave Search tool."""

import logging
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from conftest import MockState, MockToolContext
from google.adk.tools import ToolContext

import blacki.features.search.brave as brave_mod
from blacki.features.search.brave import (
    _get_shared_brave_search_client,
    brave_search,
    reset_brave_search_client_cache,
)


def _ctx() -> ToolContext:
    return cast(ToolContext, MockToolContext(state=MockState({})))


def _mock_client(response: Any = None, side_effect: Any = None) -> AsyncMock:
    client = AsyncMock()
    client.get = AsyncMock(return_value=response, side_effect=side_effect)
    return client


@pytest.fixture(autouse=True)
async def reset_client() -> None:
    await reset_brave_search_client_cache()


async def test_shared_client_lifecycle() -> None:
    c1 = await _get_shared_brave_search_client()
    assert c1 is not None and await _get_shared_brave_search_client() is c1
    await reset_brave_search_client_cache()
    assert brave_mod._brave_search_client is None
    await reset_brave_search_client_cache()  # None client safe

    bad_client = AsyncMock()
    bad_client.aclose = AsyncMock(side_effect=RuntimeError("close failed"))
    brave_mod._brave_search_client = bad_client
    await reset_brave_search_client_cache()
    assert brave_mod._brave_search_client is None


async def test_missing_api_key_and_empty_query(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    missing = await brave_search("test query", _ctx())
    assert (
        missing["status"] == "error"
        and "BRAVE_SEARCH_API_KEY" in missing["error"]
        and missing["results"] == []
    )

    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test_key")
    empty = await brave_search("   ", _ctx())
    assert (
        empty["status"] == "error"
        and "non-empty" in empty["error"].lower()
        and empty["results"] == []
    )


@pytest.mark.parametrize(
    ("raw_count", "count_arg", "expected_len"),
    [(2, None, 2), (20, 5, 5), (0, None, 0)],
)
async def test_brave_search_success_variants(
    monkeypatch: pytest.MonkeyPatch,
    raw_count: int,
    count_arg: int | None,
    expected_len: int,
) -> None:
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test_key")
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "web": {
            "results": [
                {
                    "title": f"Result {i}",
                    "url": f"https://example.com/{i}",
                    "description": f"Desc {i}",
                }
                for i in range(raw_count)
            ]
        }
    }
    with patch(
        "blacki.features.search.brave._get_shared_brave_search_client",
        return_value=_mock_client(resp),
    ):
        kwargs = {"count": count_arg} if count_arg is not None else {}
        res = await brave_search("test query", _ctx(), **kwargs)
    assert (
        res["status"] == "success"
        and res["query"] == "test query"
        and len(res["results"]) == expected_len
    )
    if expected_len:
        assert (
            res["results"][0]["title"] == "Result 0"
            and res["results"][0]["url"] == "https://example.com/0"
        )


@pytest.mark.parametrize(
    ("status_code", "side_effect", "expected"),
    [
        (401, None, "invalid"),
        (429, None, "rate limit"),
        (None, httpx.TimeoutException("timeout"), "failed"),
        (500, None, "failed"),
    ],
)
async def test_brave_search_error_paths(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    status_code: int | None,
    side_effect: Exception | None,
    expected: str,
) -> None:
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test_key")
    caplog.set_level(logging.DEBUG)
    resp = MagicMock(status_code=status_code) if status_code else None
    if status_code == 500 and resp is not None:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Server error", request=MagicMock(), response=resp
        )
    client = _mock_client(response=resp, side_effect=side_effect)
    with patch(
        "blacki.features.search.brave._get_shared_brave_search_client",
        return_value=client,
    ):
        res = await brave_search("test query", _ctx())
    assert res["status"] == "error" and expected in res["error"].lower()
