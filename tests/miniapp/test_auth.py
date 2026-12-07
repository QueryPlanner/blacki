from __future__ import annotations

import json
import time

import pytest

from blacki.surfaces.miniapp.auth import (
    MAX_SESSIONS,
    InitDataError,
    SessionStore,
    verify_init_data,
)

from .conftest import make_init_data


def test_verify_init_data_success() -> None:
    token = "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11"  # noqa: S105
    fields = {
        "auth_date": str(int(time.time())),
        "query_id": "AAHdF6IQAAAAAN0XohCQ1T1n",
        "user": json.dumps({"id": 987654321, "first_name": "Test"}),
    }
    assert (
        verify_init_data(make_init_data(fields, token), token, max_age_seconds=300)
        == 987654321
    )  # noqa: E501


@pytest.mark.parametrize(
    ("bad_data", "msg"),
    [
        ("", "missing launch data"),
        ("a" * 4097, "missing launch data"),
        ("keywithoutvalue", "malformed launch data"),
        ("auth_date=123&hash=abc&auth_date=456", "duplicate launch data field"),
        ("auth_date=12345&user=%7B%22id%22%3A1%7D", "launch data is not signed"),
    ],
)
def test_verify_init_data_raw_errors(bad_data: str, msg: str) -> None:
    with pytest.raises(InitDataError, match=msg):
        verify_init_data(bad_data, "token", max_age_seconds=300)


@pytest.mark.parametrize(
    ("auth_offset", "user_str", "custom_hash", "msg"),
    [
        (0, json.dumps({"id": 123}), "0" * 64, "signature does not match"),
        ("not_an_int", json.dumps({"id": 123}), None, "launch data has no date"),
        (100, json.dumps({"id": 123}), None, "launch data expired; reopen the app"),
        (-500, json.dumps({"id": 123}), None, "launch data expired; reopen the app"),
        (0, "not_json", None, "launch data has no user"),
        (0, "{}", None, "launch data has no user"),
        (0, json.dumps({"id": "bad"}), None, "launch data has no user"),
        (0, json.dumps({"id": 0}), None, "launch data has no user"),
        (0, json.dumps({"id": -5}), None, "launch data has no user"),
    ],
)
def test_verify_init_data_signed_errors(
    auth_offset: int | str, user_str: str, custom_hash: str | None, msg: str
) -> None:
    token = "my_bot_token"  # noqa: S105
    auth_date = (
        str(int(time.time()) + auth_offset)
        if isinstance(auth_offset, int)
        else auth_offset
    )
    init_data = make_init_data(
        {"auth_date": auth_date, "user": user_str}, token, custom_hash=custom_hash
    )
    with pytest.raises(InitDataError, match=msg):
        verify_init_data(init_data, token, max_age_seconds=300)


def test_session_store_lifecycle_and_eviction() -> None:
    store = SessionStore(ttl_seconds=100)
    tok = store.issue(42)
    assert store.resolve(tok) == 42
    for bad in ("", "a" * 129, "non_existent"):
        assert store.resolve(bad) is None

    expired = SessionStore(ttl_seconds=-10)
    assert expired.resolve(expired.issue(99)) is None

    big = SessionStore(ttl_seconds=1000)
    tokens = [big.issue(1000 + i) for i in range(MAX_SESSIONS + 5)]
    assert len(big._sessions) == MAX_SESSIONS
    assert big.resolve(tokens[0]) is None
    assert big.resolve(tokens[-1]) == 1000 + MAX_SESSIONS + 4
