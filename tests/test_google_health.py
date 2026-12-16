"""Tests for the Google Health connector and its Telegram-safe boundaries."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch
from urllib.parse import parse_qs, urlsplit

import aiosqlite
import httpx
import pytest
from conftest import MockState, MockToolContext
from cryptography.fernet import Fernet

from blacki.container import AppContainer, reset_container_for_tests, set_container
from blacki.core.crypto import TokenEncryptionError
from blacki.core.identity import (
    health_user_id_for_telegram_user,
    telegram_chat_id_for_health_user,
)
from blacki.features.health.client import (
    GoogleHealthApiError,
    GoogleHealthAuthError,
    GoogleHealthClient,
    GoogleHealthIdentity,
    GoogleHealthOperation,
    GoogleTokenResponse,
    _filter_for_data_type,
    _json_object,
    _nutrition_parent,
    _parse_operation,
    _parse_token_response,
    _raise_provider_error,
    _retry_after_seconds,
)
from blacki.features.health.config import (
    GOOGLE_HEALTH_SCOPES,
    GoogleHealthConfig,
    GoogleHealthConfigurationError,
    google_health_configured_from_environment,
)
from blacki.features.health.models import HealthDay, HealthSleep, HealthWorkout
from blacki.features.health.normalize import (
    _apply_component,
    _date_for_component,
    _DayBuilder,
    _duration_seconds,
    _interval_seconds,
    normalize_data_points,
)
from blacki.features.health.scheduler import GoogleHealthScheduler
from blacki.features.health.service import (
    GoogleHealthOAuthError,
    GoogleHealthService,
    _build_trends,
    _date_window,
    format_health_summary,
)
from blacki.features.health.storage import (
    HealthConnection,
    SqliteGoogleHealthStorage,
    _parse_timestamp,
)
from blacki.features.health.tools import get_health_summary

USER = "telegram-chat-42"
_NUTRITION_RESOURCE = (
    "users/health-user-1/dataTypes/nutrition-log/dataPoints/blacki-test1234"
)


def _config() -> GoogleHealthConfig:
    return GoogleHealthConfig(
        client_id="client-id",
        client_secret="client-secret",
        redirect_uri="https://example.test/integrations/google-health/callback",
        token_encryption_key=Fernet.generate_key().decode(),
    )


def _resp(
    status: int,
    payload: object = None,
    *,
    headers: dict[str, str] | None = None,
    text: str | None = None,
) -> httpx.Response:
    req = httpx.Request("GET", "https://example.test")
    if text is not None:
        return httpx.Response(status, text=text, headers=headers, request=req)
    return httpx.Response(status, json=payload, headers=headers, request=req)


def _mock_client(
    config: GoogleHealthConfig, handler: Callable[[httpx.Request], httpx.Response]
) -> GoogleHealthClient:
    return GoogleHealthClient(
        config, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


async def _seed_conn(
    storage: SqliteGoogleHealthStorage,
    *,
    user_id: str = USER,
    token: str | None = None,
    health_id: str = "health-id",
    scopes: tuple[str, ...] = GOOGLE_HEALTH_SCOPES,
) -> None:
    await storage.upsert_connection(
        telegram_user_id=user_id,
        encrypted_refresh_token=token if token is not None else "encrypted",
        health_user_id=health_id,
        legacy_fitbit_user_id=None,
        scopes=scopes,
    )


def _conn_obj(token: str | None) -> HealthConnection:
    return HealthConnection(
        telegram_user_id="telegram-chat-46",
        encrypted_refresh_token=token,
        health_user_id="health-id",
        legacy_fitbit_user_id=None,
        scopes=(),
        status="connected",
        connected_at="now",
        last_synced_at=None,
        last_refresh_requested_at=None,
        last_sync_error=None,
    )


@pytest.fixture
async def health_storage() -> AsyncGenerator[SqliteGoogleHealthStorage, None]:
    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    storage = SqliteGoogleHealthStorage(conn, asyncio.Lock())
    await storage.initialize()
    yield storage
    await storage.close()
    await conn.close()


def test_health_config_cipher_and_identities() -> None:
    assert GoogleHealthConfig.from_environment({}) is None
    key = Fernet.generate_key().decode()
    base = {
        "GOOGLE_HEALTH_CLIENT_ID": " id ",
        "GOOGLE_HEALTH_CLIENT_SECRET": " secret ",
        "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": key,
    }
    config = GoogleHealthConfig.from_environment(
        {
            **base,
            "GOOGLE_HEALTH_REDIRECT_URI": "http://localhost:8080/callback",
            "GOOGLE_HEALTH_SYNC_INTERVAL_HOURS": "6",
            "GOOGLE_HEALTH_MANUAL_REFRESH_COOLDOWN_SECONDS": "120",
            "GOOGLE_HEALTH_OAUTH_STATE_TTL_SECONDS": "90",
        }
    )
    assert config is not None and (
        config.client_id,
        config.sync_interval_hours,
        config.manual_refresh_cooldown_seconds,
        config.oauth_state_ttl_seconds,
    ) == ("id", 6, 120, 90)
    assert len(GOOGLE_HEALTH_SCOPES) == 10
    assert GoogleHealthConfig.from_environment(
        {**base, "GOOGLE_HEALTH_REDIRECT_URI": "https://example.test/callback"}
    )

    q = parse_qs(urlsplit(config.authorization_url("state-value")).query)
    assert (q["state"], q["access_type"], q["prompt"], q["include_granted_scopes"]) == (
        ["state-value"],
        ["offline"],
        ["consent"],
        ["false"],
    )
    assert q["scope"] == [" ".join(GOOGLE_HEALTH_SCOPES)]

    cipher = config.cipher
    enc = cipher.encrypt("refresh-token")
    assert enc != "refresh-token" and cipher.decrypt(enc) == "refresh-token"
    for fn, arg in ((cipher.encrypt, ""), (cipher.decrypt, "not-a-fernet-token")):
        with pytest.raises(TokenEncryptionError):
            fn(arg)

    assert google_health_configured_from_environment({}) is False
    assert google_health_configured_from_environment(base) is True
    assert (
        google_health_configured_from_environment({"GOOGLE_HEALTH_CLIENT_ID": "id"})
        is False
    )
    assert (
        google_health_configured_from_environment(
            {**base, "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": "bad"}
        )
        is False
    )
    assert health_user_id_for_telegram_user("telegram-chat-42-thread-9") == USER
    assert health_user_id_for_telegram_user("telegram-chat--42") == "telegram-chat--42"
    assert health_user_id_for_telegram_user("telegram-http-user") is None
    assert telegram_chat_id_for_health_user(USER) == 42
    assert telegram_chat_id_for_health_user("telegram-chat-42-thread-9") is None


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({}, "configuration is incomplete"),
        ({"GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": "bad"}, "invalid"),
        ({"GOOGLE_HEALTH_REDIRECT_URI": "http://example.test/callback"}, "HTTPS"),
        ({"GOOGLE_HEALTH_SYNC_INTERVAL_HOURS": "0"}, "positive integer"),
        ({"GOOGLE_HEALTH_SYNC_INTERVAL_HOURS": "hours"}, "positive integer"),
    ],
)
def test_health_config_rejects_invalid_values(
    extra: dict[str, str], message: str
) -> None:
    env = (
        {"GOOGLE_HEALTH_CLIENT_ID": "id"}
        if not extra
        else {
            "GOOGLE_HEALTH_CLIENT_ID": "id",
            "GOOGLE_HEALTH_CLIENT_SECRET": "secret",
            "GOOGLE_HEALTH_TOKEN_ENCRYPTION_KEY": Fernet.generate_key().decode(),
            **extra,
        }
    )
    with pytest.raises(GoogleHealthConfigurationError, match=message):
        GoogleHealthConfig.from_environment(env)


async def test_client_happy_path_nutrition_and_errors() -> None:
    config = _config()
    requests: list[httpx.Request] = []
    responses = [
        _resp(200, {"access_token": "a1", "refresh_token": "r1", "scope": "a b"}),
        _resp(200, {"access_token": "a2", "expires_in": 3600}),
        _resp(200, {"healthUserId": "hid", "legacyUserId": "fid"}),
        _resp(200, {"dataPoints": [{"name": "one"}], "nextPageToken": "next"}),
        _resp(200, {"dataPoints": [{"name": "two"}, "ignored"]}),
        _resp(200, {}),
        _resp(200, {"done": True, "response": {}}),
        _resp(200, {"name": _NUTRITION_RESOURCE}),
        _resp(200, {"done": True, "response": {}}),
        _resp(200, {"dataPoints": {}}),
    ]

    def handler(req: httpx.Request) -> httpx.Response:
        requests.append(req)
        return responses.pop(0)

    client = _mock_client(config, handler)
    assert await client.exchange_code("code") == GoogleTokenResponse(
        "a1", None, "r1", ("a", "b")
    )
    assert (await client.refresh_access_token("r1")).access_token == "a2"  # noqa: S105
    assert await client.get_identity("a2") == GoogleHealthIdentity("hid", "fid")
    assert await client.list_data_points(
        "a2",
        "steps",
        start_time="2026-08-10T00:00:00Z",
        end_time="2026-08-17T00:00:00Z",
    ) == [{"name": "one"}, {"name": "two"}]
    await client.revoke_token("r1")
    assert await client.create_nutrition_log(
        "a2", _NUTRITION_RESOURCE, {"nutritionLog": {"calories": 500}}
    ) == GoogleHealthOperation(done=True, response={})
    assert await client.get_data_point("a2", _NUTRITION_RESOURCE) == {
        "name": _NUTRITION_RESOURCE
    }
    assert await client.delete_nutrition_log("a2", _NUTRITION_RESOURCE) == (
        GoogleHealthOperation(done=True, response={})
    )
    assert (
        await client.list_data_points(
            "a2",
            "steps",
            start_time="2026-08-10T00:00:00Z",
            end_time="2026-08-17T00:00:00Z",
        )
        == []
    )
    await client.close()
    assert requests[3].url.params["pageSize"] == "10000"
    assert requests[4].url.params["pageToken"] == "next"
    assert json.loads(requests[6].content) == {"nutritionLog": {"calories": 500}}
    assert json.loads(requests[8].content) == {"names": [_NUTRITION_RESOURCE]}

    lazy = GoogleHealthClient(config)
    await lazy.close()
    assert await lazy._ensure_client() is not None
    await lazy.close()

    # Error handling & transport failures
    def err_handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "oauth2.googleapis.com":
            return _resp(400, {"error": "invalid_grant", "error_description": "secret"})
        if req.url.path.endswith("/identity"):
            return _resp(200, {})
        if req.url.path.endswith("/dataPoints"):
            return _resp(401, {"error": "expired_token", "detail": "private"})
        return _resp(400, {"error": "revoked"})

    err_client = _mock_client(config, err_handler)
    with pytest.raises(GoogleHealthApiError) as tok_err:
        await err_client.refresh_access_token("r")
    assert tok_err.value.error_code == "invalid_grant" and "secret" not in str(
        tok_err.value
    )
    with pytest.raises(GoogleHealthApiError, match="identity response"):
        await err_client.get_identity("a")
    with pytest.raises(GoogleHealthAuthError) as auth_err:
        await err_client.list_data_points(
            "a",
            "steps",
            start_time="2026-08-10T00:00:00Z",
            end_time="2026-08-17T00:00:00Z",
        )
    assert auth_err.value.status_code == 401
    with pytest.raises(GoogleHealthApiError, match="revocation"):
        await err_client.revoke_token("r")
    await err_client.close()

    def conn_err(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("secret transport failure", request=req)

    tx_client = _mock_client(config, conn_err)
    for coro in (tx_client.refresh_access_token("r"), tx_client.get_identity("a")):
        with pytest.raises(GoogleHealthApiError) as exc_info:
            await coro
        assert (
            exc_info.value.transport and exc_info.value.error_code == "transport_error"
        )
        assert "secret" not in str(exc_info.value)
    await tx_client.close()


def test_client_parsing_helpers_and_filters() -> None:
    with pytest.raises(GoogleHealthApiError, match="non-JSON"):
        _json_object(_resp(200, text="not-json"))
    with pytest.raises(GoogleHealthApiError, match="unexpected"):
        _json_object(_resp(200, []))
    with pytest.raises(GoogleHealthApiError, match="refresh token"):
        _parse_token_response({"access_token": "a"}, require_refresh_token=True)
    with pytest.raises(GoogleHealthApiError, match="access token"):
        _parse_token_response({}, require_refresh_token=False)

    for payload, expected_code in (
        (
            {
                "error": {
                    "code": 400,
                    "message": "secret",
                    "status": "INVALID_ARGUMENT",
                    "details": [{"reason": "ACCOUNT_NOT_LINKED"}],
                }
            },
            "ACCOUNT_NOT_LINKED",
        ),
        ({"error": {"status": "INVALID_ARGUMENT"}}, "INVALID_ARGUMENT"),
        (
            {
                "error": {
                    "details": [None, {"reason": ""}],
                    "status": "INVALID_ARGUMENT",
                }
            },
            "INVALID_ARGUMENT",
        ),
        ({"error": {"details": [{"reason": ""}]}}, None),
        ({"error": []}, None),
    ):
        with pytest.raises(GoogleHealthApiError) as exc:
            _raise_provider_error(payload, 400, token_endpoint=False)
        assert exc.value.error_code == expected_code and "secret" not in str(exc.value)

    for op_payload, expected in (
        (
            {"done": True, "error": {"status": "NOT_FOUND"}},
            GoogleHealthOperation(done=True, error_code="NOT_FOUND"),
        ),
        (
            {"done": True, "error": {"status": "x" * 90}},
            GoogleHealthOperation(done=True, error_code="x" * 80),
        ),
        (
            {"done": True, "error": {"code": 404}},
            GoogleHealthOperation(done=True, error_code="provider_error_404"),
        ),
        (
            {"done": True, "error": {}},
            GoogleHealthOperation(done=True, error_code="provider_error"),
        ),
        (
            {"done": True, "error": "quota exceeded"},
            GoogleHealthOperation(done=True, error_code="quota exceeded"),
        ),
        (
            {"done": True, "error": "x" * 90},
            GoogleHealthOperation(done=True, error_code="x" * 80),
        ),
        (
            {"done": True, "error": "café"},
            GoogleHealthOperation(done=True, error_code="provider_error"),
        ),
        (
            {"done": True, "error": "\x01bad"},
            GoogleHealthOperation(done=True, error_code="provider_error"),
        ),
        (
            {"done": True, "error": 123},
            GoogleHealthOperation(done=True, error_code="provider_error"),
        ),
        (
            {"done": True, "response": {"ok": True}, "name": "operations/1"},
            GoogleHealthOperation(
                done=True, name="operations/1", response={"ok": True}
            ),
        ),
        ({"done": False, "name": ""}, GoogleHealthOperation(done=False, name=None)),
    ):
        assert _parse_operation(op_payload) == expected

    for bad in (
        {},
        {"done": "true"},
        {"done": None},
        {"done": True},
        {"done": True, "error": None, "response": None},
    ):
        with pytest.raises(GoogleHealthApiError, match="incomplete"):
            _parse_operation(bad)

    assert (
        _nutrition_parent(_NUTRITION_RESOURCE)
        == "users/health-user-1/dataTypes/nutrition-log"
    )
    for bad_name in (
        "users/health-user-1/dataTypes/nutrition-log/dataPoints/../abc",
        "users/health-user-1/dataTypes/steps/dataPoints/blacki-1234",
    ):
        with pytest.raises(ValueError, match="not a valid nutrition data point name"):
            _nutrition_parent(bad_name)

    assert _retry_after_seconds(_resp(200, {})) is None
    assert _retry_after_seconds(_resp(200, {}, headers={"Retry-After": "120"})) == 120.0
    future = format_datetime(datetime.now(UTC) + timedelta(seconds=90), usegmt=True)
    parsed = _retry_after_seconds(_resp(200, {}, headers={"Retry-After": future}))
    assert parsed is not None and 80.0 <= parsed <= 100.0
    naive = _retry_after_seconds(
        _resp(200, {}, headers={"Retry-After": "Mon, 01 Jan 2077 00:00:00"})
    )
    assert naive is not None and naive > 0.0
    for bad_hdr in ("not-a-date", "nan", "inf", "-inf"):
        assert (
            _retry_after_seconds(_resp(200, {}, headers={"Retry-After": bad_hdr}))
            is None
        )

    for dtype, frag in (
        ("daily-resting-heart-rate", "date >="),
        ("daily-heart-rate-zones", "date >="),
        ("weight", "sample_time.physical_time"),
        ("body-fat", "sample_time.physical_time"),
        ("sleep", "interval.end_time"),
        ("exercise", "interval.civil_start_time"),
        ("steps", "interval.start_time"),
    ):
        assert frag in _filter_for_data_type(
            dtype, "2026-08-10T00:00:00Z", "2026-08-17T00:00:00Z"
        )


def test_models_and_normalization() -> None:
    workout = HealthWorkout("Weights", 55, calories_kcal=300, active_zone_minutes=12)
    sleep = HealthSleep(
        431,
        start_time="2026-08-15T23:00:00Z",
        end_time="2026-08-16T06:11:00Z",
        stages=({"type": "deep", "minutes": 80},),
    )
    day_dict = HealthDay(
        "2026-08-16",
        steps=8420,
        workouts=(workout,),
        sleep=(sleep,),
        heart_rate_zones={"fatBurn": 20},
        heart_rate_zone_thresholds=({"type": "fatBurn", "min_bpm": 100},),
    ).to_dict()
    assert day_dict["steps"] == 8420 and "weight_kg" not in day_dict
    assert HealthDay("2026-08-17").to_dict() == {
        "date": "2026-08-17",
        "source": "google_health",
    }
    assert HealthWorkout("Run", 10).to_dict() == {"type": "Run", "minutes": 10}
    assert HealthSleep(10).to_dict() == {"minutes": 10}

    day = "2026-08-16"
    iv = {
        "startTime": f"{day}T08:00:00Z",
        "endTime": f"{day}T09:00:00Z",
        "civilStartTime": f"{day}T08:00:00+00:00",
    }
    ex = {
        "exercise": {
            "exerciseType": "weightTraining",
            "displayName": "Weights",
            "interval": iv,
            "activeDuration": "3600s",
            "metricsSummary": {"caloriesKcal": 300, "activeZoneMinutes": 12},
        },
        "name": "workout-1",
    }
    sl = {
        "sleep": {
            "interval": {
                "startTime": f"{day}T23:00:00Z",
                "endTime": "2026-08-17T06:11:00Z",
                "civilEndTime": f"{day}T06:11:00+00:00",
            },
            "summary": {
                "minutesAsleep": 431,
                "stagesSummary": [
                    {"type": "deep", "minutes": 80},
                    {"type": "light", "minutes": 300},
                    {"type": "bad", "minutes": "x"},
                ],
            },
        },
        "name": "sleep-1",
    }
    points: Mapping[str, Sequence[Mapping[str, Any]]] = {
        "steps": [{"steps": {"count": 8000, "interval": iv}}],
        "distance": [{"distance": {"millimeters": 4200000, "interval": iv}}],
        "active-energy-burned": [{"activeEnergyBurned": {"kcal": 500, "interval": iv}}],
        "active-minutes": [
            {
                "activeMinutes": {
                    "activeMinutesByActivityLevel": [
                        {"activeMinutes": 20},
                        {"activeMinutes": -3},
                        {"activeMinutes": "bad"},
                    ],
                    "interval": iv,
                }
            }
        ],
        "active-zone-minutes": [
            {"activeZoneMinutes": {"activeZoneMinutes": 22, "interval": iv}}
        ],
        "exercise": [ex, ex],
        "sleep": [sl, sl],
        "daily-resting-heart-rate": [
            {
                "dailyRestingHeartRate": {
                    "date": {"year": 2026, "month": 8, "day": 16},
                    "beatsPerMinute": 58,
                }
            }
        ],
        "daily-heart-rate-zones": [
            {
                "dailyHeartRateZones": {
                    "date": {"date": {"year": 2026, "month": 8, "day": 16}},
                    "heartRateZones": [
                        {
                            "heartRateZoneType": "fatBurn",
                            "minBeatsPerMinute": 100,
                            "maxBeatsPerMinute": 130,
                        }
                    ],
                }
            }
        ],
        "time-in-heart-rate-zone": [
            {"timeInHeartRateZone": {"heartRateZoneType": "fatBurn", "interval": iv}}
        ],
        "weight": [
            {
                "weight": {
                    "weightGrams": 80000,
                    "sampleTime": {"physicalTime": f"{day}T07:00:00Z"},
                },
                "name": f"{day}T07:00:00Z",
            },
            {
                "weight": {
                    "weightGrams": 81000,
                    "sampleTime": {"physicalTime": f"{day}T08:30:00Z"},
                },
                "name": f"{day}T07:30:00Z",
            },
        ],
        "body-fat": [
            {
                "bodyFat": {
                    "percentage": 18.5,
                    "sampleTime": {"physicalTime": f"{day}T07:00:00Z"},
                }
            }
        ],
        "unknown": [{"unknown": {"interval": iv}}],
    }
    norm = normalize_data_points(points)[0].to_dict()
    assert (
        norm["steps"],
        norm["distance_meters"],
        norm["active_calories_kcal"],
        norm["active_minutes"],
        norm["active_zone_minutes"],
        norm["resting_heart_rate_bpm"],
        norm["weight_kg"],
        norm["body_fat_percent"],
    ) == (8000, 4200.0, 500.0, 20, 22, 58, 81.0, 18.5)
    assert (
        norm["heart_rate_zones"] == {"fatBurn": 60}
        and len(norm["workouts"]) == 1
        and norm["sleep"][0]["minutes"] == 431
    )

    # Malformed components fail closed
    iv2 = {"startTime": f"{day}T08:00:00Z", "endTime": f"{day}T09:00:00Z"}
    malformed = normalize_data_points(
        {
            "steps": [
                {"steps": []},
                {
                    "steps": {
                        "count": "bad",
                        "interval": {"startTime": f"{day}T00:00:00Z"},
                    }
                },
                {
                    "steps": {
                        "count": 1,
                        "sampleTime": {"civilTime": f"{day}T00:00:00Z"},
                    }
                },
                {"steps": {"count": 1, "sampleTime": {"physicalTime": "bad"}}},
                {"steps": {"count": 1, "interval": {"startTime": "bad"}}},
                {"steps": {"count": 1}},
            ],
            "distance": [{"distance": {"millimeters": "bad", "interval": iv2}}],
            "active-energy-burned": [
                {"activeEnergyBurned": {"kcal": "bad", "interval": iv2}}
            ],
            "active-minutes": [
                {
                    "activeMinutes": {
                        "activeMinutesByActivityLevel": "bad",
                        "interval": iv2,
                    }
                }
            ],
            "active-zone-minutes": [
                {"activeZoneMinutes": {"activeZoneMinutes": "bad", "interval": iv2}}
            ],
            "time-in-heart-rate-zone": [
                {"timeInHeartRateZone": {"heartRateZoneType": 4, "interval": iv2}}
            ],
            "daily-resting-heart-rate": [
                {
                    "dailyRestingHeartRate": {
                        "date": {"year": 2026, "month": 99, "day": 16},
                        "interval": {"startTime": f"{day}T00:00:00Z"},
                        "beatsPerMinute": 57,
                    }
                },
                {
                    "dailyRestingHeartRate": {
                        "date": {"date": {"year": 2026, "month": 99, "day": 16}},
                        "interval": {"startTime": f"{day}T00:00:00Z"},
                        "beatsPerMinute": 56,
                    }
                },
                {
                    "dailyRestingHeartRate": {
                        "date": {"year": 2026, "month": 8, "day": 16},
                        "beatsPerMinute": "bad",
                    }
                },
            ],
            "daily-heart-rate-zones": [
                {
                    "dailyHeartRateZones": {
                        "date": {"year": 2026, "month": 8, "day": 16},
                        "heartRateZones": "bad",
                    }
                },
                {
                    "dailyHeartRateZones": {
                        "date": {"year": 2026, "month": 8, "day": 16},
                        "heartRateZones": ["bad", {}],
                    }
                },
            ],
            "exercise": [
                {
                    "exercise": {
                        "interval": [],
                        "sampleTime": {"physicalTime": f"{day}T10:00:00Z"},
                    }
                },
                {
                    "exercise": {
                        "interval": {"startTime": f"{day}T10:00:00Z"},
                        "activeDuration": "bad",
                    }
                },
                {"exercise": {"interval": iv2, "activeDuration": "bad"}},
                {"exercise": {"interval": {}}},
            ],
            "sleep": [
                {
                    "sleep": {
                        "interval": [],
                        "sampleTime": {"physicalTime": f"{day}T11:00:00Z"},
                    }
                },
                {"sleep": {"interval": {"startTime": f"{day}T23:00:00Z"}}},
                {"sleep": {"interval": iv2}},
                {
                    "sleep": {
                        "interval": iv2,
                        "summary": {
                            "stagesSummary": ["bad", {"type": "deep", "minutes": "bad"}]
                        },
                    }
                },
            ],
            "weight": [
                {
                    "weight": {
                        "weightGrams": "bad",
                        "sampleTime": {"physicalTime": f"{day}T04:00:00Z"},
                    }
                },
                {
                    "weight": {
                        "weightGrams": 80000,
                        "sampleTime": {"physicalTime": f"{day}T08:00:00Z"},
                    },
                    "name": f"{day}T08:00:00Z",
                },
                {
                    "weight": {
                        "weightGrams": 79000,
                        "sampleTime": {"physicalTime": f"{day}T07:00:00Z"},
                    },
                    "name": f"{day}T07:00:00Z",
                },
                {
                    "weight": {
                        "weightGrams": 78000,
                        "sampleTime": "bad",
                        "interval": iv2,
                    },
                    "name": f"{day}T06:00:00Z",
                },
                {
                    "weight": {
                        "weightGrams": 77000,
                        "sampleTime": {"civilTime": f"{day}T05:00:00Z"},
                    },
                    "name": f"{day}T05:00:00Z",
                },
            ],
            "body-fat": [
                {
                    "bodyFat": {
                        "percentage": "bad",
                        "sampleTime": {"physicalTime": f"{day}T04:00:00Z"},
                    }
                }
            ],
        }
    )
    assert (
        malformed
        and malformed[0].date == day
        and malformed[0].steps == 1
        and malformed[0].sleep[0].minutes == 60
    )
    assert (
        _date_for_component(
            {"sampleTime": {"civilTime": "bad", "physicalTime": "bad"}}, "steps"
        )
        is None
    )
    assert (
        _date_for_component({"date": {"date": {}}}, "daily-resting-heart-rate") is None
    )
    assert (
        _date_for_component({"date": {"date": "bad"}}, "daily-resting-heart-rate")
        is None
    )
    _apply_component(_DayBuilder(), {}, "unknown", {})
    assert _interval_seconds(None) is None
    assert _interval_seconds({"startTime": "now"}) is None
    assert _interval_seconds({"startTime": "bad", "endTime": "bad"}) is None
    assert _duration_seconds(1) is None


async def test_health_storage_lifecycle_and_rollbacks(
    health_storage: SqliteGoogleHealthStorage,
) -> None:
    now = datetime(2026, 8, 16, tzinfo=UTC)
    await health_storage.store_oauth_state(
        "valid", USER, expires_at=now + timedelta(minutes=5)
    )
    assert await health_storage.consume_oauth_state("valid", now=now) == (USER, 0)
    assert await health_storage.consume_oauth_state("valid", now=now) is None
    await health_storage.store_oauth_state(
        "expired", USER, expires_at=now - timedelta(seconds=1)
    )
    assert await health_storage.consume_oauth_state("expired", now=now) is None

    await _seed_conn(
        health_storage, scopes=(GOOGLE_HEALTH_SCOPES[1], GOOGLE_HEALTH_SCOPES[0])
    )
    conn = await health_storage.get_connection(USER)
    assert conn is not None and conn.scopes == tuple(sorted(GOOGLE_HEALTH_SCOPES[:2]))
    assert await health_storage.list_active_connections() == [conn]

    assert (
        await health_storage.claim_manual_refresh(USER, cooldown_seconds=3600, now=now)
    )[0] is True
    blocked, nxt = await health_storage.claim_manual_refresh(
        USER, cooldown_seconds=3600, now=now + timedelta(minutes=1)
    )
    assert blocked is False and nxt is not None
    assert (
        await health_storage.claim_manual_refresh(
            USER, cooldown_seconds=3600, now=now + timedelta(hours=2)
        )
    )[0] is True
    assert await health_storage.claim_manual_refresh(
        "unknown", cooldown_seconds=10, now=now
    ) == (False, None)

    await health_storage.upsert_daily_summaries(
        USER, [{"date": "2026-08-16", "steps": 100}, {"date": ""}, {"steps": 9}]
    )
    await health_storage.upsert_daily_summaries(
        USER, [{"date": "2026-08-16", "steps": 200}]
    )
    await health_storage.upsert_daily_summaries(USER, [{"date": ""}])
    for d, raw in (("2026-08-15", "not-json"), ("2026-08-14", "[]")):
        await health_storage.conn.execute(
            "INSERT INTO google_health_daily_summaries VALUES (?, ?, ?, 'now')",
            (USER, d, raw),
        )
    assert await health_storage.get_daily_summaries(
        USER, start_date="2026-08-14", end_date="2026-08-17"
    ) == [{"date": "2026-08-16", "steps": 200}]

    await health_storage.mark_synced(USER)
    await health_storage.mark_reauthorization_required(USER, "bad\nerror")
    reauth = await health_storage.get_connection(USER)
    assert reauth is not None and (
        reauth.status,
        reauth.encrypted_refresh_token,
        reauth.last_sync_error,
    ) == (
        "reauthorization_required",
        None,
        "authorization_required",
    )
    assert await health_storage.list_active_connections() == []
    await health_storage.conn.execute(
        "UPDATE google_health_connections "
        "SET encrypted_refresh_token = 'e', scopes_json = 'bad' "
        "WHERE telegram_user_id = ?",
        (USER,),
    )
    assert await health_storage.claim_manual_refresh(
        USER, cooldown_seconds=10, now=now
    ) == (False, None)
    assert (await health_storage.get_connection(USER) or reauth).scopes == ()
    assert await health_storage.delete_connection(USER) is True
    assert await health_storage.delete_connection(USER) is False
    assert _parse_timestamp("2026-08-16T00:00:00").tzinfo == UTC

    # Identity replacement, window replacement, and retained-work cancellation
    await _seed_conn(health_storage, health_id="old-id")
    await health_storage.upsert_daily_summaries(
        USER, [{"date": "2026-08-15", "steps": 100}]
    )
    await health_storage.mark_synced(USER)
    await health_storage.claim_manual_refresh(USER, cooldown_seconds=3600, now=now)
    await _seed_conn(health_storage, token="new", health_id="new-id")
    rep = await health_storage.get_connection(USER)
    assert rep is not None and (
        rep.health_user_id,
        rep.last_synced_at,
        rep.last_refresh_requested_at,
    ) == ("new-id", None, None)
    assert (
        await health_storage.get_daily_summaries(
            USER, start_date="2026-08-15", end_date="2026-08-21"
        )
        == []
    )

    await health_storage.mark_synced(USER)
    await health_storage.claim_manual_refresh(USER, cooldown_seconds=3600, now=now)
    await _seed_conn(health_storage, token="same", health_id="new-id")
    same = await health_storage.get_connection(USER)
    assert (
        same is not None
        and same.last_synced_at is not None
        and same.last_refresh_requested_at is not None
    )

    await health_storage.upsert_daily_summaries(
        USER,
        [{"date": "2026-08-20", "steps": 200}, {"date": "2026-08-21", "steps": 300}],
    )
    await health_storage.replace_daily_summaries(
        USER, [{"date": ""}], start_date="2026-08-20", end_date="2026-08-21"
    )
    assert await health_storage.get_daily_summaries(
        USER, start_date="2026-08-20", end_date="2026-08-22"
    ) == [{"date": "2026-08-21", "steps": 300}]

    # Retained nutrition work cancelled on reconnect with different account
    await health_storage.nutrition.enqueue(
        meal_id=900,
        owner_id=USER,
        telegram_user_id=USER,
        health_user_id="new-id",
        payload={"nutritionLog": {"energy": {"kcal": 1}}},
        operation="upsert",
    )
    await health_storage.delete_connection(USER)
    await health_storage.conn.execute(
        "UPDATE nutrition_exports "
        "SET status = 'authorization_required' WHERE meal_id = 900"
    )
    await _seed_conn(health_storage, health_id="third-id")
    assert (await health_storage.nutrition.meal(900) or {})["status"] == "cancelled"
    assert (await health_storage.nutrition.revisions(900))[0]["state"] == "cancelled"

    # Rollback on delete / upsert / window replacement failures
    with (
        patch.object(
            health_storage.nutrition,
            "cancel",
            AsyncMock(side_effect=RuntimeError("boom")),
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        await health_storage.delete_connection(USER)
    assert await health_storage.get_connection(USER) is not None

    await health_storage.upsert_daily_summaries(
        USER, [{"date": "2026-08-15", "steps": 100}]
    )
    await health_storage.conn.execute(
        "CREATE TRIGGER fail_conn BEFORE INSERT ON google_health_connections "
        "BEGIN SELECT RAISE(ABORT, 'conn fail'); END"
    )
    try:
        with pytest.raises(aiosqlite.IntegrityError, match="conn fail"):
            await _seed_conn(health_storage, health_id="fourth-id")
    finally:
        await health_storage.conn.execute("DROP TRIGGER fail_conn")
    assert (
        await health_storage.get_connection(USER) or rep
    ).health_user_id == "third-id"

    await health_storage.conn.execute(
        "CREATE TRIGGER fail_sum BEFORE INSERT ON google_health_daily_summaries "
        "BEGIN SELECT RAISE(ABORT, 'sum fail'); END"
    )
    try:
        with pytest.raises(aiosqlite.IntegrityError, match="sum fail"):
            await health_storage.replace_daily_summaries(
                USER,
                [{"date": "2026-08-15", "steps": 200}],
                start_date="2026-08-15",
                end_date="2026-08-16",
            )
    finally:
        await health_storage.conn.execute("DROP TRIGGER fail_sum")
    assert await health_storage.get_daily_summaries(
        USER, start_date="2026-08-15", end_date="2026-08-16"
    ) == [{"date": "2026-08-15", "steps": 100}]

    # AppContainer owns health storage lifecycle
    c = await aiosqlite.connect(":memory:", isolation_level=None)
    app_container = AppContainer(conn=c)
    await app_container.initialize_all_storages()
    assert app_container.google_health_storage is app_container.google_health_storage
    await app_container.close()


async def test_health_service_oauth_and_identity_protection(
    health_storage: SqliteGoogleHealthStorage,
) -> None:
    config = _config()
    client = create_autospec(GoogleHealthClient, instance=True, spec_set=True)
    client.exchange_code = AsyncMock(
        return_value=GoogleTokenResponse("access", 3600, None, ())
    )
    client.get_identity = AsyncMock(
        return_value=GoogleHealthIdentity("health-id", "fitbit-id")
    )
    service = GoogleHealthService(config, health_storage, client=client)
    await _seed_conn(health_storage, token=config.cipher.encrypt("old-refresh"))

    state = parse_qs(
        urlsplit(await service.begin_authorization(f"{USER}-thread-5")).query
    )["state"][0]
    done = await service.complete_authorization(state=state, code="code", error=None)
    assert done.connected and done.telegram_user_id == USER
    stored = await health_storage.get_connection(USER)
    assert (
        stored is not None
        and config.cipher.decrypt(stored.encrypted_refresh_token or "") == "old-refresh"
    )

    # Error / missing state / missing code / missing refresh / new identity guards
    cancel_state = parse_qs(urlsplit(await service.begin_authorization(USER)).query)[
        "state"
    ][0]
    assert (
        await service.complete_authorization(
            state=cancel_state, code=None, error="access_denied"
        )
    ).connected is False
    with pytest.raises(GoogleHealthOAuthError, match="invalid or expired"):
        await service.complete_authorization(
            state=cancel_state, code="code", error=None
        )
    with pytest.raises(GoogleHealthOAuthError, match="state is missing"):
        await service.complete_authorization(state="", code="code", error=None)

    for uid, code_arg, tok, ident, match in (
        (
            "telegram-chat-45",
            None,
            GoogleTokenResponse("a", 3600, None, ()),
            GoogleHealthIdentity("h", None),
            "code is missing",
        ),
        (
            "telegram-chat-43",
            "code",
            GoogleTokenResponse("a", 3600, None, ()),
            GoogleHealthIdentity("h", None),
            "refresh token",
        ),
        (
            USER,
            "code",
            GoogleTokenResponse("a", 3600, None, ()),
            GoogleHealthIdentity("other-id", None),
            "refresh token",
        ),
    ):
        st = parse_qs(urlsplit(await service.begin_authorization(uid)).query)["state"][
            0
        ]
        client.exchange_code.return_value = tok
        client.get_identity.return_value = ident
        with pytest.raises(GoogleHealthOAuthError, match=match):
            await service.complete_authorization(state=st, code=code_arg, error=None)

    st44 = parse_qs(
        urlsplit(await service.begin_authorization("telegram-chat-44")).query
    )["state"][0]
    client.exchange_code.return_value = GoogleTokenResponse(
        "a", 3600, "new-refresh", ()
    )
    assert (
        await service.complete_authorization(state=st44, code="code", error=None)
    ).connected is True

    assert (await service.connection_status(f"{USER}-thread-5"))[
        "status"
    ] == "connected"
    assert await service.connection_status("telegram-chat-99") == {
        "status": "not_connected"
    }
    assert (await service.summary(USER, days=7))["status"] == "success"
    assert service._decrypt_existing_token(None) is None
    assert service._decrypt_existing_token(_conn_obj(None)) is None
    assert service._decrypt_existing_token(_conn_obj("invalid")) is None
    with pytest.raises(GoogleHealthOAuthError, match="private Telegram chat"):
        await service.summary("telegram-http-user")
    await service.close()


async def test_health_service_sync_modes_and_disconnect(
    health_storage: SqliteGoogleHealthStorage, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config()
    client = create_autospec(GoogleHealthClient, instance=True, spec_set=True)
    service = GoogleHealthService(config, health_storage, client=client)
    assert (await service.sync_user(USER)).status == "not_connected"
    assert await service.disconnect("telegram-chat-99") is False

    # Non-connected summary without last_synced_at or last_sync_error
    await _seed_conn(health_storage, token="invalid")
    await health_storage.conn.execute(
        "UPDATE google_health_connections "
        "SET status = 'disconnected', last_synced_at = NULL, last_sync_error = NULL "
        "WHERE telegram_user_id = ?",
        (USER,),
    )
    assert await service.summary(USER) == {"status": "disconnected"}

    # Invalid stored token -> reauth (also checks last_synced_at on non-connected)
    await _seed_conn(health_storage, token="invalid")
    await health_storage.mark_synced(USER)
    assert (await service.sync_user(USER)).status == "reauthorization_required"
    assert (await service.refresh_user(USER)).status == "reauthorization_required"
    assert (await service.sync_user(USER)).status == "reauthorization_required"
    reauth_sum = await service.summary(USER)
    assert reauth_sum["status"] == "reauthorization_required"
    assert reauth_sum["last_sync_error"] == "stored_token_invalid"
    assert reauth_sum["last_synced_at"] is not None

    # Token refresh error modes
    for exc, expected in (
        (
            GoogleHealthAuthError("reauth", status_code=401, error_code="expired"),
            "reauthorization_required",
        ),
        (
            GoogleHealthApiError("bad", error_code="invalid_grant"),
            "reauthorization_required",
        ),
        (GoogleHealthApiError("tmp", error_code="server_error"), "failed"),
    ):
        await _seed_conn(health_storage, token=config.cipher.encrypt("refresh"))
        client.refresh_access_token = AsyncMock(side_effect=exc)
        assert (await service.sync_user(USER)).status == expected

    # Data fetch 401 and 429
    client.refresh_access_token = AsyncMock(
        return_value=GoogleTokenResponse("access", 3600, None, GOOGLE_HEALTH_SCOPES)
    )
    for exc, expected in (
        (
            GoogleHealthAuthError(
                "expired", status_code=401, error_code="expired_token"
            ),
            "reauthorization_required",
        ),
        (
            GoogleHealthApiError("rl", status_code=429, error_code="rateLimitExceeded"),
            "failed",
        ),
    ):
        await _seed_conn(health_storage, token=config.cipher.encrypt("refresh"))
        client.list_data_points = AsyncMock(side_effect=exc)
        assert (await service.sync_user(USER)).status == expected
    assert "data_type=steps status_code=429 error_code=rateLimitExceeded" in caplog.text

    # Successful sync with 403 partial scope, stale eviction, cooldown, disconnect
    await _seed_conn(health_storage, token=config.cipher.encrypt("refresh"))
    stale_date, _ = _date_window(7)
    provider_date = (
        (datetime.fromisoformat(stale_date) + timedelta(days=1)).date().isoformat()
    )

    async def _list(*args: object, **_: object) -> list[dict[str, object]]:
        if str(args[1]) == "exercise":
            raise GoogleHealthAuthError(
                "scope", status_code=403, error_code="forbidden"
            )
        if str(args[1]) == "steps":
            return [
                {
                    "steps": {
                        "count": 8420,
                        "interval": {
                            "startTime": f"{provider_date}T00:00:00Z",
                            "endTime": f"{provider_date}T23:59:59Z",
                        },
                    }
                }
            ]
        return []

    client.list_data_points = AsyncMock(side_effect=_list)
    await health_storage.upsert_daily_summaries(
        USER, [{"date": stale_date, "steps": 1}]
    )
    await health_storage.nutrition.enqueue(
        meal_id=1,
        owner_id=USER,
        telegram_user_id=USER,
        health_user_id="health-id",
        payload={"nutritionLog": {}},
        operation="upsert",
    )
    res = await service.sync_user(USER, days=7)
    assert (res.status, res.records_fetched, res.google_health_sync) == (
        "success",
        1,
        {"pending": 1},
    )
    assert "exercise" in res.unavailable_data_types
    summary = await service.summary(USER, days=7)
    assert summary["days"][0]["steps"] == 8420 and all(
        d["date"] != stale_date for d in summary["days"]
    )
    assert (await service.refresh_user(USER)).status == "success"
    assert (await service.refresh_user(USER)).status == "rate_limited"
    assert len(await service.sync_all()) == 1

    await _seed_conn(health_storage, token="invalid")
    assert await service.disconnect(USER) is True
    await _seed_conn(health_storage, token=config.cipher.encrypt("refresh"))
    client.revoke_token = AsyncMock(
        side_effect=GoogleHealthApiError("revocation failed")
    )
    assert await service.disconnect(USER) is True
    assert await service.summary(USER) == {"status": "not_connected"}
    await service.close()


def test_format_health_summary_scheduler_and_tool() -> None:
    assert "/connect_health" in format_health_summary({"status": "not_connected"})
    assert "authorization again" in format_health_summary(
        {"status": "reauthorization_required"}
    )
    assert "recently" in format_health_summary({"status": "rate_limited"})
    assert "couldn't" in format_health_summary({"status": "failed"})
    assert "no imported records" in format_health_summary(
        {"status": "success", "days": [], "trends": {}}
    )
    text = format_health_summary(
        {
            "status": "success",
            "days": [
                {
                    "date": "2026-08-16",
                    "steps": 8420,
                    "distance_meters": 4200,
                    "active_minutes": 42,
                    "active_zone_minutes": 20,
                    "resting_heart_rate_bpm": 58,
                    "sleep": [{"minutes": 431}],
                    "workouts": [{"type": "Weights"}],
                },
                {"date": "2026-08-17"},
                {"date": 123},
                "bad",
            ],
            "trends": {
                "steps": {"average": 7000},
                "sleep_minutes": {"average": 400},
                "resting_heart_rate_bpm": {"average": 60},
                "unknown": {},
            },
        }
    )
    assert (
        "8,420 steps" in text
        and "7-day data averages" in text
        and "medical advice" in text
        and "weight" not in text
    )
    assert "medical advice" in format_health_summary(
        {"status": "success", "days": [{"date": "2026-08-16"}]}
    )
    assert _build_trends([{"sleep": [{"minutes": 90}]}]) == {
        "sleep_minutes": {"average": 90.0, "latest": 90, "days_with_data": 1}
    }


async def test_scheduler_and_health_summary_tool() -> None:
    service = MagicMock()
    service.config.sync_interval_hours = 12
    service.sync_all = AsyncMock(return_value=[])
    scheduler = GoogleHealthScheduler(service)
    with (
        patch.object(scheduler.scheduler, "start") as start,
        patch.object(scheduler.scheduler, "shutdown") as shutdown,
    ):
        await scheduler.start()
        await scheduler.start()
        assert scheduler._running is True
        start.assert_called_once()
        await scheduler._sync_all()
        await scheduler.stop()
        await scheduler.stop()
    shutdown.assert_called_once_with(wait=True)
    service.sync_all = AsyncMock(side_effect=RuntimeError("provider down"))
    await scheduler._sync_all()

    reset_container_for_tests()
    priv_ctx = MockToolContext(
        user_id=USER, state=MockState({"telegram_chat_type": "private"})
    )
    assert (await get_health_summary(cast(Any, priv_ctx)))["status"] == "error"

    storage = MagicMock(get_connection=AsyncMock(return_value=None))
    set_container(MagicMock(google_health_storage=storage))
    try:
        assert (
            await get_health_summary(cast(Any, MockToolContext(user_id="x")), days=0)
        )["status"] == "error"
        assert (await get_health_summary(cast(Any, MockToolContext(user_id=None))))[
            "status"
        ] == "error"
        group_ctx = MockToolContext(
            user_id=USER, state=MockState({"telegram_chat_type": "group"})
        )
        assert (await get_health_summary(cast(Any, group_ctx)))["status"] == "error"
        assert await get_health_summary(cast(Any, priv_ctx)) == {
            "status": "not_connected"
        }
        storage.get_connection.assert_awaited_once_with(USER)
    finally:
        reset_container_for_tests()
