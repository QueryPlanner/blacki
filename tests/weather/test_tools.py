"""Tests for weather tools."""

from typing import Any
from unittest.mock import MagicMock, create_autospec, patch

import httpx
import pytest

import blacki.features.weather.tools as wt
from blacki.features.weather.tools import (
    GEOCODING_API_URL,
    WEATHER_API_URL,
    _geocode_location,
    _get_shared_client,
    cleanup_weather_client,
    get_current_weather,
    get_weather_description,
    get_weather_forecast,
)

LONDON = {
    "name": "London",
    "latitude": 51.50853,
    "longitude": -0.12574,
    "timezone": "Europe/London",
    "country": "United Kingdom",
}


def _json_resp(payload: dict[str, Any]) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def _route_get(geo: Any, weather: Any) -> Any:
    async def side_effect(url: str, **kwargs: Any) -> Any:
        if url == GEOCODING_API_URL:
            return geo
        if url == WEATHER_API_URL:
            if isinstance(weather, Exception):
                raise weather
            return weather
        raise ValueError(f"Unexpected URL: {url}")

    return side_effect


@pytest.fixture
def tool_context() -> MagicMock:
    ctx = MagicMock()
    ctx.user_id = "test_user"
    return ctx


@pytest.fixture
def mock_client() -> Any:
    return create_autospec(httpx.AsyncClient, spec_set=True, instance=True)


def test_get_weather_description() -> None:
    assert get_weather_description(0) == "Clear sky"
    assert get_weather_description(95) == "Thunderstorm"
    assert get_weather_description(999) == "Unknown (999)"


async def test_shared_client_lifecycle() -> None:
    wt._weather_client = None
    c1 = await _get_shared_client()
    assert isinstance(c1, httpx.AsyncClient)
    assert await _get_shared_client() is c1
    await cleanup_weather_client()
    c2 = await _get_shared_client()
    assert c2 is not c1
    await cleanup_weather_client()
    await cleanup_weather_client()


async def test_geocode_location_success_and_not_found(mock_client: Any) -> None:
    mock_client.get.return_value = _json_resp({"results": [LONDON]})
    assert await _geocode_location("London", mock_client) == LONDON
    mock_client.get.assert_called_once_with(
        GEOCODING_API_URL,
        params={"name": "London", "count": 1, "language": "en", "format": "json"},
    )
    mock_client.get.return_value = _json_resp({"results": []})
    assert await _geocode_location("UnknownCity123", mock_client) is None


async def test_geocode_location_fallback_success(mock_client: Any) -> None:
    viman = {
        "name": "Viman Nagar",
        "latitude": 18.56848,
        "longitude": 73.91584,
        "timezone": "Asia/Kolkata",
        "country": "India",
    }
    mock_client.get.side_effect = [
        _json_resp({"results": []}),
        _json_resp({"results": [viman]}),
    ]
    assert await _geocode_location("Viman Nagar, Pune", mock_client) == viman
    assert mock_client.get.call_count == 2


async def test_geocode_location_errors(mock_client: Any) -> None:
    mock_client.get.side_effect = httpx.RequestError(
        "Network error", request=MagicMock()
    )
    with pytest.raises(httpx.RequestError):
        await _geocode_location("London", mock_client)

    resp500 = MagicMock(status_code=500)
    mock_client.get.side_effect = httpx.HTTPStatusError(
        "err", request=MagicMock(), response=resp500
    )
    with pytest.raises(httpx.HTTPStatusError):
        await _geocode_location("London", mock_client)

    resp404 = MagicMock(status_code=404)
    mock_client.get.side_effect = httpx.HTTPStatusError(
        "404", request=MagicMock(), response=resp404
    )
    assert await _geocode_location("London", mock_client) is None


@patch("blacki.features.weather.tools._get_shared_client")
async def test_get_current_weather_success(
    mock_get_shared: Any, mock_client: Any, tool_context: Any
) -> None:
    mock_get_shared.return_value = mock_client
    weather = _json_resp(
        {
            "current": {
                "temperature_2m": 15.0,
                "relative_humidity_2m": 70,
                "apparent_temperature": 14.5,
                "weather_code": 3,
                "wind_speed_10m": 10.5,
            },
            "current_units": {
                "temperature_2m": "°C",
                "apparent_temperature": "°C",
                "relative_humidity_2m": "%",
                "wind_speed_10m": "km/h",
            },
        }
    )
    mock_client.get.side_effect = _route_get(_json_resp({"results": [LONDON]}), weather)
    res = await get_current_weather(tool_context, "London")
    assert res["status"] == "success"
    assert res["location"]["name"] == "London"
    assert res["current_weather"]["temperature"] == "15.0 °C"
    assert res["current_weather"]["condition"] == "Overcast"


@patch("blacki.features.weather.tools._get_shared_client")
async def test_get_weather_forecast_success(
    mock_get_shared: Any, mock_client: Any, tool_context: Any
) -> None:
    mock_get_shared.return_value = mock_client
    forecast = _json_resp(
        {
            "daily": {
                "time": ["2023-10-01", "2023-10-02"],
                "temperature_2m_max": [20.0, 22.0],
                "temperature_2m_min": [10.0, 12.0],
                "precipitation_probability_max": [10, 50],
                "weather_code": [0, 61],
            },
            "daily_units": {
                "temperature_2m_max": "°C",
                "temperature_2m_min": "°C",
                "precipitation_probability_max": "%",
            },
        }
    )
    mock_client.get.side_effect = _route_get(
        _json_resp({"results": [LONDON]}), forecast
    )
    res = await get_weather_forecast(tool_context, "London", days=2)
    assert res["status"] == "success" and len(res["forecast"]) == 2
    assert res["forecast"][0]["max_temp"] == "20.0 °C"
    assert res["forecast"][1]["condition"] == "Slight rain"


@pytest.mark.parametrize(
    ("fn", "api_err_msg"),
    [
        (get_current_weather, "Failed to fetch weather data"),
        (get_weather_forecast, "Failed to fetch weather forecast"),
    ],
)
@patch("blacki.features.weather.tools._get_shared_client")
async def test_weather_error_paths(
    mock_get_shared: Any,
    mock_client: Any,
    tool_context: Any,
    fn: Any,
    api_err_msg: str,
) -> None:
    mock_get_shared.return_value = mock_client
    empty = await fn(tool_context, "   ")
    assert empty["status"] == "error" and "Location cannot be empty" in empty["message"]

    mock_client.get.return_value = _json_resp({"results": []})
    not_found = await fn(tool_context, "UnknownCity")
    assert (
        not_found["status"] == "error"
        and "Could not find coordinates" in not_found["message"]
    )

    mock_client.get.side_effect = _route_get(
        _json_resp({"results": [LONDON]}),
        httpx.RequestError("net", request=MagicMock()),
    )
    api_err = await fn(tool_context, "London")
    assert api_err["status"] == "error" and api_err_msg in api_err["message"]
