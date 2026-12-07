# mypy: ignore-errors
"""Tests for TelegramBot's delegation to the settings menu and profile loading."""

from unittest.mock import AsyncMock, create_autospec, patch

import pytest

from blacki.models.inference import InferenceProfile, ReasoningConfig, ReasoningEffort
from blacki.runtime.adk import AdkRuntime
from blacki.surfaces.telegram import TelegramConfig
from blacki.surfaces.telegram.api import TelegramApiClient
from blacki.surfaces.telegram.bot import TelegramBot
from blacki.surfaces.telegram.types import CallbackQuery, Chat, Message, Update, User


@pytest.fixture
def bot() -> TelegramBot:
    config = TelegramConfig(telegram_enabled=True, telegram_bot_token="test-token")
    inst = TelegramBot(config, create_autospec(AdkRuntime, instance=True))
    inst._api = create_autospec(TelegramApiClient, instance=True)
    return inst


def _cq(data: str) -> CallbackQuery:
    return CallbackQuery(
        id="cq1",
        from_user=User(id=1, is_bot=False, first_name="Test"),
        chat_instance="inst",
        data=data,
    )


async def test_safe_handle_update_callback_query_and_errors(bot: TelegramBot) -> None:
    cq = _cq("mod:m1")
    update = Update(update_id=1, callback_query=cq)
    with patch.object(bot, "_handle_callback_query", AsyncMock()) as mock_handle:
        await bot._safe_handle_update(update)
        mock_handle.assert_called_once_with(cq)

    state = bot._build_session_state(
        chat_id="123", message_thread_id=None, conversation_key="k"
    )
    assert "telegram_model_override" not in state
    with patch.object(
        bot, "_handle_callback_query", AsyncMock(side_effect=ValueError("fail"))
    ):
        await bot._safe_handle_update(update)


@pytest.mark.parametrize(
    ("command", "menu_method"),
    [("/model", "send_model_menu"), ("/thinking", "send_thinking_menu")],
)
async def test_handle_command_delegates_to_settings_menu(
    bot: TelegramBot, command: str, menu_method: str
) -> None:
    msg = Message(
        message_id=42,
        date="2024-01-01T00:00:00Z",
        chat=Chat(id=123, type="private"),
    )
    with patch.object(bot._settings_menu, menu_method, AsyncMock()) as mock_send:
        await bot._handle_command(msg, command)
        mock_send.assert_awaited_once_with(123, None)


async def test_handle_callback_query_routing(bot: TelegramBot) -> None:
    health_cq = _cq("health:cancel")
    with patch.object(bot, "_handle_health_callback", AsyncMock()) as mock_health:
        await bot._handle_callback_query(health_cq)
        mock_health.assert_awaited_once_with(health_cq)

    settings_cq = _cq("s:b")
    with patch.object(bot._settings_menu, "handle_callback", AsyncMock()) as mock_menu:
        await bot._handle_callback_query(settings_cq)
        mock_menu.assert_awaited_once_with(settings_cq)


@pytest.mark.parametrize("storage_fails", [True, False])
async def test_load_chat_profile_falls_back_to_environment(
    bot: TelegramBot, monkeypatch: pytest.MonkeyPatch, storage_fails: bool
) -> None:
    monkeypatch.setenv("ROOT_AGENT_REASONING_EFFORT", "max")
    if storage_fails:
        with patch(
            "blacki.surfaces.telegram.bot.get_preferences_storage",
            side_effect=RuntimeError("storage unavailable"),
        ):
            profile = await bot._load_chat_profile(123)
    else:
        with (
            patch(
                "blacki.surfaces.telegram.bot.get_preferences_storage",
                return_value=AsyncMock(),
            ),
            patch(
                "blacki.surfaces.telegram.bot.load_inference_profile",
                AsyncMock(return_value=None),
            ),
        ):
            profile = await bot._load_chat_profile(123)

    assert profile == InferenceProfile(
        reasoning=ReasoningConfig(effort=ReasoningEffort.MAX)
    )
