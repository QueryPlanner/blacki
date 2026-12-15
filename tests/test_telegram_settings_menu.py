# mypy: ignore-errors
"""Tests for the standalone Telegram settings-menu UI (model/thinking panels)."""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import aiosqlite
import pytest

from blacki.core.storage.preferences import SqlitePreferencesStorage
from blacki.models.inference import (
    INFERENCE_PROFILE_PREFERENCE_KEY,
    LEGACY_MODEL_PREFERENCE_KEY,
    InferenceProfile,
    ReasoningConfig,
    ReasoningEffort,
    load_inference_profile,
    update_inference_profile,
)
from blacki.models.openai.responses import OpenAIResponsesLlm
from blacki.surfaces.telegram.api import TelegramApiClient
from blacki.surfaces.telegram.settings_menu import SettingsMenu
from blacki.surfaces.telegram.types import (
    CallbackQuery,
    Chat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    ParseMode,
    User,
)

_GET_PREFS = "blacki.surfaces.telegram.settings_menu.get_preferences_storage"
_UPDATE_PROFILE = "blacki.surfaces.telegram.settings_menu.update_inference_profile"


def _query(data: str, *, with_message: bool = True) -> CallbackQuery:
    msg = (
        Message(
            message_id=42,
            date="2024-01-01T00:00:00Z",
            chat=Chat(id=123, type="private"),
        )
        if with_message
        else None
    )
    return CallbackQuery(
        id="cq1",
        from_user=User(id=1, is_bot=False, first_name="Test"),
        chat_instance="inst",
        data=data,
        message=msg,
    )


def _cap(
    *,
    supports_effort: bool = True,
    supported_efforts: tuple[object, ...] | None = ("max",),
    mandatory: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        reasoning=SimpleNamespace(
            supports_effort=supports_effort,
            supported_efforts=supported_efforts,
            mandatory=mandatory,
        )
    )


def _callback_values(markup: InlineKeyboardMarkup) -> list[str | None]:
    return [
        btn.callback_data
        for row in markup.inline_keyboard
        for btn in row
        if btn.callback_data is not None
    ]


@asynccontextmanager
async def _sqlite_menu(
    mock_api: MagicMock,
) -> AsyncIterator[tuple[SettingsMenu, SqlitePreferencesStorage]]:
    conn = await aiosqlite.connect(":memory:", isolation_level=None)
    conn.row_factory = aiosqlite.Row
    storage = SqlitePreferencesStorage(conn, asyncio.Lock())
    await storage.initialize()
    menu = SettingsMenu(
        api_provider=lambda: mock_api,
        load_profile=lambda chat_id: load_inference_profile(storage, str(chat_id)),
        openai_model=lambda: None,
    )
    try:
        yield menu, storage
    finally:
        await storage.close()
        await storage.conn.close()


@pytest.fixture
def mock_api() -> MagicMock:
    return create_autospec(TelegramApiClient, instance=True, spec_set=True)


@pytest.fixture
def load_profile() -> AsyncMock:
    return AsyncMock(return_value=InferenceProfile())


@pytest.fixture
def menu(mock_api: MagicMock, load_profile: AsyncMock) -> SettingsMenu:
    model = OpenAIResponsesLlm("gpt-6-luna", api_key="test-key")
    return SettingsMenu(
        api_provider=lambda: mock_api,
        load_profile=load_profile,
        openai_model=lambda: model,
    )


async def test_send_model_menu_success_and_unknown_model(
    menu: SettingsMenu, mock_api: MagicMock, load_profile: AsyncMock
) -> None:
    await menu.send_model_menu(chat_id=123, message_thread_id=None)
    kwargs = mock_api.send_message.call_args.kwargs
    assert kwargs["chat_id"] == 123
    assert "reply_markup" in kwargs

    load_profile.return_value = InferenceProfile(model="unknown_model_id")
    with patch.dict(os.environ, {"ROOT_AGENT_MODEL": "default"}):
        await menu.send_model_menu(chat_id=123, message_thread_id=None)
    assert "unknown\\_model\\_id" in mock_api.send_message.call_args.kwargs["text"]


@pytest.mark.parametrize("method", ["send_model_menu", "send_thinking_menu"])
async def test_send_menu_swallows_api_error(
    menu: SettingsMenu, mock_api: MagicMock, method: str
) -> None:
    mock_api.send_message.side_effect = RuntimeError("send failed")
    await getattr(menu, method)(chat_id=123, message_thread_id=None)
    mock_api.send_message.assert_awaited_once()


@pytest.mark.parametrize(
    ("data", "with_message", "expected_text"),
    [
        ("invalid", True, "Unknown action"),
        ("mod:m1", False, "Model preset expired. Use /model <model-id>."),
        ("mod:unknown", True, "Model preset expired. Use /model <model-id>."),
        ("s:m:m_default", False, "Settings expired"),
        ("s:r:not-real", True, "Unknown thinking option"),
    ],
)
async def test_handle_callback_rejections(
    menu: SettingsMenu,
    mock_api: MagicMock,
    data: str,
    with_message: bool,
    expected_text: str,
) -> None:
    with patch(_UPDATE_PROFILE, new=AsyncMock()) as update:
        await menu.handle_callback(_query(data, with_message=with_message))
    update.assert_not_awaited()
    mock_api.edit_message_text.assert_not_called()
    mock_api.answer_callback_query.assert_called_once_with("cq1", text=expected_text)


@pytest.mark.parametrize("data", ["mod:m_default", "s:x"])
async def test_reset_and_default_callbacks_clear_profile(
    menu: SettingsMenu, mock_api: MagicMock, data: str
) -> None:
    storage = AsyncMock()
    with (
        patch(_GET_PREFS, return_value=storage),
        patch(_UPDATE_PROFILE, new=AsyncMock()) as update,
    ):
        await menu.handle_callback(_query(data))
    update.assert_awaited_once_with(storage, "123", {"model": None, "reasoning": None})


async def test_handle_callback_query_edit_msg_exception(
    menu: SettingsMenu, mock_api: MagicMock
) -> None:
    mock_api.edit_message_text.side_effect = Exception("fail")
    with (
        patch(_GET_PREFS, return_value=AsyncMock()),
        patch(_UPDATE_PROFILE, new=AsyncMock()),
    ):
        await menu.handle_callback(_query("mod:m_default"))
    mock_api.answer_callback_query.assert_called_once()


def test_settings_callback_data_is_within_telegram_limit(menu: SettingsMenu) -> None:
    text, markup = menu._build_model_menu(InferenceProfile())
    assert text
    values = _callback_values(markup)
    assert values
    assert all(len(v.encode("utf-8")) <= 64 for v in values if v is not None)


async def test_reasoning_callback_preserves_model(
    menu: SettingsMenu, load_profile: AsyncMock
) -> None:
    profile = InferenceProfile(
        model="gpt-6.1-terra",
        reasoning=ReasoningConfig(effort=ReasoningEffort.HIGH),
    )
    load_profile.return_value = profile
    storage = AsyncMock()
    with (
        patch(_GET_PREFS, return_value=storage),
        patch.object(
            menu,
            "_resolve_capabilities",
            AsyncMock(return_value=_cap(supported_efforts=("low", "high", "max"))),
        ),
        patch(_UPDATE_PROFILE, new=AsyncMock()) as update,
    ):
        await menu.handle_callback(_query("s:r:max"))

    update.assert_awaited_once_with(
        storage,
        "123",
        {"reasoning": ReasoningConfig(effort=ReasoningEffort.MAX)},
        base_profile=profile,
    )


async def test_reasoning_callback_migrates_legacy_model(mock_api: MagicMock) -> None:
    async with _sqlite_menu(mock_api) as (menu, storage):
        await storage.set("123", LEGACY_MODEL_PREFERENCE_KEY, "legacy-model")
        with (
            patch(_GET_PREFS, return_value=storage),
            patch.object(menu, "_resolve_capabilities", AsyncMock(return_value=_cap())),
        ):
            await menu.handle_callback(_query("s:r:max"))
        assert await storage.get("123", INFERENCE_PROFILE_PREFERENCE_KEY) == {
            "model": "legacy-model",
            "reasoning": {"effort": "max"},
        }


async def test_stale_reasoning_callback_preserves_new_model(
    mock_api: MagicMock,
) -> None:
    async with _sqlite_menu(mock_api) as (menu, storage):
        await storage.set("123", LEGACY_MODEL_PREFERENCE_KEY, "legacy-model")

        async def switch_during_lookup(model_id: str) -> SimpleNamespace:
            assert model_id == "legacy-model"
            await update_inference_profile(
                storage, "123", {"model": "new-model", "reasoning": None}
            )
            return _cap()

        with (
            patch(_GET_PREFS, return_value=storage),
            patch.object(
                menu, "_resolve_capabilities", side_effect=switch_during_lookup
            ),
        ):
            await menu.handle_callback(_query("s:r:max"))

        assert await storage.get("123", INFERENCE_PROFILE_PREFERENCE_KEY) == {
            "model": "new-model",
            "reasoning": None,
            "verified_openai_model": None,
        }
        assert (
            "Could not save settings"
            in mock_api.edit_message_text.await_args.kwargs["text"]
        )


async def test_thinking_menu_capability_rendering(
    menu: SettingsMenu, mock_api: MagicMock, load_profile: AsyncMock
) -> None:
    with patch.object(
        menu,
        "_resolve_capabilities",
        AsyncMock(
            return_value=_cap(supported_efforts=("none", "high", "max"), mandatory=True)
        ),
    ):
        _, markup = await menu._build_thinking_menu(InferenceProfile())
    labels = [b.text for row in markup.inline_keyboard for b in row]
    assert not any(label.startswith("Off") for label in labels)
    assert any(label.startswith("High") for label in labels)

    with patch.object(menu, "_resolve_capabilities", AsyncMock(return_value=_cap())):
        _, markup = await menu._build_thinking_menu(InferenceProfile())
    assert [b.callback_data for b in markup.inline_keyboard[0]] == [
        "s:r:inherit",
        "s:r:max",
    ]
    assert markup.inline_keyboard[-1][0].callback_data == "s:b"

    with patch.object(
        menu,
        "_resolve_capabilities",
        AsyncMock(return_value=_cap(supports_effort=False, supported_efforts=())),
    ):
        text, markup = await menu._build_thinking_menu(InferenceProfile())
    assert "does not expose effort controls" in text
    assert _callback_values(markup) == ["s:r:inherit", "s:b"]

    load_profile.return_value = InferenceProfile(model="gpt-6-luna")
    with patch(
        "blacki.surfaces.telegram.settings_menu.CatalogCapabilitiesResolver",
        side_effect=RuntimeError("capability client unavailable"),
    ):
        await menu.send_thinking_menu(chat_id=123, message_thread_id=None)
    assert _callback_values(mock_api.send_message.call_args.kwargs["reply_markup"]) == [
        "s:r:inherit",
        "s:b",
    ]


@pytest.mark.parametrize("close_error", [None, RuntimeError("close failed")])
async def test_aclose_closes_resolver(
    menu: SettingsMenu, close_error: Exception | None
) -> None:
    resolver = AsyncMock()
    resolver.aclose.side_effect = close_error
    menu._capabilities_resolver = resolver
    await menu.aclose()
    resolver.aclose.assert_awaited_once()
    assert menu._capabilities_resolver is None


async def test_callback_model_none_value_is_rejected_without_write(
    menu: SettingsMenu, mock_api: MagicMock
) -> None:
    with (
        patch.object(menu, "_parse_settings_callback", return_value=("model", None)),
        patch(_UPDATE_PROFILE, new=AsyncMock()) as update,
    ):
        await menu.handle_callback(_query("s:m:m1"))
    update.assert_not_awaited()
    assert (
        mock_api.answer_callback_query.await_args_list[-1].kwargs["text"]
        == "Model preset expired. Use /model <model-id>."
    )


async def test_callback_rejects_effort_not_supported_by_model(
    menu: SettingsMenu, mock_api: MagicMock
) -> None:
    with (
        patch(_GET_PREFS, return_value=AsyncMock()),
        patch.object(
            menu,
            "_resolve_capabilities",
            AsyncMock(return_value=_cap(supported_efforts=("low",))),
        ),
        patch(_UPDATE_PROFILE, new=AsyncMock()) as update,
    ):
        await menu.handle_callback(_query("s:r:max"))
    update.assert_not_awaited()
    assert mock_api.edit_message_text.await_count == 1


async def test_navigation_callbacks(menu: SettingsMenu, mock_api: MagicMock) -> None:
    markup = InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="Default", callback_data="s:r:inherit")]
        ]
    )
    with (
        patch(_GET_PREFS, return_value=AsyncMock()),
        patch.object(
            menu, "_build_thinking_menu", AsyncMock(return_value=("thinking", markup))
        ),
    ):
        await menu.handle_callback(_query("s:t"))
    mock_api.edit_message_text.assert_awaited_once_with(
        chat_id=123,
        message_id=42,
        text="thinking",
        parse_mode=ParseMode.MARKDOWN_V2,
        reply_markup=markup,
    )

    back_query = _query("s:b")
    with (
        patch(_GET_PREFS, return_value=AsyncMock()),
        patch.object(menu, "_edit_model_menu", AsyncMock()) as edit_menu,
    ):
        await menu.handle_callback(back_query)
    edit_menu.assert_awaited_once_with(back_query, 123)


async def test_helpers_and_edge_cases(menu: SettingsMenu, mock_api: MagicMock) -> None:
    assert SettingsMenu._parse_settings_callback("s:t") == ("thinking", None)
    assert SettingsMenu._parse_settings_callback("s:b") == ("back", None)
    assert SettingsMenu._parse_settings_callback("s:x") == ("reset", None)

    no_msg = _query("s:b", with_message=False)
    await menu._edit_model_menu(no_msg, 123)
    await menu._edit_error(no_msg, 123, "failed")
    mock_api.edit_message_text.assert_not_awaited()

    assert await menu._resolve_capabilities(None) is None
    assert await menu._resolve_capabilities("default") is None
    resolver = AsyncMock()
    resolver.resolve.return_value = None
    menu._capabilities_resolver = resolver
    assert await menu._resolve_capabilities("gpt-6-luna") is None
    assert resolver.resolve.await_args.args == ("gpt-6-luna",)

    assert menu._model_display_name("default") == "System Default"
    assert menu._model_display_name("acme/future-model") == "acme/future-model"
    assert menu._model_display_name("openrouter/openai/gpt-6-luna") == "GPT-6 Luna"
    assert menu._model_display_name("gpt-6.1-terra") == "GPT-6.1 Terra"
    assert (
        menu._reasoning_display(
            InferenceProfile(reasoning=ReasoningConfig(max_tokens=256))
        )
        == "Default"
    )

    unbounded = menu._reasoning_options(_cap(supported_efforts=None))
    assert ("max", "Max") in unbounded and ("none", "Off") in unbounded
    assert menu._reasoning_options(
        _cap(supported_efforts=(None, "inherit", "max"))
    ) == [
        ("inherit", "Default"),
        ("max", "Max"),
    ]
    assert SettingsMenu._reasoning_config("inherit") is None
    assert SettingsMenu._reasoning_config("not-an-effort") is None


@pytest.mark.parametrize(
    ("model_id", "saved_id", "display_name"),
    [
        ("gpt-6-luna", "gpt-6-luna", "GPT-6 Luna"),
        ("openrouter/openai/gpt-6-luna", "gpt-6-luna", "GPT-6 Luna"),
        ("  GPT-6.1-Terra ", "gpt-6.1-terra", "GPT-6.1 Terra"),
    ],
)
async def test_set_model_saves_plain_catalog_id(
    menu: SettingsMenu,
    mock_api: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    saved_id: str,
    display_name: str,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    storage = AsyncMock()
    with (
        patch(_GET_PREFS, return_value=storage),
        patch(_UPDATE_PROFILE, new=AsyncMock()) as update,
    ):
        await menu.set_model(chat_id=123, message_thread_id=7, model_id=model_id)

    update.assert_awaited_once_with(
        storage, "123", {"model": saved_id, "reasoning": None}, base_profile=None
    )
    kwargs = mock_api.send_message.await_args.kwargs
    assert kwargs["text"].startswith(f"Model saved for the next turn: {display_name}\n")
    assert kwargs["message_thread_id"] == 7


@pytest.mark.parametrize("api_key", [None, "", "   "])
async def test_set_model_refuses_openai_model_without_api_key(
    menu: SettingsMenu,
    mock_api: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    api_key: str | None,
) -> None:
    if api_key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", api_key)
    with patch(_UPDATE_PROFILE, new=AsyncMock()) as update:
        await menu.set_model(chat_id=123, message_thread_id=None, model_id="gpt-6-luna")
    update.assert_not_awaited()
    assert mock_api.send_message.await_args.kwargs["text"] == (
        "OpenAI is not configured. Configure workload identity or OPENAI_API_KEY."
    )


async def test_set_model_default_and_save_failure(
    menu: SettingsMenu, mock_api: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    storage = AsyncMock()
    with (
        patch(_GET_PREFS, return_value=storage),
        patch(_UPDATE_PROFILE, new=AsyncMock()) as update,
    ):
        await menu.set_model(chat_id=123, message_thread_id=None, model_id="default")
    update.assert_awaited_once_with(
        storage, "123", {"model": None, "reasoning": None}, base_profile=None
    )

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with (
        patch(_GET_PREFS, return_value=AsyncMock()),
        patch(_UPDATE_PROFILE, new=AsyncMock(side_effect=RuntimeError("disk full"))),
    ):
        await menu.set_model(chat_id=123, message_thread_id=None, model_id="gpt-6-luna")
    assert (
        mock_api.send_message.await_args.kwargs["text"]
        == "Could not save settings. Please try again."
    )


@pytest.mark.parametrize(
    ("model_id", "offers_none"),
    [
        ("gpt-6-luna", True),
        ("gpt-6.1-terra", True),
        ("gpt-6.1-sol", False),
        ("gpt-6-astra", False),
    ],
)
async def test_thinking_menu_offers_none_only_where_the_model_accepts_it(
    menu: SettingsMenu, model_id: str, offers_none: bool
) -> None:
    _, markup = await menu._build_thinking_menu(InferenceProfile(model=model_id))
    values = _callback_values(markup)
    assert ("s:r:none" in values) is offers_none
    assert "s:r:max" in values
    assert values[-1] == "s:b"


@pytest.mark.parametrize(
    ("model_id", "effort"), [("gpt-6.1-sol", "none"), ("gpt-6-astra", "none")]
)
async def test_stale_effort_is_refused_for_the_selected_model(
    menu: SettingsMenu,
    mock_api: MagicMock,
    load_profile: AsyncMock,
    model_id: str,
    effort: str,
) -> None:
    load_profile.return_value = InferenceProfile(model=model_id)
    with (
        patch(_GET_PREFS, return_value=AsyncMock()),
        patch(_UPDATE_PROFILE, new=AsyncMock()) as update,
    ):
        await menu.handle_callback(_query(f"s:r:{effort}"))
    update.assert_not_awaited()
    assert (
        "not available for this model"
        in mock_api.edit_message_text.await_args.kwargs["text"]
    )


async def test_offered_effort_is_saved_for_the_selected_model(
    menu: SettingsMenu, load_profile: AsyncMock
) -> None:
    profile = InferenceProfile(model="gpt-6.1-sol")
    load_profile.return_value = profile
    storage = AsyncMock()
    with (
        patch(_GET_PREFS, return_value=storage),
        patch(_UPDATE_PROFILE, new=AsyncMock()) as update,
    ):
        await menu.handle_callback(_query("s:r:low"))
    update.assert_awaited_once_with(
        storage,
        "123",
        {"reasoning": ReasoningConfig(effort=ReasoningEffort.LOW)},
        base_profile=profile,
    )


async def test_catalog_selection_allows_identity_without_keys(
    menu: SettingsMenu, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_IDENTITY_PROVIDER_ID", "provider-test")
    monkeypatch.setenv("OPENAI_SERVICE_ACCOUNT_ID", "user-test")
    assert await menu._prepare_openai_selection(123, "gpt-6-luna", {}) == (None, None)
