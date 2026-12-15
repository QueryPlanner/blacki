"""Inline-keyboard settings UI for choosing model and reasoning effort."""

from __future__ import annotations

import contextlib
import logging
import os
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING

from blacki.core.exceptions import ProviderError
from blacki.core.openai_identity import openai_configured
from blacki.core.storage.preferences import (
    PreferenceConflictError,
    get_preferences_storage,
)
from blacki.models.capabilities import CatalogCapabilitiesResolver, ModelCapabilities
from blacki.models.catalog import get_model, normalize_model_id
from blacki.models.inference import (
    InferenceProfile,
    ReasoningConfig,
    ReasoningEffort,
    update_inference_profile,
)

from .api import TelegramApiClient
from .formatting import format_for_telegram
from .types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, ParseMode

if TYPE_CHECKING:
    from blacki.models.openai.responses import OpenAIResponsesLlm

logger = logging.getLogger(__name__)

_MODEL_USAGE = "Use /model <model-id> or /model default."
_OPENAI_NOT_CONFIGURED = (
    "OpenAI is not configured. Configure workload identity or OPENAI_API_KEY."
)
_OPENAI_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")

_SETTINGS_MODEL_PREFIX = "s:m:"
_SETTINGS_REASONING_PREFIX = "s:r:"
_SETTINGS_THINKING = "s:t"
_SETTINGS_BACK = "s:b"
_SETTINGS_RESET = "s:x"
_INHERIT_REASONING = "inherit"
_REASONING_LABELS = {
    "inherit": "Default",
    "none": "Off",
    "minimal": "Minimal",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "XHigh",
    "max": "Max",
}
_EXACT_CALLBACKS = {
    _SETTINGS_THINKING: "thinking",
    _SETTINGS_BACK: "back",
    _SETTINGS_RESET: "reset",
}
_PREFIX_CALLBACKS = (
    ("mod:", "model"),
    (_SETTINGS_MODEL_PREFIX, "model"),
    (_SETTINGS_REASONING_PREFIX, "reasoning"),
)

ProfileLoader = Callable[[int | str], Awaitable[InferenceProfile]]


def _back_button_row() -> list[InlineKeyboardButton]:
    return [
        InlineKeyboardButton(text="⬅️ Back to settings", callback_data=_SETTINGS_BACK)
    ]


class SettingsMenu:
    """Inline-keyboard settings UI for choosing model and reasoning effort."""

    def __init__(
        self,
        api_provider: Callable[[], TelegramApiClient],
        load_profile: ProfileLoader,
        openai_model: Callable[[], OpenAIResponsesLlm | None],
    ) -> None:
        self._api_provider = api_provider
        self._load_profile = load_profile
        self._openai_model = openai_model
        self._capabilities_resolver: CatalogCapabilitiesResolver | None = None

    @property
    def _api(self) -> TelegramApiClient:
        return self._api_provider()

    async def aclose(self) -> None:
        """Release the cached model-capabilities resolver, if any."""
        if self._capabilities_resolver is not None:
            with contextlib.suppress(Exception):
                await self._capabilities_resolver.aclose()
            self._capabilities_resolver = None

    async def send_model_menu(
        self, chat_id: int, message_thread_id: int | None
    ) -> None:
        """Send the compact model-and-thinking settings panel."""
        text, markup = self._build_model_menu(await self._load_profile(chat_id))
        await self._send_menu(
            chat_id, message_thread_id, text, markup, "Failed to send model menu"
        )

    async def send_thinking_menu(
        self, chat_id: int, message_thread_id: int | None
    ) -> None:
        """Send the reasoning-effort menu for the effective model."""
        text, markup = await self._build_thinking_menu(
            await self._load_profile(chat_id)
        )
        await self._send_menu(
            chat_id, message_thread_id, text, markup, "Failed to send thinking menu"
        )

    async def _send_menu(
        self,
        chat_id: int,
        message_thread_id: int | None,
        text: str,
        reply_markup: InlineKeyboardMarkup,
        failure_log: str,
    ) -> None:
        try:
            await self._api.send_message(
                chat_id=chat_id,
                text=text,
                parse_mode=ParseMode.MARKDOWN_V2,
                message_thread_id=message_thread_id,
                reply_markup=reply_markup,
            )
        except Exception:
            logger.exception(failure_log)

    async def set_model(
        self, chat_id: int, message_thread_id: int | None, model_id: str
    ) -> None:
        """Save an OpenAI model for subsequent turns in this chat."""
        selected = (
            None if model_id.lower() == "default" else normalize_model_id(model_id)
        )
        updates: dict[str, str | None] = {"model": selected, "reasoning": None}
        base_profile: InferenceProfile | None = None
        if selected is not None:
            error, base_profile = await self._prepare_openai_selection(
                chat_id, selected, updates
            )
            if error is not None:
                await self._send_model_result(chat_id, message_thread_id, error)
                return

        try:
            await update_inference_profile(
                get_preferences_storage(),
                str(chat_id),
                updates,
                base_profile=base_profile,
            )
        except PreferenceConflictError:
            text = (
                "The chat model changed during the check. Send /model again to retry."
            )
        except Exception:
            logger.exception("Failed to save Telegram model selection")
            text = "Could not save settings. Please try again."
        else:
            display = self._model_display_name(
                self._effective_model(InferenceProfile(model=selected))
            )
            text = (
                f"Model saved for the next turn: {display}\n"
                "Conversation history is preserved. Thinking uses the default setting."
            )
        await self._send_model_result(chat_id, message_thread_id, text)

    async def _prepare_openai_selection(
        self, chat_id: int, selected: str, updates: dict[str, str | None]
    ) -> tuple[str | None, InferenceProfile | None]:
        if not _OPENAI_MODEL_ID.fullmatch(selected):
            return f"Enter an OpenAI model ID. {_MODEL_USAGE}", None
        if not openai_configured():
            return _OPENAI_NOT_CONFIGURED, None
        adapter = self._openai_model()
        if adapter is None:
            return (
                "This bot uses a different provider. Configure an OpenAI "
                "deployment model to select OpenAI models in chat.",
                None,
            )
        if get_model(selected) is not None:
            return None, None
        base_profile = await self._load_profile(chat_id)
        try:
            await adapter.verify_chat_model(selected)
        except ProviderError as exc:
            if exc.status in {400, 403, 404, 422}:
                return (
                    f"OpenAI could not use {selected} for chat. Check the "
                    "model ID, API access, and Responses API support.",
                    None,
                )
            return (
                f"Blacki could not verify {selected} with OpenAI. "
                "Check model access or try again.",
                None,
            )
        updates["verified_openai_model"] = selected
        return None, base_profile

    async def _send_model_result(
        self, chat_id: int, message_thread_id: int | None, text: str
    ) -> None:
        try:
            await self._api.send_message(
                chat_id=chat_id, text=text, message_thread_id=message_thread_id
            )
        except Exception:
            logger.exception("Failed to send model selection result")

    @staticmethod
    def _chunk_buttons(
        buttons: Sequence[InlineKeyboardButton], per_row: int = 2
    ) -> list[list[InlineKeyboardButton]]:
        return [list(buttons[i : i + per_row]) for i in range(0, len(buttons), per_row)]

    def _build_model_menu(
        self, profile: InferenceProfile
    ) -> tuple[str, InlineKeyboardMarkup]:
        current_display_name = self._model_display_name(self._effective_model(profile))
        current_thinking = self._reasoning_display(profile)
        buttons = [
            [
                InlineKeyboardButton(
                    text=f"🧠 Thinking: {current_thinking}",
                    callback_data=_SETTINGS_THINKING,
                )
            ],
            [
                InlineKeyboardButton(
                    text="↩️ Reset settings", callback_data=_SETTINGS_RESET
                )
            ],
        ]
        text = format_for_telegram(
            "⚙️ **Inference settings**\n\n"
            f"Model: **{current_display_name}**\n"
            f"Thinking: **{current_thinking}**\n\n"
            f"{_MODEL_USAGE}\n"
            "Changes apply to the next turn."
        )
        return text, InlineKeyboardMarkup(inline_keyboard=buttons)

    async def _build_thinking_menu(
        self, profile: InferenceProfile
    ) -> tuple[str, InlineKeyboardMarkup]:
        effective_model = self._effective_model(profile)
        capability = await self._resolve_capabilities(effective_model)
        current = self._reasoning_display(profile)

        reasoning_buttons = [
            InlineKeyboardButton(
                text=f"{label}{' ✓' if label == current else ''}",
                callback_data=f"{_SETTINGS_REASONING_PREFIX}{value}",
            )
            for value, label in self._reasoning_options(capability)
        ]
        buttons = [*self._chunk_buttons(reasoning_buttons), _back_button_row()]

        if capability is None or capability.reasoning is None:
            note = (
                "Thinking controls are not published for this model. "
                "Only the provider default is available."
            )
        elif not capability.reasoning.supports_effort:
            note = "This model does not expose effort controls."
        else:
            note = "Only options supported by the selected model are shown."

        text = format_for_telegram(
            f"🧠 **Thinking for {self._model_display_name(effective_model)}**\n\n"
            f"Current: **{current}**\n"
            f"{note}"
        )
        return text, InlineKeyboardMarkup(inline_keyboard=buttons)

    async def handle_callback(self, query: CallbackQuery) -> None:
        """Handle a settings callback query (model, thinking, back, or reset)."""
        action, value = self._parse_settings_callback(query.data or "")
        if action is None:
            await self._api.answer_callback_query(query.id, text="Unknown action")
            return
        if action == "model" and value != "m_default":
            await self._api.answer_callback_query(
                query.id, text="Model preset expired. Use /model <model-id>."
            )
            return
        if action == "reasoning" and value not in _REASONING_LABELS:
            await self._api.answer_callback_query(
                query.id, text="Unknown thinking option"
            )
            return
        if query.message is None:
            await self._api.answer_callback_query(query.id, text="Settings expired")
            return

        chat_id = query.message.chat.id
        await self._api.answer_callback_query(query.id, text="Updating settings…")

        try:
            storage = get_preferences_storage()
            if action == "reasoning":
                profile = await self._load_profile(chat_id)
                capability = await self._resolve_capabilities(
                    self._effective_model(profile)
                )
                supported = {opt for opt, _ in self._reasoning_options(capability)}
                if value not in supported:
                    await self._edit_error(
                        query,
                        chat_id,
                        "That thinking option is not available for this model.",
                    )
                    return
                await update_inference_profile(
                    storage,
                    str(chat_id),
                    {"reasoning": self._reasoning_config(value)},
                    base_profile=profile,
                )
                await self._edit_model_menu(query, chat_id)
            elif action in {"reset", "model"}:
                await update_inference_profile(
                    storage, str(chat_id), {"model": None, "reasoning": None}
                )
                await self._edit_model_menu(query, chat_id)
            elif action == "thinking":
                text, markup = await self._build_thinking_menu(
                    await self._load_profile(chat_id)
                )
                await self._edit_markdown(
                    chat_id, query.message.message_id, text, markup
                )
            else:
                await self._edit_model_menu(query, chat_id)
        except Exception:
            logger.exception("Failed to update Telegram inference settings")
            await self._edit_error(
                query, chat_id, "Could not save settings. Please try again."
            )

    @staticmethod
    def _parse_settings_callback(data: str) -> tuple[str | None, str | None]:
        for prefix, action in _PREFIX_CALLBACKS:
            if data.startswith(prefix):
                return action, data.removeprefix(prefix)
        return _EXACT_CALLBACKS.get(data), None

    async def _edit_markdown(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        reply_markup: InlineKeyboardMarkup,
    ) -> None:
        await self._api.edit_message_text(
            chat_id=chat_id,
            message_id=message_id,
            text=text,
            parse_mode=ParseMode.MARKDOWN_V2,
            reply_markup=reply_markup,
        )

    async def _edit_model_menu(self, query: CallbackQuery, chat_id: int) -> None:
        if query.message is None:
            return
        text, markup = self._build_model_menu(await self._load_profile(chat_id))
        await self._edit_markdown(chat_id, query.message.message_id, text, markup)

    async def _edit_error(
        self, query: CallbackQuery, chat_id: int, message: str
    ) -> None:
        if query.message is None:
            return
        try:
            await self._edit_markdown(
                chat_id,
                query.message.message_id,
                format_for_telegram(f"⚠️ {message}"),
                InlineKeyboardMarkup(inline_keyboard=[_back_button_row()]),
            )
        except Exception:
            logger.exception("Failed to render Telegram settings error")

    async def _resolve_capabilities(
        self, model_id: str | None
    ) -> ModelCapabilities | None:
        if not model_id or model_id == "default":
            return None
        try:
            if self._capabilities_resolver is None:
                self._capabilities_resolver = CatalogCapabilitiesResolver()
            return await self._capabilities_resolver.resolve(model_id)
        except Exception:
            logger.exception("Failed to resolve model capabilities for %s", model_id)
            return None

    @staticmethod
    def _effective_model(profile: InferenceProfile) -> str:
        return profile.model or os.getenv("ROOT_AGENT_MODEL") or "default"

    @staticmethod
    def _model_display_name(model_id: str) -> str:
        if model_id == "default":
            return "System Default"
        entry = get_model(model_id)
        return entry.display_name if entry is not None else normalize_model_id(model_id)

    @staticmethod
    def _effort_value(value: object) -> str | None:
        raw = getattr(value, "value", value)
        return raw.strip().lower() if isinstance(raw, str) and raw.strip() else None

    def _reasoning_display(self, profile: InferenceProfile) -> str:
        value = (
            None
            if profile.reasoning is None
            else self._effort_value(profile.reasoning.effort)
        )
        if value is None:
            return _REASONING_LABELS[_INHERIT_REASONING]
        return _REASONING_LABELS.get(value, value.title())

    def _reasoning_options(
        self, capability: ModelCapabilities | None
    ) -> list[tuple[str, str]]:
        options: list[tuple[str, str]] = [
            (_INHERIT_REASONING, _REASONING_LABELS[_INHERIT_REASONING])
        ]
        reasoning = getattr(capability, "reasoning", None)
        if reasoning is None or not reasoning.supports_effort:
            return options

        supported = (
            tuple(_REASONING_LABELS)
            if reasoning.supported_efforts is None
            else reasoning.supported_efforts
        )
        for effort in supported:
            value = self._effort_value(effort)
            if (
                value is None
                or value == _INHERIT_REASONING
                or (value == "none" and reasoning.mandatory)
            ):
                continue
            options.append((value, _REASONING_LABELS.get(value, value.title())))
        return options

    @staticmethod
    def _reasoning_config(value: str) -> ReasoningConfig | None:
        if value == _INHERIT_REASONING:
            return None
        try:
            return ReasoningConfig(effort=ReasoningEffort(value))
        except ValueError:
            return None
