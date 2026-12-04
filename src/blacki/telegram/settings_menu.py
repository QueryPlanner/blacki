"""Inline-keyboard settings UI for choosing model and reasoning effort."""

from __future__ import annotations

import contextlib
import logging
import os
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING

from blacki.models.capabilities import (
    CatalogCapabilitiesResolver,
    ModelCapabilities,
)
from blacki.models.catalog import get_model, normalize_model_id
from blacki.models.inference import (
    InferenceProfile,
    ReasoningConfig,
    ReasoningEffort,
    update_inference_profile,
)
from blacki.utils.exceptions import ProviderError
from blacki.utils.preferences import PreferenceConflictError, get_preferences_storage

from .api import TelegramApiClient
from .formatting import format_for_telegram
from .types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, ParseMode

if TYPE_CHECKING:
    from blacki.models.openai_responses import OpenAIResponsesLlm

logger = logging.getLogger(__name__)

_MODEL_USAGE = "Use /model <model-id> or /model default."
_OPENAI_NOT_CONFIGURED = (
    "OpenAI is not configured. Set OPENAI_API_KEY before selecting an OpenAI model."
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

ProfileLoader = Callable[[int | str], Awaitable[InferenceProfile]]


class SettingsMenu:
    """Inline-keyboard settings UI for choosing model and reasoning effort.

    Owns no Telegram transport or session state of its own: it renders and
    reacts to the `/model` and `/thinking` settings panels via an API client
    obtained from ``api_provider`` and a chat's inference profile obtained
    from ``load_profile``.
    """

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
        profile = await self._load_profile(chat_id)
        text, reply_markup = self._build_model_menu(profile)
        await self._send_menu(
            chat_id, message_thread_id, text, reply_markup, "Failed to send model menu"
        )

    async def send_thinking_menu(
        self, chat_id: int, message_thread_id: int | None
    ) -> None:
        """Send the reasoning-effort menu for the effective model."""
        profile = await self._load_profile(chat_id)
        text, reply_markup = await self._build_thinking_menu(profile)
        await self._send_menu(
            chat_id,
            message_thread_id,
            text,
            reply_markup,
            "Failed to send thinking menu",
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
            if not _OPENAI_MODEL_ID.fullmatch(selected):
                await self._send_model_result(
                    chat_id,
                    message_thread_id,
                    f"Enter an OpenAI model ID. {_MODEL_USAGE}",
                )
                return
            if not os.getenv("OPENAI_API_KEY", "").strip():
                await self._send_model_result(
                    chat_id, message_thread_id, _OPENAI_NOT_CONFIGURED
                )
                return
            adapter = self._openai_model()
            if adapter is None:
                await self._send_model_result(
                    chat_id,
                    message_thread_id,
                    "This bot uses a different provider. Configure an OpenAI "
                    "deployment model to select OpenAI models in chat.",
                )
                return
            if get_model(selected) is None:
                base_profile = await self._load_profile(chat_id)
                try:
                    await adapter.verify_chat_model(selected)
                except ProviderError as exc:
                    if exc.status in {400, 403, 404, 422}:
                        text = (
                            f"OpenAI could not use {selected} for chat. Check the "
                            "model ID, API access, and Responses API support."
                        )
                    else:
                        text = (
                            f"Blacki could not verify {selected} with OpenAI. "
                            "Check the API key or try again."
                        )
                    await self._send_model_result(chat_id, message_thread_id, text)
                    return
                updates["verified_openai_model"] = selected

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
            effective = self._effective_model(InferenceProfile(model=selected))
            display_name = self._model_display_name(effective)
            text = (
                f"Model saved for the next turn: {display_name}\n"
                "Conversation history is preserved. Thinking uses the default setting."
            )
        await self._send_model_result(chat_id, message_thread_id, text)

    async def _send_model_result(
        self, chat_id: int, message_thread_id: int | None, text: str
    ) -> None:
        """Report command results without confusing delivery and save failures."""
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
        """Group flat buttons into keyboard rows of a fixed width."""
        return [list(buttons[i : i + per_row]) for i in range(0, len(buttons), per_row)]

    def _build_model_menu(
        self, profile: InferenceProfile
    ) -> tuple[str, InlineKeyboardMarkup]:
        """Build the model menu without performing network I/O."""
        effective_model = self._effective_model(profile)
        current_display_name = self._model_display_name(effective_model)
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
        """Build a capability-aware reasoning menu."""
        effective_model = self._effective_model(profile)
        capability = await self._resolve_capabilities(effective_model)
        options = self._reasoning_options(capability)
        current = self._reasoning_display(profile)

        reasoning_buttons = [
            InlineKeyboardButton(
                text=f"{label}{' ✓' if label == current else ''}",
                callback_data=f"{_SETTINGS_REASONING_PREFIX}{value}",
            )
            for value, label in options
        ]
        buttons = self._chunk_buttons(reasoning_buttons)
        buttons.append(
            [
                InlineKeyboardButton(
                    text="⬅️ Back to settings", callback_data=_SETTINGS_BACK
                )
            ]
        )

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
        data = query.data or ""
        action, value = self._parse_settings_callback(data)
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
                supported = {
                    option for option, _ in self._reasoning_options(capability)
                }
                if value not in supported:
                    await self._edit_error(
                        query,
                        chat_id,
                        "That thinking option is not available for this model.",
                    )
                    return
                reasoning = self._reasoning_config(value)
                await update_inference_profile(
                    storage,
                    str(chat_id),
                    {"reasoning": reasoning},
                    base_profile=profile,
                )
                await self._edit_model_menu(query, chat_id)
                return

            if action in {"reset", "model"}:
                await update_inference_profile(
                    storage,
                    str(chat_id),
                    {"model": None, "reasoning": None},
                )
                await self._edit_model_menu(query, chat_id)
                return

            if action == "thinking":
                profile = await self._load_profile(chat_id)
                text, markup = await self._build_thinking_menu(profile)
                await self._api.edit_message_text(
                    chat_id=chat_id,
                    message_id=query.message.message_id,
                    text=text,
                    parse_mode=ParseMode.MARKDOWN_V2,
                    reply_markup=markup,
                )
                return

            # All other parsed actions return above, so the only remaining
            # valid action is Back.
            await self._edit_model_menu(query, chat_id)
        except Exception:
            logger.exception("Failed to update Telegram inference settings")
            await self._edit_error(
                query, chat_id, "Could not save settings. Please try again."
            )

    @staticmethod
    def _parse_settings_callback(data: str) -> tuple[str | None, str | None]:
        """Parse current and legacy callback payloads."""
        if data.startswith("mod:"):
            return "model", data.removeprefix("mod:")
        if data.startswith(_SETTINGS_MODEL_PREFIX):
            return "model", data.removeprefix(_SETTINGS_MODEL_PREFIX)
        if data.startswith(_SETTINGS_REASONING_PREFIX):
            return "reasoning", data.removeprefix(_SETTINGS_REASONING_PREFIX)
        if data == _SETTINGS_THINKING:
            return "thinking", None
        if data == _SETTINGS_BACK:
            return "back", None
        if data == _SETTINGS_RESET:
            return "reset", None
        return None, None

    async def _edit_model_menu(self, query: CallbackQuery, chat_id: int) -> None:
        """Render the settings panel into an existing callback message."""
        if query.message is None:
            return
        profile = await self._load_profile(chat_id)
        text, markup = self._build_model_menu(profile)
        await self._api.edit_message_text(
            chat_id=chat_id,
            message_id=query.message.message_id,
            text=text,
            parse_mode=ParseMode.MARKDOWN_V2,
            reply_markup=markup,
        )

    async def _edit_error(
        self, query: CallbackQuery, chat_id: int, message: str
    ) -> None:
        """Show a recoverable settings error while retaining a back action."""
        if query.message is None:
            return
        try:
            await self._api.edit_message_text(
                chat_id=chat_id,
                message_id=query.message.message_id,
                text=format_for_telegram(f"⚠️ {message}"),
                parse_mode=ParseMode.MARKDOWN_V2,
                reply_markup=InlineKeyboardMarkup(
                    inline_keyboard=[
                        [
                            InlineKeyboardButton(
                                text="⬅️ Back to settings", callback_data=_SETTINGS_BACK
                            )
                        ]
                    ]
                ),
            )
        except Exception:
            logger.exception("Failed to render Telegram settings error")

    async def _resolve_capabilities(
        self, model_id: str | None
    ) -> ModelCapabilities | None:
        """Resolve reasoning efforts from the OpenAI model catalog."""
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
        """Resolve the profile model, then the process-wide model setting."""
        return profile.model or os.getenv("ROOT_AGENT_MODEL") or "default"

    @staticmethod
    def _model_display_name(model_id: str) -> str:
        """Show a catalog model's display name, or its plain id when unknown."""
        if model_id == "default":
            return "System Default"
        entry = get_model(model_id)
        if entry is not None:
            return entry.display_name
        return normalize_model_id(model_id)

    @staticmethod
    def _effort_value(value: object) -> str | None:
        """Normalize enum or string effort values for Telegram labels."""
        raw = getattr(value, "value", value)
        return raw.strip().lower() if isinstance(raw, str) and raw.strip() else None

    def _reasoning_display(self, profile: InferenceProfile) -> str:
        """Render the profile's current reasoning setting."""
        reasoning = profile.reasoning
        value = None if reasoning is None else self._effort_value(reasoning.effort)
        if value is None:
            return _REASONING_LABELS[_INHERIT_REASONING]
        return _REASONING_LABELS.get(value, value.title())

    def _reasoning_options(
        self, capability: ModelCapabilities | None
    ) -> list[tuple[str, str]]:
        """Return default plus only the effort values the model supports."""
        options: list[tuple[str, str]] = [
            (_INHERIT_REASONING, _REASONING_LABELS[_INHERIT_REASONING])
        ]
        reasoning = getattr(capability, "reasoning", None)
        if reasoning is None or not reasoning.supports_effort:
            return options

        supported = reasoning.supported_efforts
        if supported is None:
            supported = tuple(_REASONING_LABELS)
        for effort in supported:
            value = self._effort_value(effort)
            if value is None or value == _INHERIT_REASONING:
                continue
            if value == "none" and reasoning.mandatory:
                continue
            label = _REASONING_LABELS.get(value, value.title())
            options.append((value, label))
        return options

    @staticmethod
    def _reasoning_config(value: str) -> ReasoningConfig | None:
        """Convert a Telegram value into the typed profile update."""
        if value == _INHERIT_REASONING:
            return None
        try:
            effort = ReasoningEffort(value)
        except ValueError:
            return None
        return ReasoningConfig(effort=effort)
