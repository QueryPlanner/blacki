"""Pydantic models for Telegram Bot API types (Bot API 9.5+)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, Field


class ParseMode(str, Enum):
    MARKDOWN = "Markdown"
    MARKDOWN_V2 = "MarkdownV2"
    HTML = "HTML"


class ChatType(str, Enum):
    PRIVATE = "private"
    GROUP = "group"
    SUPERGROUP = "supergroup"
    CHANNEL = "channel"


class Chat(BaseModel):
    id: int
    type: ChatType
    title: str | None = None
    username: str | None = None
    first_name: str | None = None
    last_name: str | None = None


class User(BaseModel):
    id: int
    is_bot: bool = False
    first_name: str
    last_name: str | None = None
    username: str | None = None
    language_code: str | None = None


class Document(BaseModel):
    file_id: str
    file_unique_id: str
    file_name: str | None = None
    mime_type: str | None = None
    file_size: int | None = None


class PhotoSize(BaseModel):
    file_id: str
    file_unique_id: str
    width: int
    height: int
    file_size: int | None = None


class Audio(BaseModel):
    file_id: str
    file_unique_id: str
    duration: int
    performer: str | None = None
    title: str | None = None
    file_name: str | None = None
    mime_type: str | None = None
    file_size: int | None = None


class Video(BaseModel):
    file_id: str
    file_unique_id: str
    width: int
    height: int
    duration: int
    file_name: str | None = None
    mime_type: str | None = None
    file_size: int | None = None


class Voice(BaseModel):
    file_id: str
    file_unique_id: str
    duration: int
    mime_type: str | None = None
    file_size: int | None = None


class Message(BaseModel):
    message_id: int
    message_thread_id: int | None = None
    from_user: User | None = Field(None, alias="from")
    sender_chat: Chat | None = None
    date: datetime
    chat: Chat
    forward_origin: dict[str, Any] | None = None
    forward_sender_name: str | None = None
    forward_from: User | None = None
    forward_from_chat: Chat | None = None
    reply_to_message: Message | None = None
    text: str | None = None
    entities: list[MessageEntity] | None = None
    caption: str | None = None
    media_group_id: str | None = None
    document: Document | None = None
    photo: list[PhotoSize] | None = None
    audio: Audio | None = None
    video: Video | None = None
    voice: Voice | None = None

    model_config = {"populate_by_name": True}


class MessageEntity(BaseModel):
    type: str
    offset: int
    length: int
    url: str | None = None
    user: User | None = None
    language: str | None = None


class Update(BaseModel):
    update_id: int
    message: Message | None = None
    edited_message: Message | None = None
    channel_post: Message | None = None
    edited_channel_post: Message | None = None
    callback_query: CallbackQuery | None = None


class CallbackQuery(BaseModel):
    id: str
    from_user: User = Field(..., alias="from")
    message: Message | None = None
    chat_instance: str
    data: str | None = None

    model_config = {"populate_by_name": True}


class BotCommand(BaseModel):
    command: str = Field(..., max_length=32)
    description: str = Field(..., max_length=256)


class ResponseParameters(BaseModel):
    migrate_to_chat_id: int | None = None
    retry_after: int | None = None


class TelegramResponse(BaseModel):
    ok: bool
    result: Any = None
    error_code: int | None = None
    description: str | None = None
    parameters: ResponseParameters | None = None


class WebAppInfo(BaseModel):
    url: str


class InlineKeyboardButton(BaseModel):
    text: str
    url: str | None = None
    callback_data: str | None = Field(None, max_length=64)
    web_app: WebAppInfo | None = None


class InlineKeyboardMarkup(BaseModel):
    inline_keyboard: list[list[InlineKeyboardButton]]


class ReplyKeyboardMarkup(BaseModel):
    keyboard: list[list[KeyboardButton]]
    resize_keyboard: bool | None = None
    one_time_keyboard: bool | None = None


class KeyboardButton(BaseModel):
    text: str
    request_contact: bool | None = None
    request_location: bool | None = None


class ReplyKeyboardRemove(BaseModel):
    remove_keyboard: bool = True


class ForceReply(BaseModel):
    force_reply: bool = True
    selective: bool | None = None


ReplyMarkup = Annotated[
    InlineKeyboardMarkup | ReplyKeyboardMarkup | ReplyKeyboardRemove | ForceReply,
    Field(discriminator=None),
]
