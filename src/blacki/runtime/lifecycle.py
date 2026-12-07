"""Agent lifecycle logging callbacks."""

from __future__ import annotations

import logging
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import ToolContext
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from blacki.models.costs import _attach_cost_metadata, _begin_cost_capture

# Part fields that carry provider reasoning state rather than readable text.
_REDACTED_PART_FIELDS = ("part_metadata", "thought_signature")
_COST_LOG_KEYS = (
    "cost_usd",
    "upstream_cost_usd",
    "estimated_cost_usd",
    "cost_kind",
)


def begin_cost_capture(
    *,
    user_id: str | None,
    session_id: str | None,
    invocation_id: str | None,
) -> None:
    """Start the cost capture associated with one ADK model callback."""
    _begin_cost_capture(
        user_id=user_id, session_id=session_id, invocation_id=invocation_id
    )


def attach_cost_metadata(response: LlmResponse) -> dict[str, Any] | None:
    """Attach the captured cost to the current ADK response event."""
    return _attach_cost_metadata(response)


def _content_for_log(content: types.Content) -> dict[str, Any]:
    """Dump ``content`` for a debug log without encrypted reasoning."""
    data: dict[str, Any] = content.model_dump(exclude_none=True, mode="json")
    for part in data.get("parts", []):
        for field in _REDACTED_PART_FIELDS:
            part.pop(field, None)
    return data


class LoggingCallbacks:
    """Provides non-intrusive logging callbacks for ADK agent lifecycle events."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = (
            logger if logger is not None else logging.getLogger("blacki.callbacks")
        )

    def _log_context(self, context: CallbackContext | ToolContext) -> None:
        self.logger.debug(f"State keys: {context.state.to_dict().keys()}")
        if user_content := context.user_content:
            self.logger.debug(f"User Content: {_content_for_log(user_content)}")

    def _log_agent_event(self, label: str, callback_context: CallbackContext) -> None:
        self.logger.info(
            f"*** {label} agent '{callback_context.agent_name}' "
            f"with invocation_id '{callback_context.invocation_id}' ***"
        )
        self._log_context(callback_context)

    def _log_tool_event(
        self,
        phase: str,
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
    ) -> None:
        self.logger.info(
            f"*** {phase} invoking tool '{tool.name}' in agent "
            f"'{tool_context.agent_name}' with invocation_id "
            f"'{tool_context.invocation_id}' ***"
        )
        self._log_context(tool_context)
        actions_data = tool_context.actions.model_dump(exclude_none=True, mode="json")
        self.logger.debug(f"EventActions: {actions_data}")
        self.logger.debug(f"args: {args}")

    def before_agent(self, callback_context: CallbackContext) -> None:
        """Callback executed before agent processing begins."""
        self._log_agent_event("Starting", callback_context)

    def after_agent(self, callback_context: CallbackContext) -> None:
        """Callback executed after agent processing completes."""
        self._log_agent_event("Leaving", callback_context)

    def before_model(
        self, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> None:
        """Callback executed before LLM model invocation."""
        self.logger.info(
            f"*** Before LLM call for agent '{callback_context.agent_name}' "
            f"with invocation_id '{callback_context.invocation_id}' ***"
        )
        session = getattr(callback_context, "session", None)
        begin_cost_capture(
            user_id=getattr(callback_context, "user_id", None),
            session_id=getattr(session, "id", None),
            invocation_id=getattr(callback_context, "invocation_id", None),
        )
        self._log_context(callback_context)
        self.logger.debug(f"LLM request contains {len(llm_request.contents)} messages:")
        for i, content in enumerate(llm_request.contents, start=1):
            self.logger.debug(f"Content {i}: {_content_for_log(content)}")

    def after_model(
        self, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> None:
        """Callback executed after LLM model responds."""
        self.logger.info(
            f"*** After LLM call for agent '{callback_context.agent_name}' "
            f"with invocation_id '{callback_context.invocation_id}' ***"
        )
        self._log_context(callback_context)
        if llm_content := llm_response.content:
            self.logger.debug(f"LLM response: {_content_for_log(llm_content)}")
        if cost_observation := attach_cost_metadata(llm_response):
            self.logger.debug(
                "LLM cost captured: %s",
                {
                    k: cost_observation[k]
                    for k in _COST_LOG_KEYS
                    if k in cost_observation
                },
            )

    def before_tool(
        self, tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
    ) -> None:
        """Callback executed before tool invocation."""
        self._log_tool_event("Before", tool, args, tool_context)

    def after_tool(
        self,
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: ToolContext,
        tool_response: dict[str, Any],
    ) -> None:
        """Callback executed after tool invocation completes."""
        self._log_tool_event("After", tool, args, tool_context)
        self.logger.debug(f"Tool response: {tool_response}")
