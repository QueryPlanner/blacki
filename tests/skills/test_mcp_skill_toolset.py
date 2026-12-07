"""Tests for MCP Skill Toolset."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest
from google.adk.skills.models import Frontmatter, Resources, Skill
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.tools.tool_context import ToolContext

from blacki.runtime.skills import (
    SKILL_STATE_PREFIX,
    McpSkillToolset,
    _LoadSkillResourceTool,
    _LoadSkillTool,
    load_skill_from_dir,
)


def _skill(
    name: str = "test_skill",
    *,
    description: str = "A test skill",
    instructions: str = "# Test Skill\n\nBody.",
    resources: Resources | None = None,
) -> Skill:
    return Skill(
        frontmatter=Frontmatter(name=name, description=description),
        instructions=instructions,
        resources=resources or Resources(),
    )


def _mcp_toolset(*tool_names: str, fail: bool = False) -> Any:
    mock_ts = create_autospec(McpToolset, spec_set=True, instance=True)
    tools = [MagicMock(spec=BaseTool, name=n) for n in tool_names]
    for t, n in zip(tools, tool_names, strict=True):
        t.name = n
    mock_ts.get_tools = AsyncMock(return_value=tools)
    mock_ts.get_tools_with_prefix = (
        AsyncMock(side_effect=RuntimeError("MCP failed"))
        if fail
        else AsyncMock(return_value=tools)
    )
    mock_ts.close = AsyncMock()
    return mock_ts


@pytest.fixture
def mock_tool_context() -> ToolContext:
    ctx = create_autospec(ToolContext, spec_set=True, instance=True)
    ctx.state = {}
    return ctx  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("dirname", "content", "expected_name", "expected_meta"),
    [
        (
            "test_skill",
            "---\nname: test_skill\ndescription: Desc\nversion: 1.0.0\n---\n\n# Body\n",
            "test_skill",
            {"version": "1.0.0"},
        ),
        (
            "my_custom_skill",
            "---\ndescription: No name\n---\n\n# Body\n",
            "my_custom_skill",
            {},
        ),
        (
            "list_skill",
            "---\nname: list_skill\ndescription: D\n"
            "tags:\n  - tag1\n  - tag2\n---\n# B",
            "list_skill",
            {"tags": "tag1, tag2"},
        ),
        (
            "numeric_skill",
            "---\nname: numeric_skill\ndescription: D\n"
            "count: 42\npi: 3.14\nenabled: true\n---\n# B",
            "numeric_skill",
            {"count": "42", "pi": "3.14", "enabled": "True"},
        ),
        (
            "non_primitive",
            "---\nname: np\ndescription: D\nnested:\n  k: v\n---\n# B",
            "np",
            {},
        ),
    ],
)
def test_load_skill_from_dir_valid(
    tmp_path: Path,
    dirname: str,
    content: str,
    expected_name: str,
    expected_meta: dict[str, str],
) -> None:
    d = tmp_path / dirname
    d.mkdir()
    (d / "SKILL.md").write_text(content)
    skill = load_skill_from_dir(d)
    assert skill is not None
    assert skill.frontmatter.name == expected_name
    assert skill.frontmatter.metadata == expected_meta


@pytest.mark.parametrize(
    "content",
    [
        None,
        "# No frontmatter here",
        "---\nonly one delimiter\n",
        "---\n---\n\n# Empty",
        "---\nname: [invalid\n---\n# Broken yaml",
    ],
)
def test_load_skill_from_dir_invalid_returns_none(
    tmp_path: Path, content: str | None
) -> None:
    d = tmp_path / "bad_skill"
    d.mkdir()
    if content is not None:
        (d / "SKILL.md").write_text(content)
    assert load_skill_from_dir(d) is None


async def test_load_skill_tool_declarations_execution_and_errors(
    mock_tool_context: ToolContext,
) -> None:
    toolset = McpSkillToolset(
        skills=[(_skill("test_skill"), _mcp_toolset()), (_skill("second_skill"), None)]
    )
    tool = _LoadSkillTool(toolset)
    decl = tool._get_declaration()
    assert tool.name == "load_skill" and "instructions" in tool.description.lower()
    assert decl is not None and decl.name == "load_skill"
    assert (
        decl.parameters_json_schema
        and "name" in decl.parameters_json_schema["properties"]
    )

    res = await tool.run_async(
        args={"name": "test_skill"}, tool_context=mock_tool_context
    )
    assert (
        res["skill_name"] == "test_skill"
        and "instructions" in res
        and "frontmatter" in res
    )
    assert mock_tool_context.state[f"{SKILL_STATE_PREFIX}test_skill"] is True

    res2 = await tool.run_async(
        args={"name": "second_skill"}, tool_context=mock_tool_context
    )
    assert res2["skill_name"] == "second_skill"

    for args, code in (
        ({}, "MISSING_SKILL_NAME"),
        ({"name": "unknown"}, "SKILL_NOT_FOUND"),
    ):
        err = await tool.run_async(args=args, tool_context=mock_tool_context)
        assert err["error_code"] == code and "test_skill" in err["available_skills"]


async def test_load_skill_resource_tool_all_paths(
    mock_tool_context: ToolContext,
) -> None:
    sk = _skill(
        resources=Resources(
            assets={"template.txt": "Hello, World!"},
            references={"guide.md": "# Guide\n\nBody."},
        )
    )
    tool = _LoadSkillResourceTool(McpSkillToolset(skills=[(sk, _mcp_toolset())]))
    decl = tool._get_declaration()
    assert tool.name == "load_skill_resource" and "resource" in tool.description.lower()
    assert decl is not None and decl.parameters_json_schema
    assert {"name", "path"} <= set(decl.parameters_json_schema["properties"])

    asset = await tool.run_async(
        args={"name": "test_skill", "path": "assets/template.txt"},
        tool_context=mock_tool_context,
    )
    assert asset == {
        "skill_name": "test_skill",
        "path": "assets/template.txt",
        "content": "Hello, World!",
    }
    ref = await tool.run_async(
        args={"name": "test_skill", "path": "references/guide.md"},
        tool_context=mock_tool_context,
    )
    assert ref["path"] == "references/guide.md" and "# Guide" in ref["content"]

    for args, code in (
        ({"path": "references/test.md"}, "MISSING_SKILL_NAME"),
        ({"name": "test_skill"}, "MISSING_RESOURCE_PATH"),
        ({"name": "unknown", "path": "references/test.md"}, "SKILL_NOT_FOUND"),
        ({"name": "test_skill", "path": "invalid/path.txt"}, "INVALID_RESOURCE_PATH"),
        ({"name": "test_skill", "path": "references/missing.md"}, "RESOURCE_NOT_FOUND"),
        ({"name": "test_skill", "path": "assets/missing.txt"}, "RESOURCE_NOT_FOUND"),
    ):
        err = await tool.run_async(args=args, tool_context=mock_tool_context)
        assert err["error_code"] == code


async def test_mcp_skill_toolset_activation_refresh_failure_prompt_and_close(
    mock_tool_context: ToolContext,
) -> None:
    mcp1 = _mcp_toolset("mcp_tool_1")
    mcp2 = _mcp_toolset("mcp_tool_2")
    toolset = McpSkillToolset(
        skills=[
            (_skill("test_skill"), mcp1),
            (_skill("second_skill"), mcp2),
            (_skill("pure"), None),
        ]
    )
    assert [s.name for s in toolset._list_skills()] == [
        "test_skill",
        "second_skill",
        "pure",
    ]
    assert toolset._get_skill("test_skill") is not None
    assert toolset._get_skill("unknown") is None

    # Base tools before activation
    assert [t.name for t in await toolset.get_tools()] == [
        "load_skill",
        "load_skill_resource",
    ]

    # Dynamic refresh within the same invocation after load_skill
    readonly = MagicMock(invocation_id="inv-1", state=mock_tool_context.state)
    initial = await toolset.get_tools_with_prefix(readonly)
    assert [t.name for t in initial] == ["load_skill", "load_skill_resource"]
    await initial[0].run_async(
        args={"name": "test_skill"}, tool_context=mock_tool_context
    )
    activated = await toolset.get_tools_with_prefix(readonly)
    assert "mcp_tool_1" in [t.name for t in activated]
    mcp1.get_tools_with_prefix.assert_awaited_once_with(readonly)

    # Multiple skills + pure skill activated
    readonly.state = {
        f"{SKILL_STATE_PREFIX}test_skill": True,
        f"{SKILL_STATE_PREFIX}second_skill": True,
        f"{SKILL_STATE_PREFIX}pure": True,
    }
    names = [t.name for t in await toolset.get_tools(readonly_context=readonly)]
    assert {"load_skill", "load_skill_resource", "mcp_tool_1", "mcp_tool_2"} == set(
        names
    )

    # MCP failure degrades gracefully
    failing = McpSkillToolset(skills=[(_skill("test_skill"), _mcp_toolset(fail=True))])
    fail_names = [t.name for t in await failing.get_tools(readonly_context=readonly)]
    assert fail_names == ["load_skill", "load_skill_resource"]

    # System prompt injection
    mock_req = MagicMock()
    await toolset.process_llm_request(
        tool_context=mock_tool_context, llm_request=mock_req
    )
    injected = mock_req.append_instructions.call_args[0][0][0]
    assert "test_skill" in injected and "load_skill" in injected

    # Close closes every non-None MCP toolset
    await toolset.close()
    mcp1.close.assert_awaited_once()
    mcp2.close.assert_awaited_once()
