"""MCP Skill Toolset with auto-activation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.features import FeatureName, override_feature_enabled
from google.adk.models.llm_request import LlmRequest
from google.adk.skills.models import Frontmatter, Resources, Skill
from google.adk.skills.prompt import format_skills_as_xml
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.tool_context import ToolContext
from google.genai import types

logger = logging.getLogger(__name__)

SKILL_STATE_PREFIX = "mcp_skill_activated_"
_RESERVED_FRONTMATTER_KEYS = frozenset(
    {"name", "description", "license", "compatibility", "allowed_tools"}
)

# Blacki's bundled skills use snake_case names. ADK 2.5 supports them behind
# an explicit compatibility flag while keeping kebab-case as its default.
override_feature_enabled(FeatureName.SNAKE_CASE_SKILL_NAME, True)


def load_skill_from_dir(skill_path: Path) -> Skill | None:
    """Load a Skill from a directory containing SKILL.md."""
    skill_md_path = skill_path / "SKILL.md"
    if not skill_md_path.exists():
        logger.warning("SKILL.md not found at %s", skill_md_path)
        return None

    try:
        content = skill_md_path.read_text(encoding="utf-8")
        if not content.startswith("---"):
            logger.warning("SKILL.md at %s missing frontmatter", skill_md_path)
            return None

        parts = content.split("---", 2)
        if len(parts) < 3:
            logger.warning(
                "SKILL.md at %s has invalid frontmatter format", skill_md_path
            )
            return None

        frontmatter_data = yaml.safe_load(parts[1].strip())
        if not frontmatter_data:
            logger.warning("SKILL.md at %s has empty frontmatter", skill_md_path)
            return None

        metadata: dict[str, str] = {}
        for k, v in frontmatter_data.items():
            if k in _RESERVED_FRONTMATTER_KEYS:
                continue
            if isinstance(v, list):
                metadata[k] = ", ".join(str(item) for item in v)
            elif isinstance(v, (str, int, float, bool)):
                metadata[k] = str(v)

        return Skill(
            frontmatter=Frontmatter(
                name=frontmatter_data.get("name", skill_path.name),
                description=frontmatter_data.get("description", ""),
                metadata=metadata,
            ),
            instructions=parts[2].strip(),
            resources=Resources(),
        )
    except Exception:
        logger.exception("Failed to load skill from %s", skill_path)
        return None


class _SkillToolBase(BaseTool):
    def __init__(self, toolset: McpSkillToolset, name: str, description: str) -> None:
        super().__init__(name=name, description=description)
        self._toolset = toolset

    def _resolve_skill(self, skill_name: Any) -> Skill | dict[str, Any]:
        available = list(self._toolset._skills.keys())
        if not skill_name:
            return {
                "error": "Skill name is required.",
                "available_skills": available,
                "error_code": "MISSING_SKILL_NAME",
            }
        skill = self._toolset._get_skill(skill_name)
        if not skill:
            return {
                "error": f"Skill '{skill_name}' not found.",
                "available_skills": available,
                "error_code": "SKILL_NOT_FOUND",
            }
        return skill


class _LoadSkillTool(_SkillToolBase):
    """Tool to load a skill's instructions."""

    def __init__(self, toolset: McpSkillToolset) -> None:
        super().__init__(
            toolset,
            name="load_skill",
            description="Loads the SKILL.md instructions for a given skill.",
        )

    def _get_declaration(self) -> types.FunctionDeclaration | None:
        available = list(self._toolset._skills.keys())
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": (
                            f"The name of the skill to load. Available: {available}"
                        ),
                    }
                },
                "required": ["name"],
            },
        )

    async def run_async(
        self, *, args: dict[str, Any], tool_context: ToolContext
    ) -> Any:
        skill_name = args.get("name")
        skill = self._resolve_skill(skill_name)
        if isinstance(skill, dict):
            return skill
        await self._toolset._activate_skill(skill.frontmatter.name, tool_context)
        return {
            "skill_name": skill_name,
            "instructions": skill.instructions,
            "frontmatter": skill.frontmatter.model_dump(),
        }


class _LoadSkillResourceTool(_SkillToolBase):
    """Tool to load resources (references or assets) from a skill."""

    def __init__(self, toolset: McpSkillToolset) -> None:
        super().__init__(
            toolset,
            name="load_skill_resource",
            description=(
                "Loads a resource file (from references/ or assets/) from within a"
                " skill."
            ),
        )

    def _get_declaration(self) -> types.FunctionDeclaration | None:
        available = list(self._toolset._skills.keys())
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": f"The name of the skill. Available: {available}",
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "The relative path to the resource (e.g.,"
                            " 'references/my_doc.md' or 'assets/template.txt')."
                        ),
                    },
                },
                "required": ["name", "path"],
            },
        )

    async def run_async(
        self, *, args: dict[str, Any], tool_context: ToolContext
    ) -> Any:
        skill_name = args.get("name")
        resource_path = args.get("path")
        if not skill_name:
            return self._resolve_skill(skill_name)
        if not resource_path:
            return {
                "error": "Resource path is required.",
                "error_code": "MISSING_RESOURCE_PATH",
            }
        skill = self._resolve_skill(skill_name)
        if isinstance(skill, dict):
            return skill

        if resource_path.startswith("references/"):
            content = skill.resources.get_reference(resource_path[len("references/") :])
        elif resource_path.startswith("assets/"):
            content = skill.resources.get_asset(resource_path[len("assets/") :])
        else:
            return {
                "error": "Path must start with 'references/' or 'assets/'.",
                "error_code": "INVALID_RESOURCE_PATH",
            }

        if content is None:
            return {
                "error": (
                    f"Resource '{resource_path}' not found in skill '{skill_name}'."
                ),
                "error_code": "RESOURCE_NOT_FOUND",
            }
        return {"skill_name": skill_name, "path": resource_path, "content": content}


class McpSkillToolset(BaseToolset):
    """A skill toolset with optional ADK toolsets activated on demand."""

    def __init__(
        self,
        *,
        skills: list[tuple[Skill, BaseToolset | None]],
        tool_name_prefix: str | None = None,
    ) -> None:
        super().__init__(tool_name_prefix=tool_name_prefix)
        # Skill activation can change the returned tools during one invocation.
        self._use_invocation_cache = False
        self._skills: dict[str, Skill] = {s.frontmatter.name: s for s, _ in skills}
        self._mcp_toolsets: dict[str, BaseToolset | None] = {
            s.frontmatter.name: ts for s, ts in skills
        }
        self._load_skill_tool = _LoadSkillTool(self)
        self._load_resource_tool = _LoadSkillResourceTool(self)

    def _get_skill(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def _list_skills(self) -> list[Frontmatter]:
        return [s.frontmatter for s in self._skills.values()]

    async def _activate_skill(self, name: str, tool_context: ToolContext) -> None:
        tool_context.state[f"{SKILL_STATE_PREFIX}{name}"] = True

    async def get_tools(
        self, readonly_context: ReadonlyContext | None = None
    ) -> list[BaseTool]:
        """Return skill tools plus MCP tools for any activated skills."""
        tools: list[BaseTool] = [self._load_skill_tool, self._load_resource_tool]
        for skill_name in self._skills:
            is_activated = readonly_context is not None and bool(
                readonly_context.state.get(f"{SKILL_STATE_PREFIX}{skill_name}")
            )
            mcp_toolset = self._mcp_toolsets.get(skill_name)
            if is_activated and mcp_toolset:
                try:
                    tools.extend(
                        await mcp_toolset.get_tools_with_prefix(readonly_context)
                    )
                except Exception:
                    logger.exception(
                        "Failed to get MCP tools for skill '%s'", skill_name
                    )
        return tools

    async def process_llm_request(
        self,
        *,
        tool_context: ToolContext,
        llm_request: LlmRequest,
    ) -> None:
        """Adds available skills to the system instruction."""
        skills_for_prompt: list[Frontmatter | Skill] = list(self._list_skills())
        skills_xml = format_skills_as_xml(skills_for_prompt)
        llm_request.append_instructions(
            [
                f"""
You can use specialized 'skills' to help you with complex tasks.
Each skill has a name and a description listed below:
{skills_xml}

Skills are folders of instructions and resources that extend your
capabilities for specialized tasks. Each skill folder contains:
- **SKILL.md** (required): Main instruction file with metadata and
  detailed markdown instructions.
- **references/** (Optional): Additional documentation or examples.
- **assets/** (Optional): Templates, scripts or other resources.

This is very important:

1. If a skill seems relevant to the current user query, you MUST call
   `load_skill(name="<SKILL_NAME>")` to read its full instructions
   before proceeding.
2. Once you have read the instructions, follow them exactly as
   documented before replying to the user.
3. Use `load_skill_resource(name="<SKILL_NAME>", path="...")` to view
   files within the skill's directory (e.g., `references/*`, `assets/*`).
"""
            ]
        )

    async def close(self) -> None:
        """Closes all MCP toolsets."""
        for mcp_toolset in self._mcp_toolsets.values():
            if mcp_toolset:
                await mcp_toolset.close()
