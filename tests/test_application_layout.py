"""Tests for package ownership, layer boundaries, and stable entrypoints."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "src"

TOP_LEVEL_PACKAGES = frozenset(
    {"core", "features", "models", "runtime", "skills", "surfaces"}
)
TOP_LEVEL_FILES = frozenset(
    {"__init__.py", "agent.py", "container.py", "py.typed", "server.py"}
)
CANONICAL_MODULES = (
    "blacki.core.config",
    "blacki.core.crypto",
    "blacki.core.identity",
    "blacki.core.paths",
    "blacki.models.factory",
    "blacki.models.inference",
    "blacki.models.capabilities",
    "blacki.models.costs",
    "blacki.runtime.adk",
    "blacki.runtime.lifecycle",
    "blacki.runtime.prompts",
    "blacki.runtime.registry",
)
CORE_MODULES = (
    "blacki.core.config",
    "blacki.core.crypto",
    "blacki.core.dates",
    "blacki.core.exceptions",
    "blacki.core.identity",
    "blacki.core.observability.ledger",
    "blacki.core.observability.setup",
    "blacki.core.paths",
    "blacki.core.storage.base",
    "blacki.core.storage.preferences",
    "blacki.core.storage.sqlite",
    "blacki.core.timezone",
    "blacki.core.validation",
)
MODEL_MODULES = (
    "blacki.models.capabilities",
    "blacki.models.catalog",
    "blacki.models.costs",
    "blacki.models.factory",
    "blacki.models.inference",
    "blacki.models.openai.items",
    "blacki.models.openai.request",
    "blacki.models.openai.response",
    "blacki.models.openai.responses",
    "blacki.models.openai.summarizer",
)


def _subprocess_environment() -> dict[str, str]:
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        str(SOURCE_ROOT)
        if not existing_pythonpath
        else f"{SOURCE_ROOT}{os.pathsep}{existing_pythonpath}"
    )
    environment.update(
        {
            "AGENT_NAME": "layout-test-agent",
            "OPENAI_API_KEY": "layout-test-key",
            "ROOT_AGENT_MODEL": "gpt-6-luna",
            "TELEGRAM_ENABLED": "false",
            "SERVE_WEB_INTERFACE": "false",
            "RELOAD_AGENTS": "false",
        }
    )
    return environment


def _run_import_check(script: str) -> None:
    result = subprocess.run(  # noqa: S603 - current test interpreter is trusted
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=_subprocess_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_package_root_uses_six_top_level_buckets() -> None:
    """Keep src/blacki organized into its canonical top-level architecture."""
    pkg = SOURCE_ROOT / "blacki"
    dirs = {
        p.name
        for p in pkg.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    }
    files = {p.name for p in pkg.iterdir() if p.is_file()}
    assert dirs == TOP_LEVEL_PACKAGES
    assert files == TOP_LEVEL_FILES

    expected_paths = (
        "core/config.py",
        "core/crypto.py",
        "core/identity.py",
        "core/paths.py",
        "models/factory.py",
        "models/inference.py",
        "models/capabilities.py",
        "models/costs.py",
        "models/openai/responses.py",
        "runtime/adk.py",
        "runtime/lifecycle.py",
        "runtime/prompts.py",
        "runtime/registry.py",
        "runtime/skills.py",
    )
    assert all((pkg / path).is_file() for path in expected_paths)


def test_core_and_models_respect_downward_layer_boundaries() -> None:
    """Lower layers must not import higher layers or entrypoints."""
    _run_import_check(
        f"""
import importlib, sys

for module_name in {CORE_MODULES!r}:
    importlib.import_module(module_name)

forbidden = (
    "blacki.agent",
    "blacki.server",
    "blacki.models",
    "blacki.runtime",
    "blacki.features",
    "blacki.surfaces",
)
for prefix in forbidden:
    assert not any(
        m == prefix or m.startswith(prefix + ".") for m in sys.modules
    ), f"core imported forbidden layer: {{prefix}}"
"""
    )
    _run_import_check(
        f"""
import importlib, sys

for module_name in {MODEL_MODULES!r}:
    importlib.import_module(module_name)

forbidden = (
    "blacki.agent",
    "blacki.server",
    "blacki.runtime",
    "blacki.features",
    "blacki.surfaces",
)
for prefix in forbidden:
    assert not any(
        m == prefix or m.startswith(prefix + ".") for m in sys.modules
    ), f"models imported forbidden layer: {{prefix}}"
"""
    )


def test_canonical_packages_do_not_import_application_entrypoints() -> None:
    """Core, models, and runtime modules must remain entrypoint-independent."""
    _run_import_check(
        f"""
import importlib, sys

for module_name in {CANONICAL_MODULES!r}:
    importlib.import_module(module_name)

assert "blacki.agent" not in sys.modules
assert "blacki.server" not in sys.modules
"""
    )


def test_adk_discovery_and_executable_entrypoints_remain_stable() -> None:
    """Keep ADK discovery and documented process entrypoints unchanged."""
    _run_import_check(
        f"""
import dotenv

dotenv.load_dotenv = lambda *args, **kwargs: False

from google.adk.apps import App
from google.adk.cli.utils.agent_loader import AgentLoader

import blacki
import blacki.agent as agent_module
from blacki.server import main

assert blacki.app is agent_module.app
assert agent_module.root_agent is agent_module.app.root_agent
assert callable(main)
loaded = AgentLoader({str(SOURCE_ROOT)!r}).load_agent("blacki")
assert isinstance(loaded, App)
assert loaded.name == "blacki"
assert loaded.root_agent is not None
"""
    )

    pyproject = (REPO_ROOT / "pyproject.toml").read_text()
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    compose = (REPO_ROOT / "compose.yaml").read_text()
    systemd = (REPO_ROOT / "systemd/agent.service").read_text()
    assert 'server = "blacki.server:main"' in pyproject
    assert 'CMD ["python", "-m", "blacki.server"]' in dockerfile
    assert "command: python -m blacki.server" in compose
    assert "ExecStart=/home/ubuntu/blacki/.venv/bin/python -m blacki.server" in systemd
