"""Tests for narrow import boundaries of tool registration and Telegram progress."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "module", ["blacki.runtime.registry", "blacki.surfaces.telegram.progress"]
)
def test_importing_boundary_modules_does_not_load_runtime_or_feature_barrels(
    module: str,
) -> None:
    """Registry and progress helpers must not eagerly load entrypoints or features."""
    source_root = Path(__file__).parents[1] / "src"
    child_environment = os.environ.copy()
    existing_pythonpath = child_environment.get("PYTHONPATH")
    child_environment["PYTHONPATH"] = (
        str(source_root)
        if not existing_pythonpath
        else f"{source_root}{os.pathsep}{existing_pythonpath}"
    )
    script = f"""
import importlib
import sys

importlib.import_module({module!r})

for prefix in (
    "blacki.agent",
    "blacki.server",
    "blacki.surfaces.telegram",
    "blacki.features.meals",
    "blacki.features.gmail",
    "blacki.features.health",
    "blacki.features.reminders",
    "blacki.features.sandbox",
    "blacki.features.user_files",
    "blacki.features.wiki",
    "blacki.features.workouts",
):
    if (
        prefix == "blacki.surfaces.telegram"
        and {module!r} == "blacki.surfaces.telegram.progress"
    ):
        continue
    assert not any(
        loaded == prefix or loaded.startswith(prefix + ".")
        for loaded in sys.modules
    ), prefix
"""

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        env=child_environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
