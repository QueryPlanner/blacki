"""Focused contract checks for the bundled observability dashboard assets."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).parents[2]
TEMPLATE = ROOT / "src/blacki/surfaces/dashboard/templates/index.html"
SCRIPT = ROOT / "src/blacki/surfaces/dashboard/static/dashboard.js"
STYLESHEET = ROOT / "src/blacki/surfaces/dashboard/static/dashboard.css"


def test_dashboard_assets_and_security_contracts() -> None:
    template = TEMPLATE.read_text(encoding="utf-8")
    script = SCRIPT.read_text(encoding="utf-8")
    stylesheet = STYLESHEET.read_text(encoding="utf-8")

    combined = "\n".join((template, script, stylesheet)).lower()
    assert "cdn." not in combined and "https://cdn." not in combined
    assert "https://" not in "\n".join((template, script)).lower()
    assert "<style" not in template.lower() and "<script>" not in template.lower()
    assert '<script src="/dashboard/static/dashboard.js" defer></script>' in template
    assert stylesheet.strip() and "@import" not in stylesheet

    for forbidden in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
    ):
        assert forbidden not in script
    for required in ("textContent", "createElement", "replaceChildren"):
        assert required in script

    assert 'href="/dashboard/static/miniapp.css"' in template
    assert 'data-theme="blacki"' in template
    assert 'aria-label="Dashboard views"' in template
    for view in ("overview", "sessions", "traces", "logs"):
        assert f'href="#{view}"' in template
    for control in ("refresh", "auto-refresh", "theme-toggle"):
        assert f'id="{control}"' in template

    package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
    deps = package["devDependencies"]
    assert deps["tailwindcss"] == "4.1.18"
    assert deps["@tailwindcss/cli"] == "4.1.18"
    assert deps["daisyui"] == "5.5.5"
    assert package["scripts"]["build"].startswith("tailwindcss -i ")
