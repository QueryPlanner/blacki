from __future__ import annotations

from blacki.surfaces.miniapp.catalog import (
    ACTIONS,
    AGENT_HOME_PAGE,
    BUILTIN_PAGES,
    CALLOUT_TONES,
    COMPONENTS,
    FUNCTIONS,
    REDUCERS,
    TARGET_KINDS,
    TONES,
    ComponentSpec,
    Param,
    manifest,
    reference_text,
)


def test_catalog_constants_manifest_and_reference() -> None:
    assert "default" in TONES and "info" in CALLOUT_TONES
    assert "protein_g" in TARGET_KINDS and "today" in BUILTIN_PAGES
    assert AGENT_HOME_PAGE == "foryou" and "Sum" in REDUCERS
    assert "Page" in COMPONENTS and "AskBlacki" in ACTIONS and "Round" in FUNCTIONS

    p1 = Param("p1", "enum", required=True, options=("a", "b"))
    spec = ComponentSpec(
        "Custom",
        "Test",
        "Test doc",
        (
            p1,
            Param("p2", "number", min=0.0, max=100.0, default=10),
            Param("p3", "children", allowed=("Card", "Text")),
            Param("p4", "text", min=0.0),
        ),
        example="Custom()",
    )
    assert spec.param("p1") == p1 and spec.param("nonexistent") is None

    m = manifest()
    assert "Page" in m["components"] and "AskBlacki" in m["actions"]
    assert "Round" in m["functions"] and m["tones"] == list(TONES)

    ref = reference_text()
    for needle in (
        "COMPONENTS",
        "FUNCTIONS",
        "ACTIONS",
        "TONES",
        "Page [Layout]",
        "@AskBlacki",
    ):  # noqa: E501
        assert needle in ref
