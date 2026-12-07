from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from blacki.surfaces.miniapp.catalog import BUILTIN_PAGES
from blacki.surfaces.miniapp.store import (
    CARD_TTL_DAYS,
    MAX_AGENT_PAGES,
    MAX_VERSIONS,
    MiniAppStore,
    StaleVersionError,
    builtin_source,
)


async def _save(
    store: MiniAppStore,
    owner: str,
    page_id: str,
    *,
    title: str = "T",
    source: str = "s",
    base: int | None = None,
    by: str = "agent",
    note: str | None = None,
) -> int:
    return await store.save_page(
        owner,
        page_id,
        title=title,
        source=source,
        ir={"version": 1, "title": title},
        base_version=base,
        created_by=by,
        note=note,
    )


def test_builtin_source() -> None:
    for page_id in BUILTIN_PAGES:
        assert isinstance(builtin_source(page_id), str) and builtin_source(page_id)


async def test_list_get_save_history_and_versions(miniapp_store: MiniAppStore) -> None:
    owner = "user1"
    pages = await miniapp_store.list_pages(owner)
    assert [p["id"] for p in pages] == [*BUILTIN_PAGES, "foryou"]
    assert (pages[5]["kind"], pages[5]["version"]) == ("agent", 0)
    assert await miniapp_store.get_page(owner, "nonexistent") is None

    assert (
        await _save(
            miniapp_store, owner, "mypage", title="My Page", source="s1", note="v1"
        )
        == 1
    )  # noqa: E501
    page = await miniapp_store.get_page(owner, "mypage")
    assert page is not None and (
        page["id"],
        page["title"],
        page["version"],
        page["source"],
    ) == ("mypage", "My Page", 1, "s1")  # noqa: E501
    assert any(p["id"] == "mypage" for p in await miniapp_store.list_pages(owner))

    with pytest.raises(StaleVersionError, match="is at version 1, not 0"):
        await _save(miniapp_store, owner, "mypage", base=0, by="user")

    assert (
        await _save(
            miniapp_store,
            owner,
            "mypage",
            title="V2",
            source="s2",
            base=1,
            by="user",
            note="v2",
        )
        == 2
    )  # noqa: E501
    hist = await miniapp_store.history(owner, "mypage")
    assert [(h["version"], h["created_by"]) for h in hist] == [
        (2, "user"),
        (1, "agent"),
    ]
    assert await miniapp_store.version_source(owner, "mypage", 2) == {
        "title": "V2",
        "source": "s2",
    }  # noqa: E501

    await _save(miniapp_store, owner, "foryou", title="For you custom", source="sf")
    foryou = next(
        p for p in await miniapp_store.list_pages(owner) if p["id"] == "foryou"
    )  # noqa: E501
    assert (foryou["title"], foryou["version"]) == ("For you custom", 1)


async def test_max_pages_pruning_move_and_delete(miniapp_store: MiniAppStore) -> None:
    owner = "user_limit"
    for i in range(MAX_AGENT_PAGES):
        await _save(miniapp_store, owner, f"page_{i}", title=f"P{i}")
    with pytest.raises(ValueError, match=f"at most {MAX_AGENT_PAGES} Blacki pages"):
        await _save(miniapp_store, owner, "extra")

    v = await _save(miniapp_store, owner, "page_0", base=1, by="user")
    assert v == 2
    for _ in range(MAX_VERSIONS + 5):
        v = await _save(miniapp_store, owner, "page_0", base=v)
    hist = await miniapp_store.history(owner, "page_0")
    assert (len(hist), hist[0]["version"], hist[-1]["version"]) == (
        MAX_VERSIONS,
        v,
        v - MAX_VERSIONS + 1,
    )

    assert await miniapp_store.move_page(owner, "page_1", 50) is True
    assert await miniapp_store.move_page(owner, "missing", 50) is False
    assert await miniapp_store.delete_page(owner, "page_1") is True
    assert await miniapp_store.delete_page(owner, "page_1") is False
    assert await miniapp_store.delete_page(owner, "missing") is False
    assert await miniapp_store.get_page(owner, "page_1") is None
    assert not any(p["id"] == "page_1" for p in await miniapp_store.list_pages(owner))
    assert await _save(miniapp_store, owner, "page_1", title="Restored") == 2
    assert await miniapp_store.get_page(owner, "page_1") is not None


async def test_cards_lifecycle_expiration_and_prefs(
    miniapp_store: MiniAppStore,
) -> None:
    owner = "user_cards"
    c1 = await miniapp_store.create_card(owner, title="C1", source="s1", ir={"a": 1})
    c2 = await miniapp_store.create_card(owner, title="C2", source="s2", ir={"a": 2})

    card = await miniapp_store.get_card(owner, c1)
    assert card is not None and (card["id"], card["title"], card["pinned"]) == (
        c1,
        "C1",
        False,
    )  # noqa: E501
    assert await miniapp_store.get_card(owner, "missing") is None
    assert len(await miniapp_store.list_cards(owner)) == 2
    assert await miniapp_store.list_cards(owner, pinned_only=True) == []

    assert await miniapp_store.set_card_pinned(owner, c1, True) is True
    assert await miniapp_store.set_card_pinned(owner, "missing", True) is False
    assert [
        c["id"] for c in await miniapp_store.list_cards(owner, pinned_only=True)
    ] == [c1]  # noqa: E501
    assert await miniapp_store.set_card_pinned(owner, c1, False) is True
    assert await miniapp_store.delete_card(owner, c2) is True
    assert await miniapp_store.delete_card(owner, "missing") is False
    assert await miniapp_store.get_card(owner, c2) is None

    # Expiration + pinned exemption + pruning on create
    past = (datetime.now(UTC) - timedelta(days=CARD_TTL_DAYS + 1)).isoformat(
        timespec="seconds"
    )  # noqa: E501
    await miniapp_store._conn.execute(
        "UPDATE miniapp_cards SET expires_at = ? WHERE card_id = ?", (past, c1)
    )
    await miniapp_store._conn.commit()
    assert await miniapp_store.get_card(owner, c1) is None
    assert await miniapp_store.list_cards(owner) == []

    await miniapp_store.set_card_pinned(owner, c1, True)
    assert await miniapp_store.get_card(owner, c1) is not None
    assert len(await miniapp_store.list_cards(owner)) == 1

    await miniapp_store.set_card_pinned(owner, c1, False)
    await miniapp_store.create_card(owner, title="New", source="s", ir={})
    row = await miniapp_store._fetch_one(
        "SELECT card_id FROM miniapp_cards WHERE card_id = ?", (c1,)
    )
    assert row is None

    # Preferences
    assert await miniapp_store.get_pref(owner, "theme") is None
    await miniapp_store.set_pref(owner, "theme", "dark")
    assert await miniapp_store.get_pref(owner, "theme") == "dark"
    await miniapp_store.set_pref(owner, "settings", {"n": True, "v": 80})
    assert await miniapp_store.get_pref(owner, "settings") == {"n": True, "v": 80}
    await miniapp_store.set_pref(owner, "theme", "light")
    assert await miniapp_store.get_pref(owner, "theme") == "light"
