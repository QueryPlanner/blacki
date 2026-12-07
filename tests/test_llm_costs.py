"""Tests for model usage and cost capture from OpenAI catalog prices."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.adk.models.llm_response import LlmResponse

from blacki.models import catalog
from blacki.models.catalog import ModelEntry, get_model
from blacki.observability.costs import (
    _ACTIVE_CAPTURE,
    _remember_observation,
    _reset_unpriced_model_warnings,
    _set_span_cost_attributes,
    observe_openai_usage,
)
from blacki.observability.ledger import LEDGER_TABLE, read_usage_ledger
from blacki.observability.lifecycle import attach_cost_metadata, begin_cost_capture

SPEC_USAGE: dict[str, Any] = {
    "input_tokens": 10_000,
    "input_tokens_details": {"cached_tokens": 4_000},
    "output_tokens": 1_000,
    "total_tokens": 11_000,
}


@pytest.fixture(autouse=True)
def _isolated_capture_and_warnings() -> Iterator[None]:
    _ACTIVE_CAPTURE.set(None)
    _reset_unpriced_model_warnings()
    yield
    _ACTIVE_CAPTURE.set(None)
    _reset_unpriced_model_warnings()


def _begin(invocation_id: str = "inv-1") -> None:
    begin_cost_capture(
        user_id="user-1", session_id="session-1", invocation_id=invocation_id
    )


def _ledger_rows(ledger_path: Path) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(ledger_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in conn.execute(
                f"SELECT * FROM {LEDGER_TABLE} ORDER BY observed_at"  # noqa: S608
            ).fetchall()
        ]


def _model_entry(**overrides: Any) -> ModelEntry:
    fields: dict[str, Any] = {
        "id": "test-model",
        "display_name": "Test model",
        "efforts": ("low",),
        "default_effort": "low",
        "accepts_sampling_at_none": False,
        "input": 1.00,
        "cached_input": 0.10,
        "cache_write": None,
        "output": 10.00,
    } | overrides
    return ModelEntry(**fields)


def test_span_cost_attributes_and_observation_preservation() -> None:
    span = MagicMock()
    span.is_recording.return_value = True
    with patch("blacki.observability.costs.trace.get_current_span", return_value=span):
        _set_span_cost_attributes(
            {
                "cost_usd": 0.01,
                "estimated_cost_usd": 0.02,
                "upstream_cost_usd": 0.009,
                "cost_source": "provider_usage",
                "cost_kind": "reported",
            }
        )
        assert span.set_attribute.call_count == 5
        span.set_attribute.assert_any_call("gen_ai.usage.cost", 0.01)
        span.set_attribute.assert_any_call("gen_ai.usage.cost_estimate", 0.02)
        span.set_attribute.assert_any_call("gen_ai.cost.upstream_inference_cost", 0.009)
        _set_span_cost_attributes({"cost_source": "unknown", "cost_kind": "unknown"})

    assert _remember_observation({"cost_usd": 0.01}) is None
    assert attach_cost_metadata(LlmResponse()) is None

    _begin()
    reported = _remember_observation(
        {
            "model": "test-model",
            "provider_response_id": "generation-1",
            "cost_usd": 0.01,
            "cost_source": "provider_usage",
            "cost_kind": "reported",
            "currency": "USD",
        }
    )
    assert reported is not None
    assert _remember_observation({"cost_usd": None}) is reported
    assert attach_cost_metadata(LlmResponse(partial=True)) is not None
    final = LlmResponse(partial=False)
    final.custom_metadata = {"existing": True}
    assert attach_cost_metadata(final) is not None


async def test_usage_missing_capture_write_errors_and_idempotency(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    ledger_path = tmp_path / "costs.db"
    assert await observe_openai_usage({}, "gpt-6.1-terra", ledger_path) is None
    no_cap = await observe_openai_usage(SPEC_USAGE, "gpt-6.1-terra", ledger_path)
    assert no_cap is not None and no_cap["estimated_cost_usd"] == pytest.approx(0.0112)
    assert not ledger_path.exists()

    _begin()
    caplog.set_level("WARNING")
    with patch(
        "blacki.observability.costs.write_usage_record", side_effect=OSError("ro")
    ):
        await observe_openai_usage(
            {"input_tokens": 1, "output_tokens": 1}, "gpt-6.1-terra", ledger_path
        )
    assert "Unable to persist model usage" in caplog.text
    assert attach_cost_metadata(LlmResponse()) is not None

    _begin("inv-stream")
    await observe_openai_usage({"total_tokens": 4}, "gpt-6.1-terra", ledger_path)
    await observe_openai_usage(
        {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
        "gpt-6.1-terra",
        ledger_path,
    )
    meta = attach_cost_metadata(LlmResponse())
    assert meta is not None and meta["cost_kind"] == "estimate"
    assert meta["estimated_cost_usd"] == pytest.approx(0.000008)
    ledger = read_usage_ledger(
        ledger_path,
        selected_since=None,
        selected_until=10**12,
        month_start=0,
        now=10**12,
    )
    assert (ledger.cumulative.records, ledger.cumulative.estimated_records) == (1, 1)


async def test_openai_estimate_prices_cached_input_and_output_from_catalog(
    tmp_path: Path,
) -> None:
    entry = get_model("gpt-6.1-terra")
    assert entry is not None and entry.output is not None
    expected = (
        6_000 * entry.input + 4_000 * entry.cached_input + 1_000 * entry.output
    ) / 1_000_000
    _begin()
    obs = await observe_openai_usage(SPEC_USAGE, "gpt-6.1-terra", tmp_path / "costs.db")
    assert obs is not None
    assert obs["estimated_cost_usd"] == pytest.approx(expected)
    assert obs["estimated_cost_usd"] == pytest.approx(0.0112)
    assert (obs["cost_kind"], obs["cost_source"], obs["provider"]) == (
        "estimate",
        "catalog_price",
        "openai",
    )
    assert (
        obs["cost_usd"],
        obs["upstream_cost_usd"],
        obs["cached_tokens"],
        obs["cache_write_tokens"],
    ) == (None, None, 4_000, None)
    meta = attach_cost_metadata(LlmResponse())
    assert meta is not None and meta["estimated_cost_usd"] == pytest.approx(0.0112)

    [row] = _ledger_rows(tmp_path / "costs.db")
    assert (
        row["model"],
        row["provider"],
        row["input_tokens"],
        row["cached_tokens"],
        row["output_tokens"],
        row["total_tokens"],
        row["cost_nano_usd"],
        row["estimated_cost_nano_usd"],
        row["cost_kind"],
        row["cost_source"],
        row["currency"],
    ) == (
        "gpt-6.1-terra",
        "openai",
        10_000,
        4_000,
        1_000,
        11_000,
        None,
        11_200_000,
        "estimate",
        "catalog_price",
        "USD",
    )


@pytest.mark.parametrize(
    ("usage", "expected_cost", "expected_cw"),
    [
        (
            {
                "input_tokens": 100,
                "output_tokens": 1_000,
                "output_tokens_details": {"reasoning_tokens": 600},
                "total_tokens": 1_100,
            },
            0.0051,
            None,
        ),
        (
            {
                "input_tokens": 10_000,
                "input_tokens_details": {
                    "cached_tokens": 4_000,
                    "cache_write_tokens": 2_000,
                },
                "output_tokens": 1_000,
            },
            0.0117,
            2_000,
        ),
        (
            {
                "input_tokens": 10_000,
                "input_tokens_details": {"cached_tokens": 4_000},
                "cache_write_tokens": 2_000,
                "output_tokens": 1_000,
            },
            0.0117,
            2_000,
        ),
        (
            {"input_tokens": 10_000, "output_tokens": 1_000, "total_tokens": 11_000},
            0.015,
            None,
        ),
    ],
)
async def test_pricing_variants(
    tmp_path: Path, usage: dict[str, Any], expected_cost: float, expected_cw: int | None
) -> None:
    _begin()
    obs = await observe_openai_usage(usage, "gpt-6.1-terra", tmp_path / "c.db")
    assert obs is not None
    assert obs["estimated_cost_usd"] == pytest.approx(expected_cost)
    assert obs["cache_write_tokens"] == expected_cw


async def test_catalog_edge_cases_and_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="blacki.llm_costs")
    monkeypatch.setitem(
        catalog._ENTRIES_BY_ID,
        "test-no-write",
        _model_entry(id="test-no-write", cache_write=None),
    )
    monkeypatch.setitem(
        catalog._ENTRIES_BY_ID,
        "test-no-output",
        _model_entry(id="test-no-output", output=None),
    )
    _begin("inv-nw")
    obs = await observe_openai_usage(
        {
            "input_tokens": 10_000,
            "input_tokens_details": {
                "cached_tokens": 4_000,
                "cache_write_tokens": 2_000,
            },
            "output_tokens": 1_000,
        },
        "test-no-write",
        tmp_path / "c.db",
    )
    assert obs is not None and obs["estimated_cost_usd"] == pytest.approx(0.0164)

    _begin("inv-no")
    no_out = await observe_openai_usage(
        {"input_tokens": 500, "output_tokens": 50}, "test-no-output", tmp_path / "c.db"
    )
    assert (
        no_out is not None
        and no_out["estimated_cost_usd"] is None
        and no_out["cost_kind"] == "unknown"
    )
    assert "No catalog price for model test-no-output" in caplog.text

    # Unlisted model warns once across two invocations
    db = tmp_path / "unlisted.db"
    for inv in ("inv-1", "inv-2"):
        _begin(inv)
        u = await observe_openai_usage(
            {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
            "gpt-unlisted",
            db,
        )
        assert (
            u is not None
            and u["estimated_cost_usd"] is None
            and u["cost_kind"] == "unknown"
            and u["cost_source"] == "usage_only"
        )
    assert sum(1 for r in caplog.records if "gpt-unlisted" in r.message) == 1
    assert [r["input_tokens"] for r in _ledger_rows(db)] == [12, 12]

    # Breakdown > input and total-only tokens
    _begin("inv-bad")
    bad = await observe_openai_usage(
        {
            "input_tokens": 1_000,
            "input_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 400},
            "output_tokens": 10,
        },
        "gpt-6.1-terra",
        tmp_path / "bad.db",
    )
    assert (
        bad is not None
        and bad["estimated_cost_usd"] is None
        and "more cached and cache-write tokens than input" in caplog.text
    )
    _begin("inv-tot")
    tot = await observe_openai_usage(
        {"total_tokens": 5}, "gpt-6.1-terra", tmp_path / "tot.db"
    )
    assert (
        tot is not None
        and tot["input_tokens"] is None
        and tot["estimated_cost_usd"] is None
    )


@pytest.mark.parametrize(
    "usage",
    [
        {},
        {"input_tokens": "many", "output_tokens": -1, "input_tokens_details": "x"},
        {"input_tokens": True},
    ],
)
async def test_usage_without_token_counts_is_not_recorded(
    tmp_path: Path, usage: dict[str, Any]
) -> None:
    _begin()
    assert await observe_openai_usage(usage, "gpt-6.1-terra", tmp_path / "c.db") is None
    assert not (tmp_path / "c.db").exists()


async def test_streaming_multi_invocation_and_span_attributes(tmp_path: Path) -> None:
    ledger_path = tmp_path / "costs.db"
    _begin("inv-1")
    assert attach_cost_metadata(LlmResponse(partial=True)) is None
    await observe_openai_usage(
        {"input_tokens": 10, "output_tokens": 2}, "gpt-6.1-terra", ledger_path
    )
    await observe_openai_usage(
        {"input_tokens": 10, "output_tokens": 2}, "gpt-6.1-terra", ledger_path
    )
    assert attach_cost_metadata(LlmResponse(partial=True)) is not None
    final = LlmResponse(partial=False)
    assert attach_cost_metadata(final) is not None and final.custom_metadata is not None
    assert final.custom_metadata["blacki.cost"]["cost_kind"] == "estimate"

    span = MagicMock()
    span.is_recording.return_value = True
    _begin("inv-2")
    with patch("blacki.observability.costs.trace.get_current_span", return_value=span):
        await observe_openai_usage(SPEC_USAGE, "gpt-6.1-terra", ledger_path)
    assert {c.args[0]: c.args[1] for c in span.set_attribute.call_args_list} == {
        "gen_ai.usage.cost_estimate": pytest.approx(0.0112),
        "gen_ai.cost.source": "catalog_price",
        "gen_ai.cost.kind": "estimate",
    }
    assert sorted(r["invocation_id"] for r in _ledger_rows(ledger_path)) == [
        "inv-1",
        "inv-2",
    ]

    span.reset_mock()
    _begin("inv-unpriced")
    with patch("blacki.observability.costs.trace.get_current_span", return_value=span):
        await observe_openai_usage(
            {"input_tokens": 1}, "gpt-unlisted", tmp_path / "u.db"
        )
    assert {c.args[0]: c.args[1] for c in span.set_attribute.call_args_list} == {
        "gen_ai.cost.source": "usage_only",
        "gen_ai.cost.kind": "unknown",
    }
