"""Tests for model-specific Ollama thinking-level mapping."""

from __future__ import annotations

from typing import Any

import pytest

from orchestrator.thinking_capabilities import (
    capabilities_from_show_payload,
    clear_thinking_capability_cache,
    map_think_value,
    resolve_think_for_model,
)


QWEN3_SHOW = {
    "thinking": {
        "values": ["low", "medium", "high"],
        "default": "medium",
    }
}
QWEN4_SHOW = {
    "thinking": {
        "values": ["off", "low", "high", "xhigh"],
        "default": "high",
    }
}
NANO_SHOW = {
    "thinking": {
        "values": ["low", "high", "max"],
        "default": "high",
    }
}
BOOLEAN_SHOW = {
    "thinking": {
        "values": [True, False],
        "default": True,
    }
}


@pytest.fixture(autouse=True)
def _clear_capability_cache() -> None:
    clear_thinking_capability_cache()
    yield
    clear_thinking_capability_cache()


def _map(payload: dict[str, Any] | None, think: bool | str | None) -> bool | str | None:
    capabilities = capabilities_from_show_payload(payload) if payload is not None else None
    return map_think_value(think, capabilities)


def test_qwen3_named_levels_stay_unchanged() -> None:
    assert _map(QWEN3_SHOW, "low") == "low"
    assert _map(QWEN3_SHOW, "medium") == "medium"
    assert _map(QWEN3_SHOW, "high") == "high"


def test_qwen3_false_passes_through_when_off_is_not_advertised() -> None:
    assert _map(QWEN3_SHOW, False) is False


def test_qwen4_maps_internal_effort_onto_supported_levels() -> None:
    assert _map(QWEN4_SHOW, "low") == "low"
    assert _map(QWEN4_SHOW, "medium") == "high"
    assert _map(QWEN4_SHOW, "high") == "xhigh"
    assert _map(QWEN4_SHOW, False) == "off"
    assert _map(QWEN4_SHOW, "xhigh") == "xhigh"


def test_nano_maps_internal_effort_and_cannot_disable_thinking() -> None:
    assert _map(NANO_SHOW, "low") == "low"
    assert _map(NANO_SHOW, "medium") == "high"
    assert _map(NANO_SHOW, "high") == "max"
    assert _map(NANO_SHOW, False) == "low"
    assert _map(NANO_SHOW, "max") == "max"


def test_boolean_only_model_maps_named_effort_to_true() -> None:
    assert _map(BOOLEAN_SHOW, "low") is True
    assert _map(BOOLEAN_SHOW, "medium") is True
    assert _map(BOOLEAN_SHOW, "high") is True
    assert _map(BOOLEAN_SHOW, False) is False


def test_missing_thinking_metadata_passes_requested_value_through() -> None:
    assert _map({}, "medium") == "medium"
    assert _map({"thinking": {}}, False) is False
    assert map_think_value("high", None) == "high"


def test_none_think_stays_none() -> None:
    assert _map(QWEN4_SHOW, None) is None
    assert _map(NANO_SHOW, None) is None


def test_resolve_think_uses_show_payload_for_the_active_model() -> None:
    def show(model: str) -> dict[str, Any]:
        assert model == "qwen4-q3xl"
        return QWEN4_SHOW

    assert resolve_think_for_model("qwen4-q3xl", "medium", show_fn=show) == "high"
    assert resolve_think_for_model("qwen4-q3xl", "high", show_fn=show) == "xhigh"


def test_resolve_think_infers_known_families_when_show_fails() -> None:
    def show(_model: str) -> dict[str, Any]:
        raise RuntimeError("ollama unavailable")

    assert resolve_think_for_model("qwen4-q3xl", "medium", show_fn=show) == "high"
    assert resolve_think_for_model("mistral-5-nano", False, show_fn=show) == "low"
    assert resolve_think_for_model("heat-agent:latest", "medium", show_fn=show) == "medium"


def test_resolve_think_infers_qwen4_when_show_omits_thinking_values() -> None:
    def show(model: str) -> dict[str, Any]:
        assert model == "qwen4-night-runner"
        return {
            "capabilities": ["tools", "thinking", "completion"],
            "details": {"family": "qwen4exp", "families": ["qwen4exp"]},
            "modelinfo": {"general.architecture": "qwen4exp"},
        }

    assert resolve_think_for_model("qwen4-night-runner", "medium", show_fn=show) == "high"
    assert resolve_think_for_model("qwen4-night-runner", "high", show_fn=show) == "xhigh"
    assert resolve_think_for_model("qwen4-night-runner", False, show_fn=show) == "off"


def test_resolve_think_caches_show_per_model() -> None:
    calls: list[str] = []

    def show(model: str) -> dict[str, Any]:
        calls.append(model)
        return NANO_SHOW if "nano" in model else QWEN4_SHOW

    assert resolve_think_for_model("mistral-5-nano", "medium", show_fn=show) == "high"
    assert resolve_think_for_model("mistral-5-nano", False, show_fn=show) == "low"
    assert resolve_think_for_model("qwen4-q3xl", "high", show_fn=show) == "xhigh"
    assert calls == ["mistral-5-nano", "qwen4-q3xl"]
