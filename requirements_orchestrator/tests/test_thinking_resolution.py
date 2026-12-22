"""Structured generation must resolve think=False against the active model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from requirements_orchestrator.ollama_client import StructuredOllamaClient


def test_structured_generation_resolves_think_false_for_nano() -> None:
    captured: dict[str, Any] = {}

    def chat_fn(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))

    client = StructuredOllamaClient(model="mistral-5-nano", chat_fn=chat_fn)

    with patch(
        "requirements_orchestrator.ollama_client.resolve_think_for_model",
        return_value="low",
    ) as resolve_think:
        payload = client.generate(
            messages=[{"role": "user", "content": "generate"}],
            schema={
                "type": "object",
                "required": ["ok"],
                "properties": {"ok": {"type": "boolean"}},
            },
        )

    assert payload == {"ok": True}
    resolve_think.assert_called_once_with("mistral-5-nano", False)
    assert captured["think"] == "low"
