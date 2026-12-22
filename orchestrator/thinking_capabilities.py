"""Discover per-model Ollama thinking controls and map internal effort onto them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ollama import show as ollama_show

from orchestrator.log import get_logger

logger = get_logger(__name__)

ThinkValue = bool | str | None
ShowFn = Callable[[str], Any]

_OFF_NAMES = frozenset({"off"})
_INTERNAL_EFFORTS = frozenset({"low", "medium", "high"})
_CAPABILITY_CACHE: dict[str, ThinkingCapabilities | None] = {}


@dataclass(frozen=True)
class ThinkingCapabilities:
    values: tuple[bool | str, ...]
    default: bool | str | None = None

    @property
    def named_levels(self) -> tuple[str, ...]:
        return tuple(
            value
            for value in self.values
            if isinstance(value, str) and value not in _OFF_NAMES
        )


def clear_thinking_capability_cache() -> None:
    _CAPABILITY_CACHE.clear()


def capabilities_from_show_payload(payload: Any) -> ThinkingCapabilities | None:
    thinking = _thinking_object(payload)
    if thinking is None:
        return None
    raw_values = _thinking_field(thinking, "values")
    if not isinstance(raw_values, (list, tuple)) or not raw_values:
        return None
    values: list[bool | str] = []
    for item in raw_values:
        if isinstance(item, bool) or isinstance(item, str):
            values.append(item)
    if not values:
        return None
    default = _thinking_field(thinking, "default")
    if not isinstance(default, (bool, str)):
        default = None
    return ThinkingCapabilities(values=tuple(values), default=default)


def map_think_value(
    think: ThinkValue,
    capabilities: ThinkingCapabilities | None,
) -> ThinkValue:
    if think is None or capabilities is None:
        return think
    if think is False:
        return _map_disabled(capabilities)
    if think is True:
        return _map_enabled(capabilities)
    if isinstance(think, str) and think in _INTERNAL_EFFORTS:
        return _map_named_effort(think, capabilities)
    if isinstance(think, (bool, str)) and _contains_value(capabilities.values, think):
        return think
    return think


def resolve_think_for_model(
    model: str,
    think: ThinkValue,
    *,
    show_fn: ShowFn | None = None,
) -> ThinkValue:
    if think is None:
        return None
    capabilities = _load_capabilities(model, show_fn=show_fn)
    return map_think_value(think, capabilities)


def _load_capabilities(
    model: str,
    *,
    show_fn: ShowFn | None,
) -> ThinkingCapabilities | None:
    if model in _CAPABILITY_CACHE:
        return _CAPABILITY_CACHE[model]
    loader = show_fn or _default_show
    try:
        payload = loader(model)
    except Exception as exc:  # noqa: BLE001 - thinking discovery must not abort a run
        logger.warning("Could not read thinking capabilities for %s: %s", model, exc)
        return None
    capabilities = capabilities_from_show_payload(payload)
    _CAPABILITY_CACHE[model] = capabilities
    return capabilities


def _default_show(model: str) -> Any:
    return ollama_show(model)


def _thinking_object(payload: Any) -> Any:
    if payload is None:
        return None
    if isinstance(payload, dict):
        return payload.get("thinking")
    return getattr(payload, "thinking", None)


def _thinking_field(thinking: Any, name: str) -> Any:
    if isinstance(thinking, dict):
        return thinking.get(name)
    return getattr(thinking, name, None)


def _contains_value(values: tuple[bool | str, ...], think: bool | str) -> bool:
    return any(value is think or value == think for value in values)


def _map_disabled(capabilities: ThinkingCapabilities) -> ThinkValue:
    if _contains_value(capabilities.values, False):
        return False
    if _contains_value(capabilities.values, "off"):
        return "off"
    named = capabilities.named_levels
    # Always-on named scales such as Nano omit both off/false and medium.
    if named and "medium" not in named and not any(value is True for value in capabilities.values):
        return named[0]
    return False


def _map_enabled(capabilities: ThinkingCapabilities) -> ThinkValue:
    if _contains_value(capabilities.values, True):
        return True
    named = capabilities.named_levels
    if isinstance(capabilities.default, str) and capabilities.default in named:
        return capabilities.default
    if named:
        return named[-1]
    return True


def _map_named_effort(effort: str, capabilities: ThinkingCapabilities) -> ThinkValue:
    named = capabilities.named_levels
    if named:
        if effort == "low":
            return named[0]
        if effort == "high":
            return named[-1]
        return _middle_or_default(named, capabilities.default)
    if any(value is True for value in capabilities.values):
        return True
    return effort


def _middle_or_default(named: tuple[str, ...], default: bool | str | None) -> str:
    if len(named) % 2 == 1:
        return named[len(named) // 2]
    if isinstance(default, str) and default in named:
        return default
    return named[max(len(named) // 2 - 1, 0)]
