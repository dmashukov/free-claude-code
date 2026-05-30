"""Request builder for the GitHub Copilot provider."""

from __future__ import annotations

from typing import Any

from loguru import logger

from core.anthropic import (
    ImageHandlingMode,
    ReasoningReplayMode,
    build_base_request_body,
)
from core.anthropic.conversion import OpenAIConversionError
from providers.exceptions import InvalidRequestError

# Ordered reasoning_effort scale (low -> high). Used to clamp an unsupported
# effort to the nearest value a given Copilot model accepts.
_EFFORT_RANK: dict[str, int] = {
    "minimal": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "xhigh": 4,
}

# Copilot models that reject some reasoning_effort values. Maps model name to
# the set of values it accepts; a request carrying an unsupported effort (e.g.
# Claude Code sending "low") is clamped to the nearest allowed value so Copilot
# does not return a 400 invalid_reasoning_effort error.
_MODEL_ALLOWED_EFFORTS: dict[str, frozenset[str]] = {
    "claude-opus-4.8": frozenset({"medium"}),
}


def _clamp_reasoning_effort(body: dict[str, Any]) -> None:
    """Clamp ``reasoning_effort`` to a value supported by the target model."""
    effort = body.get("reasoning_effort")
    if not isinstance(effort, str):
        return
    allowed = _MODEL_ALLOWED_EFFORTS.get(body.get("model", ""))
    if not allowed or effort in allowed:
        return

    requested_rank = _EFFORT_RANK.get(effort)
    if requested_rank is None:
        nearest = next(iter(sorted(allowed)))
    else:
        nearest = min(
            allowed,
            key=lambda value: abs(_EFFORT_RANK.get(value, 0) - requested_rank),
        )
    logger.debug(
        "GITHUB_COPILOT_REQUEST: clamping reasoning_effort {} -> {} for model {}",
        effort,
        nearest,
        body.get("model"),
    )
    body["reasoning_effort"] = nearest


def build_request_body(request_data: Any, *, thinking_enabled: bool) -> dict:
    """Build OpenAI-format request body from an Anthropic request."""
    logger.debug(
        "GITHUB_COPILOT_REQUEST: conversion start model={} msgs={}",
        getattr(request_data, "model", "?"),
        len(getattr(request_data, "messages", [])),
    )
    try:
        body = build_base_request_body(
            request_data,
            reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
            image_handling=ImageHandlingMode.CONVERT,
        )
    except OpenAIConversionError as exc:
        raise InvalidRequestError(str(exc)) from exc

    _clamp_reasoning_effort(body)

    logger.debug(
        "GITHUB_COPILOT_REQUEST: conversion done model={} msgs={} tools={}",
        body.get("model"),
        len(body.get("messages", [])),
        len(body.get("tools", [])),
    )
    return body
