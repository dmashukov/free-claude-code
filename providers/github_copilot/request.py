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

# Ordered reasoning_effort scale (weakest -> strongest). Used to clamp an
# unsupported effort to the nearest value a given Copilot model accepts.
# Covers every value Claude Code may emit via ``output_config.effort``
# (``none``/``low``/``medium``/``high``/``xhigh``/``max``) plus the legacy
# ``minimal`` alias, so an unknown effort never falls through to an arbitrary
# (alphabetical) choice.
_EFFORT_RANK: dict[str, int] = {
    "none": 0,
    "minimal": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
    "xhigh": 5,
    "max": 6,
}

# Copilot models that reject some reasoning_effort values. Maps model name to
# the set of values it accepts; a request carrying an unsupported effort (e.g.
# Claude Code sending "low") is clamped to the nearest allowed value so Copilot
# does not return a 400 invalid_reasoning_effort error.
#
# Keep in sync with ``capabilities.supports.reasoning_effort`` from the Copilot
# ``/models`` endpoint (see CLAUDE.md for the snapshot command). Only models
# that restrict the value need an entry; unlisted models accept any effort and
# are left untouched.
_MODEL_ALLOWED_EFFORTS: dict[str, frozenset[str]] = {
    "claude-opus-4.7": frozenset({"medium"}),
    "claude-opus-4.7-high": frozenset({"high"}),
    "claude-opus-4.7-xhigh": frozenset({"xhigh"}),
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

    # Rank the requested effort; an unknown value (not in _EFFORT_RANK) is
    # treated as "max" so it clamps toward the strongest allowed tier rather
    # than an arbitrary alphabetical pick.
    requested_rank = _EFFORT_RANK.get(effort, _EFFORT_RANK["max"])
    nearest = min(
        allowed,
        key=lambda value: (
            abs(_EFFORT_RANK.get(value, 0) - requested_rank),
            # Tie-break toward the stronger tier (higher rank) for stability.
            -_EFFORT_RANK.get(value, 0),
        ),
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


def clamp_reasoning_effort_for_body(body: dict[str, Any]) -> None:
    """Re-clamp ``reasoning_effort`` in-place against ``body["model"]``.

    Exposed for the context-overflow retry path: when the upstream model is
    swapped to a fallback, the new model may accept a different set of efforts,
    so the effort must be re-clamped to avoid a 400 invalid_reasoning_effort.
    """
    _clamp_reasoning_effort(body)
