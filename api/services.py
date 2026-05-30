"""Application services for the Claude-compatible API."""

from __future__ import annotations

import traceback
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger

from config.settings import Settings
from core.anthropic import get_token_count, get_user_facing_error_message
from core.anthropic.sse import ANTHROPIC_SSE_RESPONSE_HEADERS
from providers.base import BaseProvider
from providers.exceptions import InvalidRequestError, ProviderError

from .model_router import ModelRouter
from .models.anthropic import MessagesRequest, TokenCountRequest
from .models.responses import TokenCountResponse
from .optimization_handlers import try_optimizations
from .web_tools.egress import WebFetchEgressPolicy
from .web_tools.request import (
    is_web_server_tool_request,
    openai_chat_upstream_server_tool_error,
)
from .web_tools.streaming import stream_web_server_tool_response

TokenCounter = Callable[[list[Any], str | list[Any] | None, list[Any] | None], int]

ProviderGetter = Callable[[str], BaseProvider]

# Providers that use ``/chat/completions`` + Anthropic-to-OpenAI conversion (not
# native Messages). These upstreams cannot execute Anthropic server tools
# (web_search / web_fetch), so a request carrying one is rejected up front with a
# clear error instead of failing opaquely mid-conversion. Keep in sync with the
# ``OpenAIChatTransport`` subclasses in ``providers/``.
_OPENAI_CHAT_UPSTREAM_IDS = frozenset({"nvidia_nim", "kimi", "github_copilot"})


def anthropic_sse_streaming_response(
    body: AsyncIterator[str],
) -> StreamingResponse:
    """Return a :class:`StreamingResponse` for Anthropic-style SSE streams."""
    return StreamingResponse(
        body,
        media_type="text/event-stream",
        headers=ANTHROPIC_SSE_RESPONSE_HEADERS,
    )


def _http_status_for_unexpected_service_exception(_exc: BaseException) -> int:
    """HTTP status for uncaught non-provider failures (stable client contract)."""
    return 500


def _log_unexpected_service_exception(
    settings: Settings,
    exc: BaseException,
    *,
    context: str,
    request_id: str | None = None,
) -> None:
    """Log service-layer failures without echoing exception text unless opted in."""
    if settings.log_api_error_tracebacks:
        if request_id is not None:
            logger.error("{} request_id={}: {}", context, request_id, exc)
        else:
            logger.error("{}: {}", context, exc)
        logger.error(traceback.format_exc())
        return
    if request_id is not None:
        logger.error(
            "{} request_id={} exc_type={}",
            context,
            request_id,
            type(exc).__name__,
        )
    else:
        logger.error("{} exc_type={}", context, type(exc).__name__)


def _require_non_empty_messages(messages: list[Any]) -> None:
    if not messages:
        raise InvalidRequestError("messages cannot be empty")


class ClaudeProxyService:
    """Coordinate request optimization, model routing, token count, and providers."""

    def __init__(
        self,
        settings: Settings,
        provider_getter: ProviderGetter,
        model_router: ModelRouter | None = None,
        token_counter: TokenCounter = get_token_count,
    ):
        self._settings = settings
        self._provider_getter = provider_getter
        self._model_router = model_router or ModelRouter(settings)
        self._token_counter = token_counter

    def create_message(self, request_data: MessagesRequest) -> object:
        """Create a message response or streaming response."""
        try:
            _require_non_empty_messages(request_data.messages)

            routed = self._model_router.resolve_messages_request(request_data)
            if routed.resolved.provider_id in _OPENAI_CHAT_UPSTREAM_IDS:
                tool_err = openai_chat_upstream_server_tool_error(
                    routed.request,
                    web_tools_enabled=self._settings.enable_web_server_tools,
                )
                if tool_err is not None:
                    raise InvalidRequestError(tool_err)

            if self._settings.enable_web_server_tools and is_web_server_tool_request(
                routed.request
            ):
                input_tokens = self._token_counter(
                    routed.request.messages, routed.request.system, routed.request.tools
                )
                logger.info("Optimization: Handling Anthropic web server tool")
                egress = WebFetchEgressPolicy(
                    allow_private_network_targets=self._settings.web_fetch_allow_private_networks,
                    allowed_schemes=self._settings.web_fetch_allowed_scheme_set(),
                )
                return anthropic_sse_streaming_response(
                    stream_web_server_tool_response(
                        routed.request,
                        input_tokens=input_tokens,
                        web_fetch_egress=egress,
                        verbose_client_errors=self._settings.log_api_error_tracebacks,
                    ),
                )

            optimized = try_optimizations(routed.request, self._settings)
            if optimized is not None:
                return optimized
            logger.debug("No optimization matched, routing to provider")

            request_id = f"req_{uuid.uuid4().hex[:12]}"
            input_tokens = self._token_counter(
                routed.request.messages, routed.request.system, routed.request.tools
            )

            # Preflight context-overflow escalation: when our own token estimate
            # already exceeds the configured limit for this resolved model, swap
            # to the configured fallback BEFORE issuing the upstream request.
            # The on-error retry inside the provider streaming layer is the
            # safety net for cases where our estimate underreports the upstream
            # tokenizer.
            routed = self._maybe_escalate_for_context_overflow(
                routed, input_tokens=input_tokens, request_id=request_id
            )

            provider = self._provider_getter(routed.resolved.provider_id)
            provider.preflight_stream(
                routed.request,
                thinking_enabled=routed.resolved.thinking_enabled,
            )

            logger.info(
                "API_REQUEST: request_id={} model={} messages={}",
                request_id,
                routed.request.model,
                len(routed.request.messages),
            )
            if self._settings.log_raw_api_payloads:
                logger.debug(
                    "FULL_PAYLOAD [{}]: {}", request_id, routed.request.model_dump()
                )

            return anthropic_sse_streaming_response(
                provider.stream_response(
                    routed.request,
                    input_tokens=input_tokens,
                    request_id=request_id,
                    thinking_enabled=routed.resolved.thinking_enabled,
                ),
            )

        except ProviderError:
            raise
        except Exception as e:
            _log_unexpected_service_exception(
                self._settings, e, context="CREATE_MESSAGE_ERROR"
            )
            raise HTTPException(
                status_code=_http_status_for_unexpected_service_exception(e),
                detail=get_user_facing_error_message(e),
            ) from e

    def _maybe_escalate_for_context_overflow(
        self,
        routed: Any,
        *,
        input_tokens: int,
        request_id: str,
    ) -> Any:
        """Reroute to the configured fallback model when our token estimate exceeds the limit.

        Uses ``Settings.context_overflow_fallback_for`` /
        ``context_window_limit_for`` keyed by the *resolved* ``provider/model``
        ref the user configured (e.g. ``github_copilot/claude-opus-4.7-xhigh``)
        so the swap is generic across providers. The swap is only performed
        when both a limit AND a fallback are configured AND the estimate
        actually exceeds the limit; otherwise the original routing is returned
        unchanged. Falls back silently if the fallback is not registered with
        the model router (e.g. typo'd provider id).
        """
        origin_ref = routed.resolved.provider_model_ref
        limit = self._settings.context_window_limit_for(origin_ref)
        if limit is None or input_tokens <= limit:
            return routed
        fallback_ref = self._settings.context_overflow_fallback_for(origin_ref)
        if fallback_ref is None or fallback_ref == origin_ref:
            return routed

        try:
            fallback_resolved = self._model_router.resolve(fallback_ref)
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.warning(
                "CONTEXT_OVERFLOW_PREFLIGHT: request_id={} could not resolve "
                "fallback {!r} for {!r}: {}",
                request_id,
                fallback_ref,
                origin_ref,
                type(exc).__name__,
            )
            return routed

        logger.info(
            "CONTEXT_OVERFLOW_PREFLIGHT: request_id={} estimate={} > limit={} for "
            "model={!r} -> escalating to {!r} (provider={})",
            request_id,
            input_tokens,
            limit,
            origin_ref,
            fallback_ref,
            fallback_resolved.provider_id,
        )

        new_request = routed.request.model_copy(deep=True)
        new_request.model = fallback_resolved.provider_model
        # Preserve the original thinking decision unless the fallback's own
        # config overrides it (mirrors ``ModelRouter.resolve_messages_request``).
        return type(routed)(request=new_request, resolved=fallback_resolved)

    def count_tokens(self, request_data: TokenCountRequest) -> TokenCountResponse:
        """Count tokens for a request after applying configured model routing."""
        request_id = f"req_{uuid.uuid4().hex[:12]}"
        with logger.contextualize(request_id=request_id):
            try:
                _require_non_empty_messages(request_data.messages)
                routed = self._model_router.resolve_token_count_request(request_data)
                tokens = self._token_counter(
                    routed.request.messages, routed.request.system, routed.request.tools
                )
                logger.info(
                    "COUNT_TOKENS: request_id={} model={} messages={} input_tokens={}",
                    request_id,
                    routed.request.model,
                    len(routed.request.messages),
                    tokens,
                )
                return TokenCountResponse(input_tokens=tokens)
            except ProviderError:
                raise
            except Exception as e:
                _log_unexpected_service_exception(
                    self._settings,
                    e,
                    context="COUNT_TOKENS_ERROR",
                    request_id=request_id,
                )
                raise HTTPException(
                    status_code=_http_status_for_unexpected_service_exception(e),
                    detail=get_user_facing_error_message(e),
                ) from e
