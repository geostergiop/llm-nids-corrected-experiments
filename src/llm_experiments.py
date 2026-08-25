#!/usr/bin/env python3
"""
Phase 4: LLM-Based Classification Experiments (THE NOVEL CONTRIBUTION).

Experiments:
  4A — Zero-Shot Classification (Gap 1)
  4B — Few-Shot Classification (Gap 1)  [embedding-based retrieval in compact mode]
  4C — Chain-of-Thought with Explainability (Gap 1 + practical value)
  4D — Leave-One-Family-Out / Zero-Shot Novel Attack Detection (Gap 2)
       [embedding-based retrieval in compact mode]
  4E — Session-Level Windowed Analysis (Gap 1 extension)
       [statistical profile in compact mode — replaces raw packet dump]

Formatting modes
----------------
  verbose (default)  natural-language labels, ~28 tokens per packet
  compact            JSON array + statistical profile, ~8 tokens per packet
                     for session windows.  Use --compact to activate.

Embedding-based few-shot retrieval
-----------------------------------
  When --compact is active, experiments 4B and 4D retrieve the k nearest
  examples by cosine similarity over the 5-feature vector instead of
  sampling randomly.  Requires sentence-transformers or falls back to
  sklearn NearestNeighbors on raw features.
"""

import re
import sys
import threading
import os
import json
import time
import hashlib
import argparse
import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).parent.parent))
from configs.config import (
    LLM_CONFIG, SIDE_CHANNEL_FEATURES, RESULTS_DIR, DB_PATH,
    FAMILY_GROUPS, FAMILY_TO_GROUP
)
from src.database import get_db

# Feature column order used everywhere — single source of truth
FEATURE_COLS = ["packet_size", "payload_size", "payload_ratio",
                "ratio_to_prev", "time_diff"]

# Phase-7 creates one client per variant/replicate. Keep the provider gate at
# process scope so those object boundaries cannot reset the advertised RPM.
_PROVIDER_LAST_HTTP_ATTEMPT: dict[str, float] = {}
_PROVIDER_RATE_LIMIT_LOCK = threading.Lock()

# These are provider control outcomes, not detector decisions.  OpenRouter uses
# normalized ``content_filter`` in addition to upstream-native values such as
# ``safety``; accepting a schema-shaped body from any such response would make
# the result depend on an accidental provider payload.
_PROVIDER_SAFETY_STOP_REASONS = frozenset(
    {"refusal", "content_filter", "safety", "error"}
)


def _is_provider_safety_stop(*values: object) -> bool:
    return any(
        str(value or "").strip().lower() in _PROVIDER_SAFETY_STOP_REASONS
        for value in values
    )


class ProviderExecutionInterruption(RuntimeError):
    """A resumable provider limit with the attempted wire-call audit attached."""

    def __init__(self, message: str, *, attempt_history: list[dict]):
        super().__init__(message)
        self.attempt_history = list(attempt_history)


class WireAttemptJournalError(RuntimeError):
    """A durable write-ahead journal event could not be recorded safely."""


# ============================================================================
# LLM CLIENT
# ============================================================================

class LLMClient:
    """
    Unified client for Anthropic, OpenAI, and OpenRouter APIs.
    Set ANTHROPIC_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY.
    """

    def __init__(
        self,
        provider: str = "openai",
        *,
        openai_api_path: str = "responses",
        label_vocabulary: str = "legacy",
        model_override: str | None = None,
    ):
        self.provider = str(provider).strip().lower()
        self.openai_api_path = str(openai_api_path).strip().lower()
        if self.openai_api_path not in {"responses", "chat_completions"}:
            raise ValueError(f"Unknown OpenAI API path: {openai_api_path}")
        self.label_vocabulary = str(label_vocabulary).strip().lower()
        if self.label_vocabulary not in {"legacy", "policy"}:
            raise ValueError(
                f"Unknown classification label vocabulary: {label_vocabulary}"
            )
        self.total_tokens = 0
        self.total_calls = 0
        self.total_http_attempts = 0
        self._last_http_attempt_monotonic: float | None = None

        if self.provider == "anthropic":
            try:
                import anthropic
            except ImportError:
                raise RuntimeError("pip install anthropic")
            api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. "
                    "Run: export ANTHROPIC_API_KEY='YOUR_KEY'"
                )
            # Disable SDK-internal retries so the explicit loop below is the
            # only source of repeated wire requests and can be audited exactly.
            self.client = anthropic.Anthropic(api_key=api_key, max_retries=0)
            self.model = str(model_override or LLM_CONFIG["anthropic_model"])
        elif self.provider == "openai":
            try:
                import openai
            except ImportError:
                raise RuntimeError("pip install openai")
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. "
                    "Run: export OPENAI_API_KEY='YOUR_KEY'"
                )
            self.client = openai.OpenAI(api_key=api_key, max_retries=0)
            self.model = str(model_override or LLM_CONFIG["openai_model"])
        elif self.provider == "openrouter":
            try:
                import openai
            except ImportError:
                raise RuntimeError("pip install openai")
            api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError(
                    "OPENROUTER_API_KEY is not set. Export it in the current shell "
                    "or inject it with a secret manager."
                )
            default_headers = {
                # OpenRouter omits routing internals unless this exact opt-in
                # header is present.  Publication artifacts preserve the full
                # returned object and independently validate its selected route.
                "X-OpenRouter-Metadata": str(
                    LLM_CONFIG.get("openrouter_router_metadata", "enabled")
                ),
                # A repeated-call experiment must reach the routed provider on
                # every call rather than replay an OpenRouter response cache.
                "X-OpenRouter-Cache": str(
                    LLM_CONFIG.get("openrouter_response_cache", "false")
                ),
            }
            http_referer = str(
                os.environ.get("OPENROUTER_HTTP_REFERER")
                or LLM_CONFIG.get("openrouter_http_referer")
                or ""
            ).strip()
            app_title = str(
                os.environ.get("OPENROUTER_APP_TITLE")
                or LLM_CONFIG.get("openrouter_app_title")
                or ""
            ).strip()
            if http_referer:
                default_headers["HTTP-Referer"] = http_referer
            if app_title:
                default_headers["X-OpenRouter-Title"] = app_title
            client_kwargs = {
                "api_key": api_key,
                "base_url": str(LLM_CONFIG["openrouter_base_url"]),
                "max_retries": 0,
            }
            if default_headers:
                client_kwargs["default_headers"] = default_headers
            # OpenRouter officially supports the OpenAI SDK compatibility path.
            # SDK retries stay disabled so every wire attempt remains journaled.
            self.client = openai.OpenAI(**client_kwargs)
            self.model = str(model_override or LLM_CONFIG["openrouter_model"])
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def _openai_supports_temperature(self) -> bool:
        """GPT-5-family models use Responses API reasoning controls instead."""
        return not str(self.model).startswith("gpt-5")

    def _openai_chat_uses_completion_token_param(self) -> bool:
        """Newer reasoning/chat models reject legacy Chat Completions max_tokens."""
        model = str(self.model).lower()
        return model.startswith(("gpt-5", "o1", "o3", "o4"))

    def _openai_effective_max_tokens(self, requested_max_tokens: int) -> int:
        """Reasoning models need enough completion budget for hidden tokens plus JSON."""
        if not self._openai_chat_uses_completion_token_param():
            return int(requested_max_tokens)
        minimum = int(LLM_CONFIG.get("openai_min_completion_tokens", requested_max_tokens))
        return max(int(requested_max_tokens), minimum)

    def _anthropic_effective_max_tokens(self, requested_max_tokens: int) -> int:
        """Claude Sonnet 5 counts adaptive-thinking tokens against max_tokens."""
        minimum = int(
            LLM_CONFIG.get("anthropic_min_completion_tokens", requested_max_tokens)
        )
        return max(int(requested_max_tokens), minimum)

    def _openrouter_effective_max_tokens(self, requested_max_tokens: int) -> int:
        """Leave room for routed reasoning tokens plus the schema-constrained answer."""
        minimum = int(
            LLM_CONFIG.get("openrouter_min_completion_tokens", requested_max_tokens)
        )
        return max(int(requested_max_tokens), minimum)

    def _provider_requests_per_minute(self) -> float:
        if self.provider == "openrouter":
            return float(
                LLM_CONFIG.get(
                    "openrouter_requests_per_minute",
                    LLM_CONFIG.get("requests_per_minute", 50),
                )
            )
        return float(LLM_CONFIG.get("requests_per_minute", 0))

    def _throttle_http_attempt(self) -> float:
        """Enforce one process-wide provider rate across variants and retries."""
        rpm = self._provider_requests_per_minute()
        if rpm <= 0:
            raise ValueError("The configured provider requests-per-minute must be positive")
        minimum_interval = 60.0 / rpm
        provider_key = str(getattr(self, "provider", "unknown")).strip().lower()
        with _PROVIDER_RATE_LIMIT_LOCK:
            now = time.monotonic()
            slept = 0.0
            previous = _PROVIDER_LAST_HTTP_ATTEMPT.get(provider_key)
            if previous is not None:
                wait = minimum_interval - (now - previous)
                if wait > 0:
                    time.sleep(wait)
                    slept = float(wait)
                    now = time.monotonic()
            _PROVIDER_LAST_HTTP_ATTEMPT[provider_key] = now
            self._last_http_attempt_monotonic = now
            return slept

    def _structured_classification_labels(self) -> tuple[str, str]:
        if getattr(self, "label_vocabulary", "legacy") == "policy":
            return "policy_positive", "policy_negative"
        return "malicious", "normal"

    def _classification_schema(self, *, include_numeric_bounds: bool = True) -> dict:
        positive_label, negative_label = self._structured_classification_labels()
        confidence_schema = {"type": "number"}
        if include_numeric_bounds:
            confidence_schema.update({"minimum": 0.0, "maximum": 1.0})
        return {
            "type": "object",
            "properties": {
                "classification": {
                    "type": "string",
                    "enum": [positive_label, negative_label],
                },
                "confidence": confidence_schema,
                "reasoning": {"type": "string"},
            },
            "required": ["classification", "confidence", "reasoning"],
            "additionalProperties": False,
        }

    def _openai_responses_kwargs(self, system_prompt: str, user_prompt: str, max_tokens: int) -> dict:
        kwargs = {
            "model": self.model,
            "max_output_tokens": max_tokens,
            "instructions": system_prompt,
            "input": user_prompt,
        }
        text_config = {
            "format": {
                "type": "json_schema",
                "name": "traffic_classification",
                "strict": True,
                "schema": self._classification_schema(),
            }
        }
        if self._openai_supports_temperature():
            kwargs["temperature"] = LLM_CONFIG["temperature"]
        else:
            reasoning_effort = LLM_CONFIG.get("openai_reasoning_effort")
            text_verbosity = LLM_CONFIG.get("openai_text_verbosity")
            if reasoning_effort:
                kwargs["reasoning"] = {"effort": reasoning_effort}
            if text_verbosity:
                text_config["verbosity"] = text_verbosity
        kwargs["text"] = text_config
        return kwargs

    def _openai_chat_kwargs(self, system_prompt: str, user_prompt: str, max_tokens: int) -> dict:
        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        token_param = "max_completion_tokens" if self._openai_chat_uses_completion_token_param() else "max_tokens"
        kwargs[token_param] = max_tokens
        if self._openai_supports_temperature():
            kwargs["temperature"] = LLM_CONFIG["temperature"]
        return kwargs

    def _openrouter_chat_kwargs(
        self, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> dict:
        """Build an OpenRouter chat request with reasoning and strict JSON output."""
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": int(max_tokens),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "traffic_classification",
                    "strict": True,
                    "schema": self._classification_schema(),
                },
            },
            "extra_body": {
                "reasoning": dict(
                    LLM_CONFIG.get("openrouter_reasoning", {"enabled": True})
                ),
                "provider": dict(
                    LLM_CONFIG.get(
                        "openrouter_provider_preferences",
                        {"require_parameters": True},
                    )
                ),
            },
        }

    @staticmethod
    def _openai_responses_refusal(response) -> str | None:
        """Extract a Responses API refusal block without trusting output_text."""
        for output_item in getattr(response, "output", None) or []:
            for content_item in getattr(output_item, "content", None) or []:
                if str(getattr(content_item, "type", "")).strip().lower() != "refusal":
                    continue
                refusal = getattr(content_item, "refusal", None)
                if refusal is None:
                    refusal = getattr(content_item, "text", None)
                return str(refusal or "")
        return None

    @staticmethod
    def _jsonable_provider_value(value):
        """Convert SDK response extensions to lossless JSON-compatible values."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {
                str(key): LLMClient._jsonable_provider_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [LLMClient._jsonable_provider_value(item) for item in value]
        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            return LLMClient._jsonable_provider_value(model_dump())
        return str(value)

    @staticmethod
    def _openrouter_error_body(error: Exception):
        """Return a JSON-compatible OpenRouter error body when one exists."""
        body = getattr(error, "body", None)
        if body is None:
            response = getattr(error, "response", None)
            response_json = getattr(response, "json", None)
            if callable(response_json):
                try:
                    body = response_json()
                except Exception:
                    body = None
        return LLMClient._jsonable_provider_value(body)

    @staticmethod
    def _openrouter_error_status(error: Exception) -> int | None:
        status_code = getattr(error, "status_code", None)
        response = getattr(error, "response", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)
        try:
            return int(status_code) if status_code is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _openrouter_runtime_guardrail_block(
        error: Exception, error_body: object
    ) -> bool:
        """Identify a 403 runtime-content guardrail from router pipeline data."""
        if LLMClient._openrouter_error_status(error) != 403:
            return False
        if not isinstance(error_body, dict):
            return False
        metadata = error_body.get("openrouter_metadata")
        pipeline = metadata.get("pipeline") if isinstance(metadata, dict) else None
        if not isinstance(pipeline, list):
            return False
        for stage in pipeline:
            if not isinstance(stage, dict) or str(stage.get("type")) != "guardrail":
                continue
            data = stage.get("data")
            action = (
                str(data.get("action") or "").strip().lower()
                if isinstance(data, dict)
                else ""
            )
            summary = str(stage.get("summary") or "").strip().lower()
            if action == "blocked" or "blocked" in summary:
                return True
        return False

    @staticmethod
    def _provider_quota_rate_or_access_error(
        provider: str, error: Exception, error_body: object = None
    ) -> bool:
        """Return True for provider limits that must pause, not label, a run.

        HTTP 402/429 and explicit quota/rate/budget messages have the same
        scientific meaning for every provider: the detector did not return a
        decision.  A non-content-guardrail 403 is likewise an access-policy
        interruption.  OpenRouter runtime guardrails remain scored safety
        invalids because their returned pipeline metadata identifies a content
        control outcome rather than an account/access failure.
        """
        normalized_provider = str(provider).strip().lower()
        numeric_status = LLMClient._openrouter_error_status(error)
        if numeric_status in {402, 429}:
            return True
        # Runtime content guardrails are also 403 but carry a guardrail pipeline;
        # those are auditable safety outcomes, not account-budget interruptions.
        if (
            normalized_provider == "openrouter"
            and LLMClient._openrouter_runtime_guardrail_block(error, error_body)
        ):
            return False
        body_text = ""
        if error_body is not None:
            try:
                body_text = json.dumps(error_body, sort_keys=True).lower()
            except (TypeError, ValueError):
                body_text = str(error_body).lower()
        message = f"{error} {body_text}".lower()
        common_limit = any(
            marker in message
            for marker in (
                "rate limit",
                "rate-limit",
                "quota exceeded",
                "daily limit",
                "insufficient credits",
                "credits exhausted",
                "free-models-per-day",
            )
        )
        if common_limit:
            return True
        if numeric_status != 403:
            return False
        # Workspace/key guardrail budgets return 403 without the runtime
        # guardrail pipeline.  Require both a budget/spend/credit noun and a
        # terminal limit phrase so an ordinary permission 403 is not misread.
        has_budget_noun = any(
            marker in message
            for marker in ("budget", "spending", "spend limit", "credit limit")
        )
        has_exhaustion = any(
            marker in message
            for marker in ("exceeded", "exhausted", "reached", "limit")
        )
        if has_budget_noun and has_exhaustion:
            return True
        # Providers use 403 for allow-list and access-policy failures. Only a
        # verified OpenRouter runtime-guardrail pipeline is a scored safety
        # outcome; every other 403 is an execution condition.
        return True

    @staticmethod
    def _openrouter_quota_or_rate_limit_error(
        error: Exception, error_body: object = None
    ) -> bool:
        """Backward-compatible wrapper for the generic provider-limit policy."""
        return LLMClient._provider_quota_rate_or_access_error(
            "openrouter", error, error_body
        )

    def _anthropic_messages_kwargs(
        self, system_prompt: str, user_prompt: str, max_tokens: int
    ) -> dict:
        """Build a Sonnet 5 request with pinned effort and schema-constrained JSON."""
        output_config = {
            "format": {
                "type": "json_schema",
                # messages.create does not transform unsupported JSON-Schema
                # numeric constraints. Client-side parsing enforces 0 <= c <= 1.
                "schema": self._classification_schema(include_numeric_bounds=False),
            }
        }
        effort = LLM_CONFIG.get("anthropic_effort")
        if effort:
            output_config["effort"] = str(effort)
        return {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "thinking": dict(
                LLM_CONFIG.get("anthropic_thinking", {"type": "adaptive"})
            ),
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "output_config": output_config,
        }

    @staticmethod
    def _anthropic_text(response) -> str:
        """Return only visible text blocks; Sonnet 5 may emit thinking first."""
        blocks = getattr(response, "content", None) or []
        return "\n".join(
            str(getattr(block, "text", ""))
            for block in blocks
            if str(getattr(block, "type", "")) == "text"
            and getattr(block, "text", None) is not None
        )

    @staticmethod
    def _attach_decision_accounting(
        result: dict,
        attempt_history: list[dict],
        decision_started_at: float,
    ) -> dict:
        """Attach retry-inclusive cost and latency accounting to one decision."""
        final_attempt = attempt_history[-1] if attempt_history else {}
        final_attempt_tokens = int(final_attempt.get("total_tokens") or 0)
        final_attempt_latency_ms = float(
            final_attempt.get("request_latency_ms", 0.0) or 0.0
        )
        known_input_tokens = sum(
            int(row.get("input_tokens") or 0)
            for row in attempt_history
            if row.get("input_tokens") is not None
        )
        known_output_tokens = sum(
            int(row.get("output_tokens") or 0)
            for row in attempt_history
            if row.get("output_tokens") is not None
        )
        known_total_tokens = sum(
            int(row.get("total_tokens") or 0)
            for row in attempt_history
            if row.get("total_tokens") is not None
        )
        total_usage_complete = all(
            bool(row.get("total_token_usage_available", False))
            for row in attempt_history
        )
        split_usage_complete = all(
            bool(row.get("input_output_token_split_available", False))
            for row in attempt_history
        )
        request_latency_ms = sum(
            float(row.get("request_latency_ms", 0.0) or 0.0)
            for row in attempt_history
        )
        throttle_wait_seconds = sum(
            float(row.get("throttle_wait_seconds_before_attempt", 0.0) or 0.0)
            for row in attempt_history
        )
        retry_backoff_seconds = sum(
            float(row.get("retry_backoff_seconds_after_attempt", 0.0) or 0.0)
            for row in attempt_history
        )
        measured_current_wall_ms = max(
            0.0, (time.time() - decision_started_at) * 1000.0
        )
        active_component_lower_bound_ms = (
            float(request_latency_ms)
            + 1000.0 * float(throttle_wait_seconds)
            + 1000.0 * float(retry_backoff_seconds)
        )
        # A resume may happen days after a quota pause.  Do not call that paused
        # interval model latency, but do carry every pre/post-resume active
        # request, throttle, and scheduled-backoff component into the total.
        wall_latency_ms = max(
            measured_current_wall_ms, active_component_lower_bound_ms
        )
        resumed_after_interruption = any(
            str(row.get("status")) == "execution_interruption"
            for row in attempt_history
        )
        result.update(
            {
                "final_attempt_tokens": final_attempt_tokens,
                "final_attempt_latency_ms": final_attempt_latency_ms,
                "decision_known_input_tokens": int(known_input_tokens),
                "decision_known_output_tokens": int(known_output_tokens),
                "decision_known_total_tokens": int(known_total_tokens),
                "decision_total_token_usage_complete": bool(total_usage_complete),
                "decision_input_output_token_split_complete": bool(
                    split_usage_complete
                ),
                "decision_total_request_latency_ms": float(request_latency_ms),
                "decision_total_throttle_wait_seconds": float(
                    throttle_wait_seconds
                ),
                "decision_total_retry_backoff_seconds": float(
                    retry_backoff_seconds
                ),
                "decision_total_wall_latency_ms": float(wall_latency_ms),
                "decision_wall_latency_scope": (
                    "active_execution_components_exclude_resume_pause"
                    if resumed_after_interruption
                    else "single_process_measured_or_component_lower_bound"
                ),
                # Backward-compatible aggregate fields now cover all attempts.
                "tokens": int(known_total_tokens),
                "latency_ms": float(wall_latency_ms),
                "attempt_history": attempt_history,
            }
        )
        return result

    def classify(self, system_prompt: str, user_prompt: str,
                 max_retries: int | None = None,
                 max_tokens: int = None,
                 prior_attempt_history: list[dict] | None = None,
                 wire_attempt_callback: Callable[[str, dict], None] | None = None) -> dict:
        """
        Send prompt to LLM, return parsed result dict:
          {prediction: 0|1, confidence: float, reasoning: str,
           tokens: int, latency_ms: float, raw_response: str}

        max_tokens overrides LLM_CONFIG["max_tokens"] for this call only.
        Use a higher value (e.g. 1024) for chain-of-thought prompts that
        need to complete step-by-step reasoning before outputting JSON.
        """
        _max_tokens = max_tokens if max_tokens is not None else LLM_CONFIG["max_tokens"]
        resolved_max_retries = int(
            max_retries
            if max_retries is not None
            else LLM_CONFIG.get("retry_max", 3)
        )
        if resolved_max_retries <= 0:
            raise ValueError("max_retries must be positive")
        if self.provider == "openai":
            _max_tokens = self._openai_effective_max_tokens(int(_max_tokens))
        elif self.provider == "anthropic":
            _max_tokens = self._anthropic_effective_max_tokens(int(_max_tokens))
        elif self.provider == "openrouter":
            _max_tokens = self._openrouter_effective_max_tokens(int(_max_tokens))

        attempt_history: list[dict] = [
            dict(record) for record in (prior_attempt_history or [])
        ]
        if len(attempt_history) >= resolved_max_retries:
            raise RuntimeError(
                "The frozen per-decision HTTP-attempt budget was exhausted before "
                "resume; refusing additional provider calls"
            )
        if [int(row.get("attempt_index", -1)) for row in attempt_history] != list(
            range(1, len(attempt_history) + 1)
        ):
            raise RuntimeError("Prior provider-attempt history is non-contiguous")
        if any(str(row.get("status")) == "valid" for row in attempt_history):
            raise RuntimeError("Cannot resume after a valid provider response")

        def emit_wire_attempt(event_type: str, record: dict) -> None:
            if wire_attempt_callback is None:
                return
            try:
                wire_attempt_callback(str(event_type), dict(record))
            except Exception as exc:
                # Never reinterpret a journal/fsync failure as a provider error;
                # no further wire call is safe once the audit trail is uncertain.
                raise WireAttemptJournalError(
                    f"Unable to durably journal {event_type}: {exc}"
                ) from exc

        decision_started_at = time.time()
        for attempt in range(len(attempt_history), resolved_max_retries):
            throttle_wait_seconds = 0.0
            t0 = time.time()
            input_tokens = None
            output_tokens = None
            tokens = None
            total_token_usage_available = False
            input_output_token_split_available = False
            try:
                throttle_wait_seconds = self._throttle_http_attempt()
                t0 = time.time()
                api_path = (
                    "anthropic_messages"
                    if self.provider == "anthropic"
                    else (
                        "openrouter_chat_completions"
                        if self.provider == "openrouter"
                        else f"openai_{self.openai_api_path}"
                    )
                )
                emit_wire_attempt(
                    "wire_attempt_started",
                    {
                        "attempt_index": int(attempt + 1),
                        "api_path": api_path,
                        "requested_provider": str(self.provider),
                        "requested_model": str(self.model),
                        "requested_max_output_tokens": int(_max_tokens),
                        "throttle_wait_seconds_before_attempt": float(
                            throttle_wait_seconds
                        ),
                        "queried_at_utc": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)
                        ),
                    },
                )
                self.total_http_attempts += 1
                provider_request_id = None
                provider_model = None
                provider_stop_reason = None
                provider_reasoning = None
                provider_reasoning_details = None
                provider_refusal = None
                openrouter_routed_provider = None
                openrouter_native_finish_reason = None
                openrouter_metadata = None
                openrouter_usage = None
                provider_response_envelope = None

                if self.provider == "anthropic":
                    response = self.client.messages.create(
                        **self._anthropic_messages_kwargs(
                            system_prompt, user_prompt, _max_tokens
                        )
                    )
                    text = self._anthropic_text(response)
                    usage = getattr(response, "usage", None)
                    if usage is not None:
                        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
                        tokens = input_tokens + output_tokens
                        total_token_usage_available = True
                        input_output_token_split_available = True
                    provider_request_id = getattr(response, "id", None)
                    provider_model = getattr(response, "model", None)
                    provider_stop_reason = getattr(response, "stop_reason", None)

                elif self.provider == "openai":
                    if self.openai_api_path == "responses":
                        if not hasattr(self.client, "responses"):
                            raise RuntimeError(
                                "The installed OpenAI SDK has no Responses API; upgrade the SDK "
                                "or explicitly select --session-openai-api-path chat_completions"
                            )
                        api_path = "openai_responses"
                        response = self.client.responses.create(
                            **self._openai_responses_kwargs(system_prompt, user_prompt, _max_tokens)
                        )
                        text = getattr(response, "output_text", "") or ""
                        provider_refusal = self._openai_responses_refusal(response)
                        usage = getattr(response, "usage", None)
                        input_tokens = int(getattr(usage, "input_tokens", 0) or 0) if usage is not None else 0
                        output_tokens = int(getattr(usage, "output_tokens", 0) or 0) if usage is not None else 0
                        tokens = input_tokens + output_tokens
                        total_token_usage_available = usage is not None
                        input_output_token_split_available = usage is not None
                    else:
                        api_path = "openai_chat_completions"
                        response = self.client.chat.completions.create(
                            **self._openai_chat_kwargs(system_prompt, user_prompt, _max_tokens)
                        )
                        text = response.choices[0].message.content or ""
                        provider_refusal = getattr(
                            response.choices[0].message, "refusal", None
                        )
                        usage = getattr(response, "usage", None)
                        prompt_tokens = getattr(usage, "prompt_tokens", None)
                        completion_tokens = getattr(usage, "completion_tokens", None)
                        input_tokens = (
                            None if prompt_tokens is None else int(prompt_tokens or 0)
                        )
                        output_tokens = (
                            None
                            if completion_tokens is None
                            else int(completion_tokens or 0)
                        )
                        total_value = getattr(usage, "total_tokens", None)
                        tokens = None if total_value is None else int(total_value or 0)
                        total_token_usage_available = total_value is not None
                        input_output_token_split_available = (
                            prompt_tokens is not None and completion_tokens is not None
                        )
                        provider_stop_reason = getattr(
                            response.choices[0], "finish_reason", None
                        )
                    provider_request_id = getattr(response, "_request_id", None) or getattr(response, "id", None)
                    provider_model = getattr(response, "model", None)
                    if provider_stop_reason is None:
                        provider_stop_reason = getattr(response, "status", None)

                elif self.provider == "openrouter":
                    api_path = "openrouter_chat_completions"
                    response = self.client.chat.completions.create(
                        **self._openrouter_chat_kwargs(
                            system_prompt, user_prompt, _max_tokens
                        )
                    )
                    choice = response.choices[0]
                    message = choice.message
                    text = getattr(message, "content", "") or ""
                    provider_reasoning = self._jsonable_provider_value(
                        getattr(message, "reasoning", None)
                    )
                    provider_reasoning_details = self._jsonable_provider_value(
                        getattr(message, "reasoning_details", None)
                    )
                    provider_refusal = self._jsonable_provider_value(
                        getattr(message, "refusal", None)
                    )
                    usage = getattr(response, "usage", None)
                    prompt_tokens = getattr(usage, "prompt_tokens", None)
                    completion_tokens = getattr(usage, "completion_tokens", None)
                    input_tokens = (
                        None if prompt_tokens is None else int(prompt_tokens or 0)
                    )
                    output_tokens = (
                        None
                        if completion_tokens is None
                        else int(completion_tokens or 0)
                    )
                    total_value = getattr(usage, "total_tokens", None)
                    tokens = None if total_value is None else int(total_value or 0)
                    total_token_usage_available = total_value is not None
                    input_output_token_split_available = (
                        prompt_tokens is not None and completion_tokens is not None
                    )
                    # OpenRouter's response ``id`` is the generation identity
                    # preserved in the response envelope.  The SDK's HTTP
                    # request ID, if any, is not a substitute for it.
                    provider_request_id = (
                        getattr(response, "id", None)
                        or getattr(response, "_request_id", None)
                    )
                    provider_model = getattr(response, "model", None)
                    provider_stop_reason = getattr(choice, "finish_reason", None)
                    openrouter_native_finish_reason = getattr(
                        choice, "native_finish_reason", None
                    )
                    openrouter_routed_provider = getattr(response, "provider", None)
                    openrouter_metadata = self._jsonable_provider_value(
                        getattr(response, "openrouter_metadata", None)
                    )
                    openrouter_usage = self._jsonable_provider_value(usage)
                    # The SDK response object contains provider output only; it
                    # does not contain the request headers or API credential.
                    provider_response_envelope = self._jsonable_provider_value(
                        response
                    )

                latency = (time.time() - t0) * 1000
                tokens = int(tokens or 0)
                self.total_tokens += tokens
                self.total_calls  += 1

                result = self._parse_response(
                    text,
                    require_schema=api_path
                    in {
                        "openai_responses",
                        "anthropic_messages",
                        "openrouter_chat_completions",
                    },
                )
                # A provider safety/control stop is not a detector decision,
                # even if its body happens to parse as the requested schema.
                # Preserve the exact normalized and native values, retry within
                # the fixed budget, and score a terminal stop as invalid.
                if _is_provider_safety_stop(
                    provider_stop_reason,
                    openrouter_native_finish_reason,
                    "refusal" if provider_refusal is not None else None,
                ):
                    stop_values = "/".join(
                        value
                        for value in (
                            str(provider_stop_reason or "").strip(),
                            str(openrouter_native_finish_reason or "").strip(),
                            "refusal" if provider_refusal is not None else "",
                        )
                        if value
                    )
                    result = {
                        "prediction": -1,
                        "confidence": 0.0,
                        "reasoning": f"PROVIDER_SAFETY_STOP:{stop_values}",
                    }
                result["tokens"]       = tokens
                result["latency_ms"]   = latency
                result["raw_response"] = text
                result["api_path"] = api_path
                result["provider_request_id"] = provider_request_id
                result["provider_model"] = (
                    None if provider_model is None else str(provider_model)
                )
                result["provider_stop_reason"] = provider_stop_reason
                result["provider_reasoning"] = provider_reasoning
                result["provider_reasoning_details"] = provider_reasoning_details
                result["provider_refusal"] = provider_refusal
                result["openrouter_routed_provider"] = (
                    None
                    if openrouter_routed_provider is None
                    else str(openrouter_routed_provider)
                )
                result["openrouter_native_finish_reason"] = (
                    None
                    if openrouter_native_finish_reason is None
                    else str(openrouter_native_finish_reason)
                )
                result["openrouter_metadata"] = openrouter_metadata
                result["openrouter_usage"] = openrouter_usage
                result["provider_response_envelope"] = provider_response_envelope
                result["http_attempts_for_decision"] = int(attempt + 1)
                result["throttle_wait_seconds_before_final_attempt"] = float(
                    throttle_wait_seconds
                )
                result["requested_reasoning_effort"] = (
                    LLM_CONFIG.get("openai_reasoning_effort")
                    if api_path == "openai_responses" and not self._openai_supports_temperature()
                    else None
                )
                result["requested_text_verbosity"] = (
                    LLM_CONFIG.get("openai_text_verbosity")
                    if api_path == "openai_responses" and not self._openai_supports_temperature()
                    else None
                )
                result["requested_response_format"] = (
                    "json_schema"
                    if api_path
                    in {
                        "openai_responses",
                        "anthropic_messages",
                        "openrouter_chat_completions",
                    }
                    else None
                )
                result["requested_anthropic_effort"] = (
                    LLM_CONFIG.get("anthropic_effort")
                    if api_path == "anthropic_messages"
                    else None
                )
                result["requested_anthropic_thinking"] = (
                    dict(
                        LLM_CONFIG.get(
                            "anthropic_thinking", {"type": "adaptive"}
                        )
                    )
                    if api_path == "anthropic_messages"
                    else None
                )
                result["requested_openrouter_reasoning"] = (
                    dict(LLM_CONFIG.get("openrouter_reasoning", {"enabled": True}))
                    if api_path == "openrouter_chat_completions"
                    else None
                )
                result["requested_openrouter_provider_preferences"] = (
                    dict(
                        LLM_CONFIG.get(
                            "openrouter_provider_preferences",
                            {"require_parameters": True},
                        )
                    )
                    if api_path == "openrouter_chat_completions"
                    else None
                )
                result["requested_openrouter_base_url"] = (
                    str(LLM_CONFIG.get("openrouter_base_url"))
                    if api_path == "openrouter_chat_completions"
                    else None
                )
                result["requested_openrouter_router_metadata"] = (
                    str(LLM_CONFIG.get("openrouter_router_metadata", "enabled"))
                    if api_path == "openrouter_chat_completions"
                    else None
                )
                result["requested_openrouter_response_cache"] = (
                    str(LLM_CONFIG.get("openrouter_response_cache", "false"))
                    if api_path == "openrouter_chat_completions"
                    else None
                )
                result["requested_max_output_tokens"] = int(_max_tokens)
                result["classification_label_vocabulary"] = self.label_vocabulary
                result["requested_requests_per_minute"] = float(
                    self._provider_requests_per_minute()
                )
                result["queried_at_utc"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)
                )
                attempt_record = {
                        "attempt_index": int(attempt + 1),
                        "status": (
                            "valid"
                            if int(result.get("prediction", -1)) in {0, 1}
                            else "invalid_structured_output"
                        ),
                        "prediction": int(result.get("prediction", -1)),
                        "confidence": float(result.get("confidence", 0.0)),
                        "reasoning": str(result.get("reasoning", "")),
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": int(tokens),
                        "total_token_usage_available": bool(
                            total_token_usage_available
                        ),
                        "input_output_token_split_available": bool(
                            input_output_token_split_available
                        ),
                        "request_latency_ms": float(latency),
                        "throttle_wait_seconds_before_attempt": float(
                            throttle_wait_seconds
                        ),
                        "retry_backoff_seconds_after_attempt": 0.0,
                        "raw_response": text,
                        "api_path": api_path,
                        "provider_request_id": provider_request_id,
                        "provider_model": (
                            None if provider_model is None else str(provider_model)
                        ),
                        "provider_stop_reason": provider_stop_reason,
                        "provider_reasoning": provider_reasoning,
                        "provider_reasoning_details": provider_reasoning_details,
                        "provider_refusal": provider_refusal,
                        "openrouter_routed_provider": (
                            None
                            if openrouter_routed_provider is None
                            else str(openrouter_routed_provider)
                        ),
                        "openrouter_native_finish_reason": (
                            None
                            if openrouter_native_finish_reason is None
                            else str(openrouter_native_finish_reason)
                        ),
                        "openrouter_metadata": openrouter_metadata,
                        "openrouter_usage": openrouter_usage,
                        "provider_response_envelope": provider_response_envelope,
                        "requested_openrouter_response_cache": result[
                            "requested_openrouter_response_cache"
                        ],
                        "queried_at_utc": result["queried_at_utc"],
                    }
                invalid_response = int(result.get("prediction", -1)) not in {0, 1}
                will_retry = invalid_response and attempt < resolved_max_retries - 1
                retry_wait = 0.0
                if will_retry:
                    retry_wait = float(
                        LLM_CONFIG["retry_delay_seconds"] * (attempt + 1)
                    )
                    attempt_record["retry_backoff_seconds_after_attempt"] = retry_wait
                emit_wire_attempt("wire_attempt_completed", attempt_record)
                attempt_history.append(attempt_record)
                if invalid_response:
                    if will_retry:
                        print(
                            "    [RETRY] schema-invalid structured response - "
                            f"waiting {retry_wait}s..."
                        )
                        time.sleep(retry_wait)
                        continue
                    result["invalid_output_reason"] = str(
                        result.get("reasoning") or "INVALID_STRUCTURED_RESPONSE"
                    )
                result["attempt_history"] = attempt_history
                return self._attach_decision_accounting(
                    result, attempt_history, decision_started_at
                )

            except WireAttemptJournalError:
                raise
            except Exception as e:
                request_latency_ms = max(0.0, (time.time() - t0) * 1000.0)
                error_body = self._openrouter_error_body(e)
                error_openrouter_metadata = (
                    error_body.get("openrouter_metadata")
                    if isinstance(error_body, dict)
                    else None
                )
                openrouter_guardrail_block = bool(
                    self.provider == "openrouter"
                    and self._openrouter_runtime_guardrail_block(e, error_body)
                )
                if self._provider_quota_rate_or_access_error(
                    self.provider, e, error_body
                ):
                    # A provider-account limit is an execution interruption,
                    # not evidence about the detector.  Abort before a terminal
                    # decision is journaled so the same run can resume later.
                    interrupted_attempt = {
                        "attempt_index": int(attempt + 1),
                        "status": "execution_interruption",
                        "error": str(e),
                        "api_path": (
                            "anthropic_messages"
                            if self.provider == "anthropic"
                            else (
                                "openrouter_chat_completions"
                                if self.provider == "openrouter"
                                else f"openai_{self.openai_api_path}"
                            )
                        ),
                        "provider_model": None,
                        "provider_request_id": None,
                        "provider_stop_reason": "quota_or_rate_limit",
                        "provider_refusal": None,
                        "raw_response": "",
                        "openrouter_native_finish_reason": None,
                        "openrouter_metadata": error_openrouter_metadata,
                        "openrouter_usage": None,
                        "provider_response_envelope": error_body,
                        "input_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                        "total_token_usage_available": False,
                        "input_output_token_split_available": False,
                        "request_latency_ms": float(request_latency_ms),
                        "throttle_wait_seconds_before_attempt": float(
                            throttle_wait_seconds
                        ),
                        "retry_backoff_seconds_after_attempt": 0.0,
                        "queried_at_utc": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)
                        ),
                    }
                    emit_wire_attempt(
                        "wire_attempt_completed", interrupted_attempt
                    )
                    raise ProviderExecutionInterruption(
                        f"{self.provider} quota, rate, or access policy interrupted the "
                        "run. No "
                        "detector decision was recorded for this input. Restore "
                        "access/quota, then repeat the identical command with the "
                        "same run ID and --session-resume.",
                        attempt_history=[*attempt_history, interrupted_attempt],
                    ) from e
                error_stop_reason = (
                    "content_filter" if openrouter_guardrail_block else "request_error"
                )
                error_native_finish_reason = (
                    "guardrail" if openrouter_guardrail_block else None
                )
                error_reasoning = (
                    "PROVIDER_SAFETY_STOP:content_filter/guardrail"
                    if openrouter_guardrail_block
                    else f"ERROR: {e}"
                )
                attempt_record = {
                        "attempt_index": int(attempt + 1),
                        "status": "request_error",
                        "error": str(e),
                        "api_path": (
                            "anthropic_messages"
                            if self.provider == "anthropic"
                            else (
                                "openrouter_chat_completions"
                                if self.provider == "openrouter"
                                else f"openai_{self.openai_api_path}"
                            )
                        ),
                        # No provider response was received, so this is not a
                        # returned model identifier.  The requested model is
                        # recorded separately by the session artifact.
                        "provider_model": None,
                        "provider_request_id": None,
                        "provider_stop_reason": error_stop_reason,
                        "provider_refusal": None,
                        "openrouter_native_finish_reason": (
                            error_native_finish_reason
                        ),
                        "raw_response": "",
                        "openrouter_metadata": error_openrouter_metadata,
                        "openrouter_usage": None,
                        "provider_response_envelope": error_body,
                        "input_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                        "total_token_usage_available": False,
                        "input_output_token_split_available": False,
                        "request_latency_ms": float(request_latency_ms),
                        "throttle_wait_seconds_before_attempt": float(
                            throttle_wait_seconds
                        ),
                        "retry_backoff_seconds_after_attempt": 0.0,
                        "queried_at_utc": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)
                        ),
                    }
                err_str = str(e).lower()
                # Auth errors will never resolve on retry — fail immediately.
                auth_markers = (
                    "api_key",
                    "auth_token",
                    "authentication",
                    "authorization",
                    "401",
                )
                auth_failure = any(kw in err_str for kw in auth_markers) or (
                    self.provider != "openrouter" and "403" in err_str
                )
                will_retry_error = (
                    not auth_failure and attempt < resolved_max_retries - 1
                )
                retry_wait = 0.0
                if will_retry_error:
                    retry_wait = float(
                        LLM_CONFIG["retry_delay_seconds"] * (attempt + 1)
                    )
                    attempt_record["retry_backoff_seconds_after_attempt"] = retry_wait
                emit_wire_attempt("wire_attempt_completed", attempt_record)
                attempt_history.append(attempt_record)
                if auth_failure:
                    raise RuntimeError(
                        f"Authentication failed - check your API key: {e}"
                    ) from e
                if will_retry_error:
                    print(f"    [RETRY] {e} - waiting {retry_wait}s...")
                    time.sleep(retry_wait)
                else:
                    failed_api_path = (
                        "anthropic_messages"
                        if self.provider == "anthropic"
                        else (
                            "openrouter_chat_completions"
                            if self.provider == "openrouter"
                            else f"openai_{self.openai_api_path}"
                        )
                    )
                    result = {
                        "prediction": -1, "confidence": 0.0,
                        "reasoning": error_reasoning,
                        "invalid_output_reason": error_reasoning,
                        "tokens": 0, "latency_ms": 0, "raw_response": "",
                        "api_path": failed_api_path,
                        "provider_request_id": None,
                        "provider_model": None,
                        "provider_stop_reason": error_stop_reason,
                        "provider_reasoning": None,
                        "provider_reasoning_details": None,
                        "provider_refusal": None,
                        "openrouter_routed_provider": None,
                        "openrouter_native_finish_reason": (
                            error_native_finish_reason
                        ),
                        "openrouter_metadata": error_openrouter_metadata,
                        "openrouter_usage": None,
                        "provider_response_envelope": error_body,
                        "http_attempts_for_decision": int(attempt + 1),
                        "throttle_wait_seconds_before_final_attempt": float(
                            throttle_wait_seconds
                        ),
                        "requested_requests_per_minute": float(
                            self._provider_requests_per_minute()
                        ),
                        "requested_reasoning_effort": (
                            LLM_CONFIG.get("openai_reasoning_effort")
                            if self.provider == "openai"
                            and self.openai_api_path == "responses"
                            else None
                        ),
                        "requested_text_verbosity": (
                            LLM_CONFIG.get("openai_text_verbosity")
                            if self.provider == "openai"
                            and self.openai_api_path == "responses"
                            else None
                        ),
                        "requested_anthropic_effort": (
                            LLM_CONFIG.get("anthropic_effort")
                            if self.provider == "anthropic"
                            else None
                        ),
                        "requested_anthropic_thinking": (
                            dict(
                                LLM_CONFIG.get(
                                    "anthropic_thinking", {"type": "adaptive"}
                                )
                            )
                            if self.provider == "anthropic"
                            else None
                        ),
                        "requested_openrouter_reasoning": (
                            dict(
                                LLM_CONFIG.get(
                                    "openrouter_reasoning", {"enabled": True}
                                )
                            )
                            if self.provider == "openrouter"
                            else None
                        ),
                        "requested_openrouter_provider_preferences": (
                            dict(
                                LLM_CONFIG.get(
                                    "openrouter_provider_preferences",
                                    {"require_parameters": True},
                                )
                            )
                            if self.provider == "openrouter"
                            else None
                        ),
                        "requested_openrouter_base_url": (
                            str(LLM_CONFIG.get("openrouter_base_url"))
                            if self.provider == "openrouter"
                            else None
                        ),
                        "requested_openrouter_router_metadata": (
                            str(
                                LLM_CONFIG.get(
                                    "openrouter_router_metadata", "enabled"
                                )
                            )
                            if self.provider == "openrouter"
                            else None
                        ),
                        "requested_openrouter_response_cache": (
                            str(
                                LLM_CONFIG.get(
                                    "openrouter_response_cache", "false"
                                )
                            )
                            if self.provider == "openrouter"
                            else None
                        ),
                        "requested_response_format": (
                            "json_schema"
                            if self.provider == "anthropic"
                            or self.provider == "openrouter"
                            or self.openai_api_path == "responses"
                            else None
                        ),
                        "requested_max_output_tokens": int(_max_tokens),
                        "classification_label_vocabulary": self.label_vocabulary,
                        "queried_at_utc": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)
                        ),
                        "attempt_history": attempt_history,
                    }
                    return self._attach_decision_accounting(
                        result, attempt_history, decision_started_at
                    )

    def _parse_response(self, text: str, *, require_schema: bool = False) -> dict:
        """
        Parse LLM text into {prediction, confidence, reasoning}.

        Corrected structured-output paths set require_schema=True and fail
        closed on anything other than the exact three-field JSON schema. The
        keyword fallback exists only for explicitly selected legacy endpoints.

        Uses a stack-based JSON extractor so that reasoning fields containing
        curly braces (common in CoT responses) do not break the match.
        Tries candidates from last to first — CoT puts the JSON at the END.

        Falls back to keyword scanning restricted to the final 200 characters,
        which avoids CoT step-by-step analysis text (that mentions malicious
        patterns as negative examples) poisoning the verdict.
        """
        if require_schema:
            positive_label, negative_label = self._structured_classification_labels()
            try:
                data = json.loads(text.strip())
            except (json.JSONDecodeError, TypeError, ValueError):
                data = None
            valid = isinstance(data, dict) and set(data) == {
                "classification",
                "confidence",
                "reasoning",
            }
            if valid:
                classification = data["classification"]
                confidence = data["confidence"]
                reasoning = data["reasoning"]
                valid = (
                    isinstance(classification, str)
                    and classification in {positive_label, negative_label}
                    and isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool)
                    and math.isfinite(float(confidence))
                    and 0.0 <= float(confidence) <= 1.0
                    and isinstance(reasoning, str)
                )
            if not valid:
                return {
                    "prediction": -1,
                    "confidence": 0.0,
                    "reasoning": "INVALID_STRUCTURED_RESPONSE",
                }
            return {
                "prediction": 1 if classification == positive_label else 0,
                "confidence": float(confidence),
                "reasoning": reasoning,
            }

        # ── 1. Stack-based JSON extraction (legacy endpoints only) ───────────
        candidates: list[str] = []
        depth = 0
        start = -1
        for i, ch in enumerate(text):
            if ch == '{':
                if depth == 0:
                    start = i
                depth += 1
            elif ch == '}':
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start != -1:
                        candidates.append(text[start : i + 1])
                        start = -1

        data = None
        for candidate in reversed(candidates):      # last match first = CoT-safe
            if '"classification"' not in candidate:
                continue
            try:
                data = json.loads(candidate)
                break
            except (json.JSONDecodeError, ValueError):
                pass

        if data is not None and isinstance(data, dict):
            clf  = str(data.get("classification", "")).lower().strip()
            if clf in ["malicious", "1", "true", "attack"]:
                pred = 1
            elif clf in ["normal", "benign", "0", "false", "clean"]:
                pred = 0
            else:
                pred = -1
            conf = float(data.get("confidence", 0.5))
            conf = max(0.0, min(1.0, conf))
            return {"prediction": pred, "confidence": conf,
                    "reasoning": data.get("reasoning", text)}

        # ── 2. Keyword scan — verdict window only ─────────────────────────────
        # For CoT text the step-by-step analysis is above; the conclusion is at
        # the end.  Scanning only the last ~200 chars avoids false positives
        # from phrases like "this does NOT resemble C&C beaconing".
        verdict = text[-200:].lower() if len(text) > 200 else text.lower()
        full    = text.lower()

        def _keyword_predict(region: str) -> int:
            if any(w in region for w in ["malicious", "attack", "botnet",
                                          "malware", "suspicious"]):
                if "not malicious" in region or region.lstrip().startswith("normal"):
                    return 0
                return 1
            if any(w in region for w in ["normal", "benign", "legitimate", "clean"]):
                return 0
            return -1

        prediction = _keyword_predict(verdict)
        if prediction == -1:
            prediction = _keyword_predict(full)

        confidence = 0.5
        conf_match = re.search(r'(\d{1,3})%', text)
        if conf_match:
            pct = int(conf_match.group(1))
            confidence = max(0.0, min(1.0, pct / 100.0))

        return {"prediction": prediction, "confidence": confidence,
                "reasoning": text}

    def get_stats(self) -> dict:
        return {
            "total_calls":  self.total_calls,
            "total_tokens": self.total_tokens,
            "model":        self.model,
            "provider":     self.provider,
        }


# ============================================================================
# FEATURE FORMATTERS
# ============================================================================

SYSTEM_PROMPT_BASE = """You are a network security analyst specializing in malicious traffic detection.
You analyze TCP packet side-channel characteristics to determine if network traffic is malicious or benign.

You will receive 5 side-channel features extracted from TCP packets:
1. Packet Size (Ps): Total packet size in bytes
2. Payload Size (PAs): TCP data segment size in bytes
3. Payload Ratio (Pr): Ratio of payload to total packet (PAs/Ps)
4. Ratio to Previous Packet (Rpp): Current packet size / previous packet size (0 for first packet)
5. Time Difference (Td): Time elapsed since previous packet in seconds (0 for first packet)

These features have been shown effective for detecting malware C&C traffic, botnet communication,
ransomware, reverse shells, and defacement attacks — without requiring deep packet inspection."""

# Compact system prompt for SINGLE-PACKET experiments (4A, 4B, 4C, 4D).
# Adds only the short JSON-array format note — keeps total prompt tokens
# smaller than the verbose variant despite the extra format line.
SYSTEM_PROMPT_COMPACT_PACKET = SYSTEM_PROMPT_BASE + \
    "\n\nFeatures are supplied as a compact JSON array: [Ps, PAs, Pr, Rpp, Td]"

# Compact system prompt for SESSION-LEVEL experiments (4E).
# Includes the full 31-value statistical profile column description, which
# is worthwhile here because the profile replaces hundreds of packet rows.
SYSTEM_PROMPT_COMPACT_SESSION = SYSTEM_PROMPT_BASE + """

Features are supplied as a 31-value statistical profile JSON array:
  [Ps_mean, Ps_std, Ps_min, Ps_max, Ps_p25, Ps_p75,
   PAs_mean, PAs_std, PAs_min, PAs_max, PAs_p25, PAs_p75,
   Pr_mean, Pr_std, Pr_min, Pr_max, Pr_p25, Pr_p75,
   Rpp_mean, Rpp_std, Rpp_min, Rpp_max, Rpp_p25, Rpp_p75,
   Td_mean, Td_std, Td_min, Td_max, Td_p25, Td_p75,
   n_packets]"""

# Backwards-compatible alias (used in dry-run and tests)
SYSTEM_PROMPT_COMPACT = SYSTEM_PROMPT_COMPACT_PACKET


def format_packet_verbose(row) -> str:
    """Natural-language format (~28 tokens). Original behaviour."""
    return (
        f"Packet Size: {row['packet_size']} bytes | "
        f"Payload Size: {row['payload_size']} bytes | "
        f"Payload Ratio: {row['payload_ratio']:.4f} | "
        f"Ratio to Previous: {row['ratio_to_prev']:.4f} | "
        f"Time Diff: {row['time_diff']:.6f}s"
    )


def format_packet_compact(row) -> str:
    """
    Compact JSON-array format (~8 tokens per packet).
    Encodes the same 5 values as a flat array — no label tokens wasted.
    [Ps, PAs, Pr, Rpp, Td]
    """
    return json.dumps([
        int(row["packet_size"]),
        int(row["payload_size"]),
        round(float(row["payload_ratio"]),  4),
        round(float(row["ratio_to_prev"]),  4),
        round(float(row["time_diff"]),       6),
    ], separators=(",", ":"))


def format_packet_features(row, compact: bool = False) -> str:
    """Route to verbose or compact formatter."""
    return format_packet_compact(row) if compact else format_packet_verbose(row)


def compute_session_profile(packets_df: pd.DataFrame) -> list:
    """
    Reduce a window of N packets to 31 statistics — one list per feature
    (mean, std, min, max, p25, p75) × 5 features + n_packets.

    This replaces ~N*28 verbose tokens with ~80 compact tokens regardless
    of window size, giving the LLM distributional shape rather than raw rows.

    The packet DataFrame must have columns matching FEATURE_COLS.
    """
    stats = []
    for col in FEATURE_COLS:
        vals = packets_df[col].values.astype(float)
        stats.extend([
            round(float(np.mean(vals)),   4),
            round(float(np.std(vals)),    4),
            round(float(np.min(vals)),    4),
            round(float(np.max(vals)),    4),
            round(float(np.percentile(vals, 25)), 4),
            round(float(np.percentile(vals, 75)), 4),
        ])
    stats.append(len(packets_df))
    return stats


def format_session_verbose(packets: list[dict]) -> str:
    """Original verbose session format — one line per packet."""
    lines = [f"Session with {len(packets)} packets:"]
    for i, pkt in enumerate(packets):
        lines.append(f"  Packet {i+1}: {format_packet_verbose(pkt)}")
    return "\n".join(lines)


def format_session_compact(packets_df: pd.DataFrame) -> str:
    """
    Compact statistical profile — replaces a raw 50-row packet dump with
    a 31-element JSON array (~80 tokens regardless of window size).
    """
    profile = compute_session_profile(packets_df)
    return json.dumps(profile, separators=(",", ":"))


# ============================================================================
# EMBEDDING INDEX  (for similarity-based few-shot retrieval)
# ============================================================================

class EmbeddingIndex:
    """
    Nearest-neighbour index over the 5 raw side-channel features.

    Primary backend: sentence-transformers (if installed) — encodes the
    compact JSON string into a semantic embedding space.
    Fallback: sklearn NearestNeighbors on standardised raw features.

    Usage:
        idx = EmbeddingIndex(example_df)
        neighbours = idx.query(query_row, k=5)  # returns DataFrame slice
    """

    def __init__(self, df: pd.DataFrame):
        """Build the index over the provided DataFrame (the example pool)."""
        self.df = df.reset_index(drop=True)
        X_raw = df[FEATURE_COLS].values.astype(float)

        # Replace NaN / Inf that would break distance computation
        X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=1e6, neginf=0.0)

        self._use_sentence_transformers = False
        try:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer("all-MiniLM-L6-v2")
            # Encode compact JSON strings for each example
            texts = [format_packet_compact(row) for _, row in df.iterrows()]
            self._embeddings = self._st_model.encode(
                texts, batch_size=64, show_progress_bar=False,
                normalize_embeddings=True
            )
            self._use_sentence_transformers = True
        except Exception:
            pass

        # Always build the raw-feature fallback index
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_raw)
        self._nn = NearestNeighbors(metric="cosine")
        self._nn.fit(X_scaled)
        self._X_scaled = X_scaled

    def query(self, row, k: int) -> pd.DataFrame:
        """
        Return up to k most similar examples from the pool.
        Guarantees the returned set is balanced (half malicious / half normal)
        where the pool supports it.
        """
        k = min(k, len(self.df))

        if self._use_sentence_transformers:
            q_text = format_packet_compact(row)
            q_emb  = self._st_model.encode(
                [q_text], normalize_embeddings=True, show_progress_bar=False
            )
            # Cosine similarity = dot product when embeddings are L2-normalised
            sims    = (self._embeddings @ q_emb.T).flatten()
            # Retrieve 4× k candidates, then balance
            top_idx = np.argsort(-sims)[:k * 4]
        else:
            q_raw = np.array([[row[c] for c in FEATURE_COLS]], dtype=float)
            q_raw = np.nan_to_num(q_raw, nan=0.0, posinf=1e6, neginf=0.0)
            q_scaled = self._scaler.transform(q_raw)
            n_cands = min(k * 4, len(self.df))
            _, indices = self._nn.kneighbors(q_scaled, n_neighbors=n_cands)
            top_idx = indices[0]

        candidates = self.df.iloc[top_idx]

        # Balance: take k//2 malicious + k//2 normal (ceiling for odd k)
        half = k // 2
        mal  = candidates[candidates["is_malicious"] == 1].head(half + k % 2)
        norm = candidates[candidates["is_malicious"] == 0].head(half)

        balanced = pd.concat([mal, norm])
        # If one class is under-represented fill from the other
        if len(balanced) < k:
            remainder = k - len(balanced)
            extra = candidates[~candidates.index.isin(balanced.index)].head(remainder)
            balanced = pd.concat([balanced, extra])

        return balanced.head(k)


# ============================================================================
# PROMPT TEMPLATES
# ============================================================================

PROMPT_ZERO_SHOT = """Analyze the following network traffic features and classify as MALICIOUS or NORMAL.

{features}

Respond with a JSON object:
{{"classification": "malicious" or "normal", "confidence": 0.0-1.0, "reasoning": "brief explanation"}}"""


PROMPT_FEW_SHOT = """Here are examples of classified network traffic:

{examples}

Now classify the following:

{features}

Respond with a JSON object:
{{"classification": "malicious" or "normal", "confidence": 0.0-1.0, "reasoning": "brief explanation"}}"""


PROMPT_COT = """Analyze the following network traffic step by step.

{features}

Think through this systematically:
1. Examine the payload ratio — what does it suggest about the packet content?
2. Examine the packet size — is it consistent with normal web/email traffic?
3. Examine the timing (Td) — are there signs of automated/periodic communication?
4. Examine the ratio to previous packet — are there unusual size changes?
5. Consider the overall pattern — does this resemble C&C beaconing, data exfiltration, scanning, or normal browsing?

Then provide your classification as JSON:
{{"classification": "malicious" or "normal", "confidence": 0.0-1.0, "reasoning": "your step-by-step analysis"}}"""


PROMPT_SESSION_VERBOSE = """Analyze the following complete network session and determine if it represents malicious activity.

{session}

Look for patterns across the packet sequence:
- Periodic timing that suggests C&C beaconing
- Unusual payload ratios (very small payloads = heartbeat, very large = exfiltration)
- Size ratio anomalies between consecutive packets
- Overall session behavior patterns

Respond with JSON:
{{"classification": "malicious" or "normal", "confidence": 0.0-1.0, "reasoning": "your analysis of the session pattern"}}"""


PROMPT_SESSION_COMPACT = """Analyze the statistical profile of the following network session.

Profile (31 values):
  [Ps_mean, Ps_std, Ps_min, Ps_max, Ps_p25, Ps_p75,
   PAs_mean, PAs_std, PAs_min, PAs_max, PAs_p25, PAs_p75,
   Pr_mean, Pr_std, Pr_min, Pr_max, Pr_p25, Pr_p75,
   Rpp_mean, Rpp_std, Rpp_min, Rpp_max, Rpp_p25, Rpp_p75,
   Td_mean, Td_std, Td_min, Td_max, Td_p25, Td_p75,
   n_packets]

{session}

Interpret these statistics for malicious patterns:
- Low Td_mean + low Td_std → automated periodic beaconing
- High Pr_mean (>0.9) across many packets → bulk data transfer / exfiltration
- Very low PAs with low variance → heartbeat / C&C keepalive
- High Rpp_std → irregular packet sizes, possible scanning or evasion

Respond with JSON:
{{"classification": "malicious" or "normal", "confidence": 0.0-1.0, "reasoning": "your analysis"}}"""


# ============================================================================
# DATA LOADING
# ============================================================================

def load_test_samples(conn, n: int, encrypted_only: bool = False,
                      family_filter: str = None,
                      exclude_families: list = None) -> pd.DataFrame:
    """
    Load balanced test samples: n/2 malicious rows + n/2 normal rows,
    each independently randomised.

    Two separate queries are used (instead of a parenthesised UNION ALL)
    because SQLite does not support compound SELECT statements whose first
    token is '(' — even in versions that partially implement the syntax.
    """
    conditions: list[str] = []
    params: list = []

    if encrypted_only:
        conditions.append("s.is_encrypted = 1")
    if family_filter:
        conditions.append("(s.malware_family = ? OR s.is_malicious = 0)")
        params.append(family_filter)
    if exclude_families:
        pholders = ",".join("?" * len(exclude_families))
        conditions.append(f"(s.malware_family NOT IN ({pholders}) OR s.is_malicious = 0)")
        params.extend(exclude_families)

    where  = "WHERE " + " AND ".join(conditions) if conditions else ""
    and_kw = "AND" if where else "WHERE"
    half   = n // 2

    select_cols = """
        p.packet_size, p.payload_size, p.payload_ratio,
        p.ratio_to_prev, p.time_diff, p.is_malicious,
        s.malware_family, s.id AS session_id, p.id AS packet_id
    """
    base = (
        f"SELECT {select_cols}"
        f" FROM packets p INNER JOIN sessions s ON (p.session_id = s.id)"
        f" {where} {and_kw}"
    )

    df_mal  = pd.read_sql_query(
        f"{base} p.is_malicious = 1 ORDER BY RANDOM() LIMIT {half}",
        conn, params=params if params else None
    )
    df_norm = pd.read_sql_query(
        f"{base} p.is_malicious = 0 ORDER BY RANDOM() LIMIT {half}",
        conn, params=params if params else None
    )
    return pd.concat([df_mal, df_norm], ignore_index=True)


# ============================================================================
# EXPERIMENT 4A — ZERO-SHOT
# ============================================================================

def experiment_4a_zero_shot(client: LLMClient, conn,
                             compact: bool = False) -> list[dict]:
    """
    Experiment 4A: Zero-Shot Classification.
    No examples — LLM relies purely on general knowledge.
    """
    print(f"\n{'='*70}")
    print(f"Experiment 4A: Zero-Shot Classification (Gap 1) "
          f"[{'compact' if compact else 'verbose'}]")
    print(f"{'='*70}")

    n  = LLM_CONFIG["zero_shot_sample_size"]
    df = load_test_samples(conn, n)

    if len(df) < 10:
        print("[SKIP] Not enough data.")
        return []

    sys_prompt = SYSTEM_PROMPT_COMPACT if compact else SYSTEM_PROMPT_BASE
    results    = []
    y_true, y_pred = [], []

    for count, (_, row) in enumerate(df.iterrows(), 1):
        feat_text = format_packet_features(row, compact=compact)
        prompt    = PROMPT_ZERO_SHOT.format(features=feat_text)

        result = client.classify(sys_prompt, prompt)

        if result["prediction"] >= 0:
            y_true.append(int(row["is_malicious"]))
            y_pred.append(result["prediction"])

        results.append({
            "experiment":   "4A_zero_shot",
            "compact":      compact,
            "packet_id":    int(row.get("packet_id", 0)),
            "ground_truth": int(row["is_malicious"]),
            "prediction":   result["prediction"],
            "confidence":   result["confidence"],
            "reasoning":    result["reasoning"][:500],
            "tokens":       result["tokens"],
            "latency_ms":   result["latency_ms"],
            "family":       row.get("malware_family", ""),
        })

        if count % 50 == 0:
            acc = accuracy_score(y_true, y_pred) if y_pred else 0
            print(f"  Processed {count}/{len(df)}: Running Acc={acc:.4f}")

        time.sleep(60.0 / LLM_CONFIG["requests_per_minute"])

    if y_pred:
        print(f"\n  4A Results ({len(y_pred)} valid predictions):")
        print(f"    Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
        print(f"    Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"    Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
        print(f"    F1:        {f1_score(y_true, y_pred, zero_division=0):.4f}")
        total_tok = sum(r["tokens"] for r in results)
        print(f"    Tokens:    {total_tok:,}  (~${total_tok*0.000003:.2f})")

    return results


# ============================================================================
# EXPERIMENT 4B — FEW-SHOT
# ============================================================================

def experiment_4b_few_shot(client: LLMClient, conn,
                            compact: bool = False) -> list[dict]:
    """
    Experiment 4B: Few-Shot Classification.
    Vary k in [1, 3, 5, 10].

    compact=False  examples chosen randomly (original behaviour)
    compact=True   examples chosen by nearest-neighbour similarity over the
                   5-feature vector (EmbeddingIndex)
    """
    print(f"\n{'='*70}")
    print(f"Experiment 4B: Few-Shot Classification (Gap 1) "
          f"[{'compact+embedding' if compact else 'verbose'}]")
    print(f"{'='*70}")

    n  = LLM_CONFIG["few_shot_sample_size"]
    # Load a larger pool so the index has enough examples
    pool_size = max(n + 200, 500)
    df = load_test_samples(conn, pool_size)

    if len(df) < 30:
        print("[SKIP] Not enough data.")
        return []

    sys_prompt  = SYSTEM_PROMPT_COMPACT if compact else SYSTEM_PROMPT_BASE
    all_results = []

    # load_test_samples returns [mal_rows, norm_rows] concatenated.
    # A naive head(n) split would consume all malicious rows first, leaving an
    # all-normal example pool and an imbalanced (mal-heavy) test set.
    # Shuffle first to guarantee both splits are balanced across classes.
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split pool: first n rows are test, remaining rows are the example pool.
    # This prevents data leakage where a test sample could be its own nearest neighbour.
    test_df    = df.head(n).reset_index(drop=True)
    example_df = df.iloc[n:].reset_index(drop=True)

    # Build embedding index once over example_df only (reused across k values)
    if compact:
        print("  Building embedding index over example pool...")
        emb_index = EmbeddingIndex(example_df)
        print(f"  Index backend: "
              f"{'sentence-transformers' if emb_index._use_sentence_transformers else 'sklearn-cosine'}")

    for k in LLM_CONFIG["few_shot_k_values"]:
        print(f"\n  --- k={k} shots ---")

        if not compact:
            # Original random selection from example pool (not test rows)
            examples_mal  = example_df[example_df["is_malicious"] == 1].head(k // 2 + k % 2)
            examples_norm = example_df[example_df["is_malicious"] == 0].head(k // 2)
            static_example_df = pd.concat([examples_mal, examples_norm])

            static_lines = []
            for _, ex in static_example_df.iterrows():
                label = "MALICIOUS" if ex["is_malicious"] else "NORMAL"
                static_lines.append(f"[{label}] {format_packet_verbose(ex)}")
            static_examples_text = "\n".join(static_lines)

        y_true, y_pred = [], []

        for _, row in test_df.iterrows():
            if compact:
                # Per-query: retrieve k nearest neighbours, excluding the query itself
                neighbour_df = emb_index.query(row, k=k)
                example_lines = []
                for _, ex in neighbour_df.iterrows():
                    label = "MALICIOUS" if ex["is_malicious"] else "NORMAL"
                    example_lines.append(
                        f"[{label}] {format_packet_compact(ex)}"
                    )
                examples_text = "\n".join(example_lines)
                feat_text     = format_packet_compact(row)
            else:
                examples_text = static_examples_text
                feat_text     = format_packet_verbose(row)

            prompt = PROMPT_FEW_SHOT.format(
                examples=examples_text, features=feat_text
            )
            result = client.classify(sys_prompt, prompt)

            if result["prediction"] >= 0:
                y_true.append(int(row["is_malicious"]))
                y_pred.append(result["prediction"])

            all_results.append({
                "experiment":    f"4B_few_shot_k{k}",
                "compact":       compact,
                "k":             k,
                "ground_truth":  int(row["is_malicious"]),
                "prediction":    result["prediction"],
                "confidence":    result["confidence"],
                "tokens":        result["tokens"],
                "latency_ms":    result["latency_ms"],
            })

            time.sleep(60.0 / LLM_CONFIG["requests_per_minute"])

        if y_pred:
            total_tok = sum(r["tokens"] for r in all_results
                            if r.get("k") == k)
            print(f"    k={k}: Acc={accuracy_score(y_true, y_pred):.4f}  "
                  f"F1={f1_score(y_true, y_pred, zero_division=0):.4f}  "
                  f"tokens={total_tok:,}")

    return all_results


# ============================================================================
# EXPERIMENT 4C — CHAIN-OF-THOUGHT
# ============================================================================

def experiment_4c_cot(client: LLMClient, conn,
                      compact: bool = False) -> list[dict]:
    """
    Experiment 4C: Chain-of-Thought with Explainability.
    """
    print(f"\n{'='*70}")
    print(f"Experiment 4C: Chain-of-Thought Reasoning "
          f"[{'compact' if compact else 'verbose'}]")
    print(f"{'='*70}")

    n  = LLM_CONFIG["cot_sample_size"]
    df = load_test_samples(conn, n)

    if len(df) < 10:
        print("[SKIP] Not enough data.")
        return []

    sys_prompt  = SYSTEM_PROMPT_COMPACT if compact else SYSTEM_PROMPT_BASE
    results     = []
    y_true, y_pred = [], []

    for count, (_, row) in enumerate(df.iterrows(), 1):
        feat_text = format_packet_features(row, compact=compact)
        prompt    = PROMPT_COT.format(features=feat_text)

        # CoT reasoning + JSON comfortably exceeds 512 tokens; use 1024 so the
        # classification JSON is never truncated before the response ends.
        result = client.classify(sys_prompt, prompt, max_tokens=1024)

        if result["prediction"] >= 0:
            y_true.append(int(row["is_malicious"]))
            y_pred.append(result["prediction"])

        results.append({
            "experiment":   "4C_cot",
            "compact":      compact,
            "ground_truth": int(row["is_malicious"]),
            "prediction":   result["prediction"],
            "confidence":   result["confidence"],
            "reasoning":    result["reasoning"],   # full reasoning preserved
            "tokens":       result["tokens"],
            "latency_ms":   result["latency_ms"],
            "family":       row.get("malware_family", ""),
        })

        if count % 25 == 0:
            acc = accuracy_score(y_true, y_pred) if y_pred else 0
            print(f"  Processed {count}/{len(df)}: Running Acc={acc:.4f}")

        time.sleep(60.0 / LLM_CONFIG["requests_per_minute"])

    if y_pred:
        total_tok = sum(r["tokens"] for r in results)
        print(f"\n  4C Results: Acc={accuracy_score(y_true, y_pred):.4f}  "
              f"F1={f1_score(y_true, y_pred, zero_division=0):.4f}  "
              f"tokens={total_tok:,}")

    return results


# ============================================================================
# EXPERIMENT 4D — LEAVE-ONE-FAMILY-OUT
# ============================================================================

def experiment_4d_lofo(client: LLMClient, conn,
                       compact: bool = False) -> list[dict]:
    """
    Experiment 4D: Leave-One-Family-Out — Zero-Shot Novel Attack Detection.

    compact=False  examples from other families, chosen randomly
    compact=True   examples retrieved by similarity (EmbeddingIndex),
                   using only packets from families other than held-out
    """
    print(f"\n{'='*70}")
    print(f"Experiment 4D: Leave-One-Family-Out (GAP 2) "
          f"[{'compact+embedding' if compact else 'verbose'}]")
    print(f"{'='*70}")

    cur = conn.execute(
        "SELECT DISTINCT malware_family FROM sessions "
        "WHERE malware_family != '' AND is_malicious = 1"
    )
    families = [r[0] for r in cur.fetchall()]

    if len(families) < 2:
        print("[SKIP] Need at least 2 families.")
        return []

    sys_prompt_novel = SYSTEM_PROMPT_COMPACT if compact else SYSTEM_PROMPT_BASE
    sys_prompt_novel += """

IMPORTANT: You are testing traffic from a potentially novel attack type
that you have not seen before. The examples provided are from DIFFERENT
attack types. Use your general understanding of malicious traffic patterns
to make your classification."""

    all_results = []

    for held_out in families:
        print(f"\n  --- Held-out: {held_out} ---")

        n_per   = LLM_CONFIG["lofo_sample_per_family"]
        test_df = load_test_samples(conn, n_per, family_filter=held_out)

        if len(test_df) < 10:
            print(f"    [SKIP] Not enough data for {held_out}")
            continue

        # Load example pool from OTHER families
        example_query = """
            SELECT p.packet_size, p.payload_size, p.payload_ratio,
                   p.ratio_to_prev, p.time_diff, p.is_malicious
            FROM packets p INNER JOIN sessions s ON (p.session_id = s.id)
            WHERE s.malware_family != ?
              AND (s.malware_family != '' OR s.is_malicious = 0)
            ORDER BY RANDOM() LIMIT 500
        """
        example_pool = pd.read_sql_query(
            example_query, conn, params=[held_out]
        )

        if compact:
            emb_index = EmbeddingIndex(example_pool)
        else:
            # 3 malicious + 3 normal, explicitly balanced so the LLM always
            # sees both classes regardless of pool composition.
            static_mal  = example_pool[example_pool["is_malicious"] == 1].head(3)
            static_norm = example_pool[example_pool["is_malicious"] == 0].head(3)
            static_examples = pd.concat([static_mal, static_norm])
            static_lines    = []
            for _, ex in static_examples.iterrows():
                label = "MALICIOUS" if ex["is_malicious"] else "NORMAL"
                static_lines.append(f"[{label}] {format_packet_verbose(ex)}")
            static_text = "\n".join(static_lines)

        y_true, y_pred = [], []

        for _, row in test_df.iterrows():
            if compact:
                neighbour_df  = emb_index.query(row, k=6)
                example_lines = []
                for _, ex in neighbour_df.iterrows():
                    label = "MALICIOUS" if ex["is_malicious"] else "NORMAL"
                    example_lines.append(f"[{label}] {format_packet_compact(ex)}")
                examples_text = "\n".join(example_lines)
                feat_text     = format_packet_compact(row)
            else:
                examples_text = static_text
                feat_text     = format_packet_verbose(row)

            prompt = PROMPT_FEW_SHOT.format(
                examples=examples_text, features=feat_text
            )
            result = client.classify(sys_prompt_novel, prompt)

            if result["prediction"] >= 0:
                y_true.append(int(row["is_malicious"]))
                y_pred.append(result["prediction"])

            all_results.append({
                "experiment":       "4D_lofo",
                "compact":          compact,
                "held_out_family":  held_out,
                "ground_truth":     int(row["is_malicious"]),
                "prediction":       result["prediction"],
                "confidence":       result["confidence"],
                "reasoning":        result["reasoning"][:300],
                "tokens":           result["tokens"],
            })

            time.sleep(60.0 / LLM_CONFIG["requests_per_minute"])

        if y_pred:
            acc = accuracy_score(y_true, y_pred)
            f1  = f1_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            tok = sum(r["tokens"] for r in all_results
                      if r.get("held_out_family") == held_out)
            print(f"    {held_out}: Acc={acc:.4f}  F1={f1:.4f}  "
                  f"Recall={rec:.4f}  tokens={tok:,}")

    return all_results


# ============================================================================
# EXPERIMENT 4E — SESSION WINDOW
# ============================================================================

def experiment_4e_session_window(client: LLMClient, conn,
                                  compact: bool = False) -> list[dict]:
    """
    Experiment 4E: Session-Level Windowed Analysis.

    Uses one fixed, balanced session cohort across all window sizes so the
    comparison is not confounded by different samples.  Each session must have at
    least max(window_sizes) packets.  Real per-call latency is stored for every
    result row.

    compact=False  raw packet rows in natural language (~28 tok × window_size)
    compact=True   31-value statistical profile (~80 tok regardless of window)
    """
    print(f"\n{'='*70}")
    print(f"Experiment 4E: Session-Level Windowed Analysis "
          f"[{'compact/profile' if compact else 'verbose'}]")
    print(f"{'='*70}")

    sys_prompt = SYSTEM_PROMPT_COMPACT_SESSION if compact else SYSTEM_PROMPT_BASE
    all_results: list[dict] = []

    window_sizes = list(LLM_CONFIG["window_sizes"])
    max_window = max(window_sizes)
    half_n = LLM_CONFIG["session_sample_size"] // 2
    pkt_count_filter = (
        f"(SELECT COUNT(*) FROM packets p WHERE p.session_id = s.id) >= {max_window}"
    )

    sessions_mal = pd.read_sql_query(
        f"SELECT s.id, s.is_malicious, s.malware_family FROM sessions s "
        f"WHERE s.is_malicious = 1 AND {pkt_count_filter} "
        f"ORDER BY RANDOM() LIMIT {half_n}",
        conn,
    )
    sessions_norm = pd.read_sql_query(
        f"SELECT s.id, s.is_malicious, s.malware_family FROM sessions s "
        f"WHERE s.is_malicious = 0 AND {pkt_count_filter} "
        f"ORDER BY RANDOM() LIMIT {half_n}",
        conn,
    )
    cohort = pd.concat([sessions_mal, sessions_norm], ignore_index=True)
    cohort = cohort.sample(frac=1, random_state=42).reset_index(drop=True)

    if len(cohort) < 10:
        print(f"  [SKIP] Not enough sessions with {max_window}+ packets")
        return []

    cohort_ids = sorted(int(x) for x in cohort["id"].tolist())
    cohort_hash = hashlib.sha256(",".join(map(str, cohort_ids)).encode("utf-8")).hexdigest()[:16]
    print(f"  Cohort size: {len(cohort)} sessions | max_window={max_window} | cohort_hash={cohort_hash}")

    packet_cache: dict[int, pd.DataFrame] = {}
    pkt_query = """
        SELECT packet_size, payload_size, payload_ratio, ratio_to_prev, time_diff
        FROM packets WHERE session_id = ?
        ORDER BY packet_idx LIMIT ?
    """
    for sess_id in cohort_ids:
        pkts = pd.read_sql_query(pkt_query, conn, params=[sess_id, max_window])
        if len(pkts) < max_window:
            continue
        packet_cache[int(sess_id)] = pkts

    # In rare race conditions a qualifying session may vanish from the cache.
    cohort = cohort[cohort["id"].isin(packet_cache.keys())].reset_index(drop=True)
    if len(cohort) < 10:
        print("  [SKIP] Cached packet windows too small after filtering.")
        return []

    for window_size in window_sizes:
        print(f"\n  --- Window size: {window_size} packets ---")
        y_true: list[int] = []
        y_pred: list[int] = []
        token_sum = 0
        latency_sum = 0.0

        for _, sess in cohort.iterrows():
            sess_id = int(sess["id"])
            pkts_full = packet_cache.get(sess_id)
            if pkts_full is None or len(pkts_full) < window_size:
                continue
            pkts = pkts_full.head(window_size)

            if compact:
                session_text = format_session_compact(pkts)
                prompt_template = PROMPT_SESSION_COMPACT
            else:
                session_text = format_session_verbose(pkts.to_dict("records"))
                prompt_template = PROMPT_SESSION_VERBOSE

            prompt = prompt_template.format(session=session_text)
            result = client.classify(sys_prompt, prompt)

            if result["prediction"] >= 0:
                y_true.append(int(sess["is_malicious"]))
                y_pred.append(result["prediction"])

            token_sum += int(result.get("tokens", 0) or 0)
            latency_sum += float(result.get("latency_ms", 0.0) or 0.0)

            all_results.append({
                "experiment": f"4E_session_w{window_size}",
                "compact": compact,
                "window_size": window_size,
                "session_id": sess_id,
                "ground_truth": int(sess["is_malicious"]),
                "prediction": result["prediction"],
                "confidence": result["confidence"],
                "tokens": result["tokens"],
                "latency_ms": result["latency_ms"],
                "family": sess.get("malware_family", ""),
                "cohort_hash": cohort_hash,
                "cohort_size": int(len(cohort)),
                "max_window": int(max_window),
            })

            time.sleep(60.0 / LLM_CONFIG["requests_per_minute"])

        if y_pred:
            avg_latency = latency_sum / max(len(cohort), 1)
            print(
                f"    w={window_size}: Acc={accuracy_score(y_true, y_pred):.4f}  "
                f"F1={f1_score(y_true, y_pred, zero_division=0):.4f}  "
                f"n={len(y_pred)}  tokens={token_sum:,}  avg_latency={avg_latency:.0f}ms"
            )

    return all_results


# ============================================================================
# COMPARISON REPORTING
# ============================================================================

def _local_summary_rows(results: list[dict], prefix: str) -> list[dict]:
    summaries = [
        row for row in results
        if row.get("record_type") == "summary"
        and str(row.get("experiment", "")).startswith(prefix)
        and "error" not in row
    ]
    if summaries:
        return summaries
    return [
        row for row in results
        if str(row.get("experiment", "")).startswith(prefix)
        and "error" not in row
    ]


def compare_with_classical(llm_results: list[dict], classical_path: Path):
    """Print a side-by-side comparison table against local ML baselines."""
    print(f"\n{'='*70}")
    print("COMPARATIVE ANALYSIS: Local ML vs LLM")
    print(f"{'='*70}")

    selected_path: Path | None = None
    if classical_path.exists():
        selected_path = classical_path
    else:
        phase2_path = RESULTS_DIR / "phase2_local_ml_results.json"
        if phase2_path.exists():
            selected_path = phase2_path

    if selected_path is None:
        print("[SKIP] No local ML results. Run Phase 2 or Phase 3 first.")
        return

    with open(selected_path) as f:
        classical: list[dict] = json.load(f)

    # Best local baseline on E1
    e1_candidates = _local_summary_rows(classical, "E1_full_mixed_")
    e1_best = max(e1_candidates, key=lambda x: x["accuracy"], default=None)

    zs = [r for r in llm_results
          if r.get("experiment") == "4A_zero_shot" and r.get("prediction", -1) >= 0]

    if e1_best and zs:
        y_true = [r["ground_truth"] for r in zs]
        y_pred = [r["prediction"]   for r in zs]
        print(f"\n  Best local baseline ({e1_best['algorithm']}):")
        print(
            f"    Accuracy: {e1_best['accuracy']:.4f}"
            + (
                f" +/- {e1_best.get('accuracy_std', 0):.4f}"
                if "accuracy_std" in e1_best else ""
            )
            + f"  F1: {e1_best.get('f1_1', 0):.4f}"
        )
        print(f"\n  LLM Zero-Shot (4A):")
        print(f"    Accuracy: {accuracy_score(y_true, y_pred):.4f}  "
              f"F1: {f1_score(y_true, y_pred, zero_division=0):.4f}")

    # LOFO comparison
    lofo_cl = _local_summary_rows(classical, "E4_LOFO_")
    lofo_capture = [
        r for r in lofo_cl
        if "capture_repeated_group_holdout" in str(r.get("experiment", ""))
    ]
    if lofo_capture:
        lofo_cl = lofo_capture
    lofo_llm = [r for r in llm_results
                if r.get("experiment") == "4D_lofo"
                and r.get("prediction", -1) >= 0]

    if lofo_cl and lofo_llm:
        print(f"\n  Leave-One-Family-Out comparison:")
        families = sorted(set(r.get("held_out_family", "") for r in lofo_cl))
        rows = []
        for fam in families:
            if not fam:
                continue
            cl_r = [r for r in lofo_cl if r.get("held_out_family") == fam]
            best_cl = max(cl_r, key=lambda x: x.get("accuracy", 0), default={})
            cl_acc = best_cl.get("accuracy", 0.0)
            cl_algo = best_cl.get("algorithm", "N/A")

            llm_r = [r for r in lofo_llm if r.get("held_out_family") == fam]
            if llm_r:
                llm_acc = accuracy_score(
                    [r["ground_truth"] for r in llm_r],
                    [r["prediction"]   for r in llm_r]
                )
            else:
                llm_acc = 0.0

            rows.append([
                fam,
                (
                    f"{cl_algo}: {cl_acc:.4f}"
                    + (
                        f" +/- {best_cl.get('accuracy_std', 0):.4f}"
                        if "accuracy_std" in best_cl else ""
                    )
                ) if cl_algo != "N/A" else "N/A",
                f"{llm_acc:.4f}",
                "LLM" if llm_acc > cl_acc else cl_algo,
            ])
        print(tabulate(rows,
                       headers=["Family", "Best Local", "LLM Acc", "Winner"],
                       tablefmt="grid"))


# ============================================================================
# CORE RUNNER
# ============================================================================

def run(provider: str = LLM_CONFIG.get("default_provider", "openai"), experiment: str = "all",
        dry_run: bool = False, compact: bool = False) -> None:
    """
    Execute LLM experiments.  Called by run_all.py or main() — never touches
    sys.argv.

    Args:
        provider:   "anthropic", "openai", or "openrouter"
        experiment: "all" or one of "4a"–"4e"
        dry_run:    print sample prompts without making API calls
        compact:    use compact JSON formatting + statistical profiles +
                    embedding-based few-shot retrieval
    """
    mode_tag = "compact" if compact else "verbose"
    print(f"LLM Traffic Detection Experiments")
    print(f"Provider:   {provider}")
    print(f"Experiment: {experiment}")
    print(f"Mode:       {mode_tag}")

    conn = get_db()

    cur = conn.execute("SELECT COUNT(*) FROM packets")
    pkt_count = cur.fetchone()[0]
    if pkt_count < 100:
        print(f"\n[ERROR] Only {pkt_count} packets in database.")
        print("Run feature_extraction.py first.")
        conn.close()
        return

    print(f"Database: {pkt_count:,} packets")

    if dry_run:
        df = load_test_samples(conn, 3)
        for _, row in df.iterrows():
            sys_p = SYSTEM_PROMPT_COMPACT if compact else SYSTEM_PROMPT_BASE
            feat  = format_packet_features(row, compact=compact)
            print(f"\n--- Sample prompt ({mode_tag}) ---")
            print(f"System: {sys_p[:200]}...")
            print(f"User:   {PROMPT_ZERO_SHOT.format(features=feat)}")
            print(f"Truth:  {'MALICIOUS' if row['is_malicious'] else 'NORMAL'}")
        conn.close()
        return

    client = LLMClient(provider=provider)

    experiment_map = {
        "4a": experiment_4a_zero_shot,
        "4b": experiment_4b_few_shot,
        "4c": experiment_4c_cot,
        "4d": experiment_4d_lofo,
        "4e": experiment_4e_session_window,
    }

    run_list    = list(experiment_map.keys()) if experiment == "all" else [experiment.lower()]
    all_results = []

    for exp_key in run_list:
        results = experiment_map[exp_key](client, conn, compact=compact)
        all_results.extend(results)

    # Suffix results file with mode so verbose and compact runs don't overwrite
    suffix       = f"{provider}_{mode_tag}"
    results_path = RESULTS_DIR / f"llm_results_{suffix}.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to: {results_path}")

    stats = client.get_stats()
    total_tokens = stats["total_tokens"]
    print(f"\nAPI Usage:")
    print(f"  Model:        {stats['model']}")
    print(f"  Total calls:  {stats['total_calls']:,}")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Approx cost:  ~${total_tokens * 0.000003:.2f}")

    compare_with_classical(all_results,
                           RESULTS_DIR / "classical_ml_results.json")
    conn.close()


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="LLM-Powered Malicious Traffic Detection Experiments"
    )
    parser.add_argument("--experiment", default="all",
                        choices=["all", "4a", "4b", "4c", "4d", "4e"])
    parser.add_argument("--provider", default=LLM_CONFIG.get("default_provider", "openai"),
                        choices=["anthropic", "openai", "openrouter"])
    parser.add_argument("--dry-run", action="store_true",
                        help="Print prompts without making API calls")
    parser.add_argument("--compact", action="store_true",
                        help="Use compact JSON format + statistical profiles "
                             "+ embedding-based few-shot retrieval")
    args = parser.parse_args()
    run(provider=args.provider, experiment=args.experiment,
        dry_run=args.dry_run, compact=args.compact)


if __name__ == "__main__":
    main()
