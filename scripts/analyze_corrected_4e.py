#!/usr/bin/env python3
"""Validate and summarize the corrected bounded record-prefix Phase-4E study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

try:  # ``python -m`` / test import path.
    from scripts.validate_and_compare_llm_providers import (
        _canonical_sha256,
        _openrouter_guardrail_block,
        _openrouter_route_identity,
        _openrouter_route_key,
        _safety_stop_values,
        _strict_policy_response,
        _validate_openrouter_response_envelope,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution path.
    from validate_and_compare_llm_providers import (  # type: ignore
        _canonical_sha256,
        _openrouter_guardrail_block,
        _openrouter_route_identity,
        _openrouter_route_key,
        _safety_stop_values,
        _strict_policy_response,
        _validate_openrouter_response_envelope,
    )


DEFAULT_PREFIXES = (5, 10, 20, 50)


def _expected_prefix_order(
    prefixes: tuple[int, ...], api_replicate_index: int
) -> list[int]:
    count = len(prefixes)
    if count <= 1:
        return list(prefixes)
    base_indices = [
        (
            0
            if position == 0
            else (
                (position + 1) // 2
                if position % 2 == 1
                else count - position // 2
            )
        )
        for position in range(count)
    ]
    rotation = int(api_replicate_index) % count
    return [int(prefixes[(index + rotation) % count]) for index in base_indices]


def _load_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise RuntimeError(f"Expected a JSON row array: {path}")
    if any(not isinstance(row, dict) for row in payload):
        raise RuntimeError(f"Result array contains a non-object row: {path}")
    return payload


def _load_journal(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"Provider journal is not valid UTF-8: {path}") from exc
    events: list[dict] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Malformed provider journal JSON at {path}:{line_number}"
            ) from exc
        if not isinstance(event, dict):
            raise RuntimeError(
                f"Provider journal contains a non-object at {path}:{line_number}"
            )
        events.append(event)
    if not events:
        raise RuntimeError(f"Provider journal is empty: {path}")
    return events


def _journal_identity(row: dict, *, record_type: str | None = None) -> tuple:
    return (
        str(record_type or row.get("record_type")),
        str(row.get("run_id") or ""),
        str(row.get("study") or ""),
        int(row.get("prefix_packets", -1)),
        str(row.get("prefix_observation_policy") or ""),
        str(row.get("llm_context_mode") or ""),
        int(row.get("api_replicate_index", -1)),
        int(row.get("fold_index", -1)),
        int(row.get("packet_id", -1)),
    )


def _journal_event_digest(row: dict) -> str:
    identity = {
        key: row.get(key)
        for key in (
            "record_type",
            "run_id",
            "experiment",
            "llm_context_mode",
            "api_replicate_index",
            "fold_index",
            "packet_id",
            "provider_request_id",
            "interrupted_record_type",
            "attempt_index",
            "attempt_key",
        )
    }
    return _sha256_text(
        json.dumps(identity, sort_keys=True, separators=(",", ":"))
    )


def _journal_decision_digest(row: dict, *, record_type: str | None = None) -> str:
    identity = {
        key: row.get(key)
        for key in (
            "record_type",
            "run_id",
            "experiment",
            "llm_context_mode",
            "api_replicate_index",
            "fold_index",
            "packet_id",
        )
    }
    if record_type is not None:
        identity["record_type"] = record_type
    return _sha256_text(
        json.dumps(identity, sort_keys=True, separators=(",", ":"))
    )


def _wire_attempt_digest(decision_key: str, attempt_index: int) -> str:
    return _sha256_text(
        json.dumps(
            {
                "decision_key": str(decision_key),
                "attempt_index": int(attempt_index),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def _close(left: object, right: object, *, tolerance: float = 1e-9) -> bool:
    try:
        return math.isclose(
            float(left), float(right), rel_tol=tolerance, abs_tol=tolerance
        )
    except (TypeError, ValueError):
        return False


def _validate_terminal_provenance(row: dict) -> dict:
    """Independently reconstruct one terminal decision and all wire attempts."""
    provider = str(row.get("requested_provider") or "")
    requested_model = str(row.get("requested_model") or "")
    expected_api_path = {
        "openai": "openai_responses",
        "anthropic": "anthropic_messages",
        "openrouter": "openrouter_chat_completions",
    }.get(provider)
    if not expected_api_path:
        raise RuntimeError(f"Unsupported corrected 4E provider={provider!r}")
    if str(row.get("api_path") or "") != expected_api_path:
        raise RuntimeError(f"{provider} row uses an unexpected API path")
    expected_controls = {
        "requested_response_format": "json_schema",
        "classification_label_vocabulary": "policy",
        "requested_max_output_tokens": 2048,
        "requested_reasoning_effort": "medium" if provider == "openai" else None,
        "requested_text_verbosity": "low" if provider == "openai" else None,
        "requested_anthropic_effort": "medium" if provider == "anthropic" else None,
        "requested_anthropic_thinking": (
            {"type": "adaptive"} if provider == "anthropic" else None
        ),
        "requested_openrouter_reasoning": (
            {"enabled": True} if provider == "openrouter" else None
        ),
        "requested_openrouter_base_url": (
            "https://openrouter.ai/api/v1" if provider == "openrouter" else None
        ),
        "requested_openrouter_router_metadata": (
            "enabled" if provider == "openrouter" else None
        ),
        "requested_openrouter_response_cache": (
            "false" if provider == "openrouter" else None
        ),
    }
    for field, expected in expected_controls.items():
        if row.get(field) != expected:
            raise RuntimeError(
                f"{provider} corrected 4E request-control mismatch for {field}"
            )
    if provider == "openrouter":
        preferences = row.get("requested_openrouter_provider_preferences")
        if not isinstance(preferences, dict) or not preferences.get(
            "require_parameters"
        ):
            raise RuntimeError("OpenRouter row lacks exact provider preferences")
    elif row.get("requested_openrouter_provider_preferences") is not None:
        raise RuntimeError(f"{provider} row claims OpenRouter provider preferences")
    rpm = row.get("requested_requests_per_minute")
    if (
        isinstance(rpm, bool)
        or not isinstance(rpm, (int, float))
        or not math.isfinite(float(rpm))
        or float(rpm) <= 0
    ):
        raise RuntimeError(f"{provider} row lacks a finite positive RPM control")
    if not isinstance(row.get("raw_response"), str):
        raise RuntimeError(f"{provider} row lacks a preserved raw response")
    history = row.get("attempt_history")
    if not isinstance(history, list) or not history or len(history) > 3:
        raise RuntimeError(f"{provider} row has an invalid provider-attempt history")
    if [int(item.get("attempt_index", -1)) for item in history] != list(
        range(1, len(history) + 1)
    ):
        raise RuntimeError(f"{provider} attempt indices are not contiguous")
    if int(row.get("http_attempts_for_decision", -1)) != len(history):
        raise RuntimeError(f"{provider} HTTP-attempt count disagrees with history")

    returned_models: set[str] = set()
    route_keys: set[str] = set()
    for offset, attempt in enumerate(history):
        status = str(attempt.get("status") or "")
        if status not in {
            "valid",
            "invalid_structured_output",
            "request_error",
            "execution_interruption",
        }:
            raise RuntimeError(f"{provider} attempt has unknown status={status!r}")
        for field in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "request_latency_ms",
            "throttle_wait_seconds_before_attempt",
            "retry_backoff_seconds_after_attempt",
            "total_token_usage_available",
            "input_output_token_split_available",
        ):
            if field not in attempt:
                raise RuntimeError(f"{provider} attempt lacks accounting field={field}")
        if str(attempt.get("api_path") or "") != expected_api_path:
            raise RuntimeError(f"{provider} attempt API path is inconsistent")
        observed_backoff = float(
            attempt.get("retry_backoff_seconds_after_attempt") or 0.0
        )
        expected_backoff = (
            5.0 * float(offset + 1)
            if offset < len(history) - 1
            and status in {"invalid_structured_output", "request_error"}
            else 0.0
        )
        if not _close(observed_backoff, expected_backoff):
            raise RuntimeError(
                f"{provider} attempt has the wrong frozen retry backoff"
            )
        model = str(attempt.get("provider_model") or "")
        request_id = str(attempt.get("provider_request_id") or "")
        raw = attempt.get("raw_response")
        safety = _safety_stop_values(
            attempt.get("provider_stop_reason"),
            attempt.get("openrouter_native_finish_reason"),
            "refusal" if attempt.get("provider_refusal") is not None else None,
        )
        if status in {"request_error", "execution_interruption"}:
            if model or request_id or raw not in {None, ""}:
                raise RuntimeError(
                    f"{provider} error attempt falsely claims response provenance"
                )
            if not str(attempt.get("error") or ""):
                raise RuntimeError(f"{provider} error attempt lacks an error message")
            if status == "execution_interruption":
                if str(attempt.get("provider_stop_reason")) != "quota_or_rate_limit":
                    raise RuntimeError(f"{provider} interruption has an unknown reason")
                if offset == len(history) - 1:
                    raise RuntimeError(
                        f"{provider} completed artifact ends in an interruption"
                    )
            elif provider == "openrouter" and safety and not _openrouter_guardrail_block(
                attempt.get("openrouter_metadata")
            ):
                raise RuntimeError(
                    "OpenRouter safety error lacks blocked guardrail metadata"
                )
            continue
        if not model or not request_id or not isinstance(raw, str):
            raise RuntimeError(f"{provider} response attempt lacks returned provenance")
        if model != requested_model:
            raise RuntimeError(
                f"{provider} returned unapproved model={model!r}; "
                f"expected={requested_model!r}"
            )
        returned_models.add(model)
        if provider == "openrouter":
            route = _openrouter_route_identity(
                attempt.get("openrouter_metadata"), requested_model
            )
            route_keys.add(_openrouter_route_key(route))
            _validate_openrouter_response_envelope(attempt)
        reconstructed = _strict_policy_response(raw)
        if status == "valid":
            if safety or reconstructed is None or offset != len(history) - 1:
                raise RuntimeError(f"{provider} marks a nonterminal/unsafe response valid")
            if (
                int(attempt.get("prediction", -1)) != reconstructed["prediction"]
                or attempt.get("reasoning") != reconstructed["reasoning"]
                or not _close(attempt.get("confidence"), reconstructed["confidence"])
            ):
                raise RuntimeError(f"{provider} valid attempt disagrees with raw JSON")
        else:
            if reconstructed is not None and not safety:
                raise RuntimeError(
                    f"{provider} schema-invalid attempt contains valid policy JSON"
                )
            if int(attempt.get("prediction", -1)) != -1:
                raise RuntimeError(f"{provider} invalid attempt has a valid prediction")

    terminal = history[-1]
    terminal_status = str(terminal.get("status") or "")
    if terminal_status != "valid" and len(history) != 3:
        raise RuntimeError(
            f"{provider} terminal-invalid decision did not exhaust the "
            "three-attempt budget"
        )
    terminal_bindings = {
        "api_path": terminal.get("api_path"),
        "provider_request_id": terminal.get("provider_request_id"),
        "model": terminal.get("provider_model"),
        "provider_stop_reason": terminal.get("provider_stop_reason"),
        "raw_response": str(terminal.get("raw_response") or ""),
    }
    if provider == "openrouter":
        for field in (
            "provider_reasoning",
            "provider_reasoning_details",
            "provider_refusal",
            "openrouter_routed_provider",
            "openrouter_native_finish_reason",
            "openrouter_metadata",
            "openrouter_usage",
            "provider_response_envelope",
        ):
            terminal_bindings[field] = terminal.get(field)
    for field, expected in terminal_bindings.items():
        if row.get(field) != expected:
            raise RuntimeError(f"{provider} terminal row/attempt mismatch for {field}")
    reconstructed = _strict_policy_response(row["raw_response"])
    prediction = int(row.get("prediction", -1))
    raw_prediction = int(row.get("raw_prediction", -1))
    if terminal_status == "valid":
        if reconstructed is None:
            raise RuntimeError(f"{provider} valid terminal raw response is invalid")
        if (
            raw_prediction != reconstructed["prediction"]
            or prediction != raw_prediction
            or row.get("reasoning") != reconstructed["reasoning"]
            or not _close(row.get("confidence"), reconstructed["confidence"])
        ):
            raise RuntimeError(f"{provider} terminal decision disagrees with raw JSON")
        expected_score = (
            reconstructed["confidence"]
            if raw_prediction == 1
            else 1.0 - reconstructed["confidence"]
        )
        if not _close(row.get("positive_score"), expected_score):
            raise RuntimeError(f"{provider} positive score is inconsistent")
        if row.get("selected_threshold") is not None:
            raise RuntimeError(f"{provider} balanced row claims a threshold")
    elif prediction != -1 or raw_prediction != -1 or row.get("positive_score") is not None:
        raise RuntimeError(f"{provider} terminal-invalid row became a valid decision")

    known_total = sum(int(item.get("total_tokens") or 0) for item in history)
    known_input = sum(int(item.get("input_tokens") or 0) for item in history)
    known_output = sum(int(item.get("output_tokens") or 0) for item in history)
    request_ms = sum(float(item.get("request_latency_ms") or 0.0) for item in history)
    throttle_s = sum(
        float(item.get("throttle_wait_seconds_before_attempt") or 0.0)
        for item in history
    )
    backoff_s = sum(
        float(item.get("retry_backoff_seconds_after_attempt") or 0.0)
        for item in history
    )
    exact_accounting = {
        "final_attempt_tokens": int(terminal.get("total_tokens") or 0),
        "final_attempt_latency_ms": float(
            terminal.get("request_latency_ms") or 0.0
        ),
        "decision_known_total_tokens": known_total,
        "decision_known_input_tokens": known_input,
        "decision_known_output_tokens": known_output,
        "decision_total_request_latency_ms": request_ms,
        "decision_total_throttle_wait_seconds": throttle_s,
        "decision_total_retry_backoff_seconds": backoff_s,
    }
    for field, expected in exact_accounting.items():
        if not _close(row.get(field), expected):
            raise RuntimeError(f"{provider} decision accounting mismatch for {field}")
    if int(row.get("tokens", -1)) != known_total:
        raise RuntimeError(f"{provider} legacy token aggregate is inconsistent")
    expected_total_complete = all(
        bool(item.get("total_token_usage_available")) for item in history
    )
    expected_split_complete = all(
        bool(item.get("input_output_token_split_available")) for item in history
    )
    if bool(row.get("decision_total_token_usage_complete")) != expected_total_complete:
        raise RuntimeError(f"{provider} total-token completeness flag is wrong")
    if bool(row.get("decision_input_output_token_split_complete")) != expected_split_complete:
        raise RuntimeError(f"{provider} split-token completeness flag is wrong")
    active_lower_bound_ms = request_ms + 1000.0 * (throttle_s + backoff_s)
    if float(row.get("decision_total_wall_latency_ms", -1.0)) + 1e-6 < active_lower_bound_ms:
        raise RuntimeError(f"{provider} wall time omits active retry components")
    expected_scope = (
        "active_execution_components_exclude_resume_pause"
        if any(str(item.get("status")) == "execution_interruption" for item in history)
        else "single_process_measured_or_component_lower_bound"
    )
    if row.get("decision_wall_latency_scope") != expected_scope:
        raise RuntimeError(f"{provider} wall-latency scope is inconsistent")
    return {
        "terminal_status": terminal_status,
        "returned_models": sorted(returned_models),
        "openrouter_route_keys": sorted(route_keys),
        "http_attempt_count": len(history),
        "known_total_tokens": known_total,
    }


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _metrics(rows: list[dict]) -> dict:
    if not rows:
        return {
            "n": 0,
            "support_negative": 0,
            "support_positive": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "specificity": None,
            "policy_positive_recall": None,
            "precision_positive": None,
            "f1_positive": None,
            "predicted_positive_rate": None,
            "invalid_count": 0,
            "invalid_rate": None,
        }
    tn = fp = fn = tp = invalid = 0
    for row in rows:
        truth = int(row["ground_truth"])
        prediction = int(row.get("prediction", -1))
        if prediction not in (0, 1):
            invalid += 1
            prediction = 1 - truth
        if truth == 0 and prediction == 0:
            tn += 1
        elif truth == 0:
            fp += 1
        elif prediction == 0:
            fn += 1
        else:
            tp += 1
    n = len(rows)
    negative_support = tn + fp
    positive_support = tp + fn
    specificity = None if negative_support == 0 else tn / negative_support
    recall = None if positive_support == 0 else tp / positive_support
    precision = None if tp + fp == 0 else tp / (tp + fp)
    f1 = (
        None
        if positive_support == 0 or 2 * tp + fp + fn == 0
        else 2 * tp / (2 * tp + fp + fn)
    )
    balanced_accuracy = (
        None
        if specificity is None or recall is None
        else (specificity + recall) / 2
    )
    return {
        "n": n,
        "support_negative": negative_support,
        "support_positive": positive_support,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / n,
        "balanced_accuracy": balanced_accuracy,
        "specificity": specificity,
        "policy_positive_recall": recall,
        "precision_positive": precision,
        "f1_positive": f1,
        "predicted_positive_rate": (tp + fp) / n,
        "invalid_count": invalid,
        "invalid_rate": invalid / n,
    }


def _mean_metrics(rows_by_replicate: dict[int, list[dict]]) -> dict:
    per_replicate = [
        {"api_replicate_index": replicate, **_metrics(rows)}
        for replicate, rows in sorted(rows_by_replicate.items())
    ]
    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "specificity",
        "policy_positive_recall",
        "precision_positive",
        "f1_positive",
        "predicted_positive_rate",
        "invalid_rate",
    )
    means = {}
    for name in metric_names:
        values = [
            float(row[name])
            for row in per_replicate
            if row.get(name) is not None
        ]
        means[name] = None if not values else sum(values) / len(values)
    return {"mean_over_api_replicates": means, "per_api_replicate": per_replicate}


def _availability(rows: list[dict]) -> dict:
    by_label = {}
    for label in (0, 1):
        selected = [row for row in rows if int(row["ground_truth"]) == label]
        ended = sum(
            bool(row["extracted_record_ended_before_budget"]) for row in selected
        )
        by_label[str(label)] = {
            "n": len(selected),
            "reaches_budget_count": len(selected) - ended,
            "extracted_record_ended_before_budget_count": ended,
            "reaches_budget_rate": (
                None if not selected else float((len(selected) - ended) / len(selected))
            ),
        }
    ended_total = sum(
        bool(row["extracted_record_ended_before_budget"]) for row in rows
    )
    return {
        "n": len(rows),
        "reaches_budget_count": len(rows) - ended_total,
        "extracted_record_ended_before_budget_count": ended_total,
        "reaches_budget_rate": (
            None if not rows else float((len(rows) - ended_total) / len(rows))
        ),
        "by_ground_truth": by_label,
    }


def _fold_descriptive(per_fold: list[dict]) -> dict:
    metric_names = (
        "accuracy",
        "balanced_accuracy",
        "specificity",
        "policy_positive_recall",
        "f1_positive",
        "predicted_positive_rate",
        "invalid_rate",
    )
    output = {}
    for metric in metric_names:
        values = [
            float(
                row.get("mean_over_api_replicates", row.get("metrics", {}))[metric]
            )
            for row in per_fold
            if row.get("mean_over_api_replicates", row.get("metrics", {})).get(
                metric
            )
            is not None
        ]
        if not values:
            output[metric] = {
                "median": None,
                "min": None,
                "max": None,
                "values_by_fold": [],
            }
            continue
        ordered = sorted(values)
        midpoint = len(ordered) // 2
        median = (
            ordered[midpoint]
            if len(ordered) % 2
            else (ordered[midpoint - 1] + ordered[midpoint]) / 2
        )
        output[metric] = {
            "median": float(median),
            "min": float(min(ordered)),
            "max": float(max(ordered)),
            "values_by_fold": values,
        }
    return output


def _replicate_consistency(rows: list[dict]) -> dict:
    grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["fold_index"]), int(row["packet_id"]))].append(
            int(row.get("prediction", -1))
        )
    unanimous = 0
    disagreements = 0
    pair_count = 0
    for predictions in grouped.values():
        unanimous += int(len(set(predictions)) == 1)
        for left_index in range(len(predictions)):
            for right_index in range(left_index + 1, len(predictions)):
                pair_count += 1
                disagreements += int(predictions[left_index] != predictions[right_index])
    return {
        "same_input_count": len(grouped),
        "unanimous_prediction_rate": unanimous / max(len(grouped), 1),
        "mean_pairwise_prediction_disagreement_rate": (
            disagreements / max(pair_count, 1)
        ),
    }


def _record_end_only_shortcut(rows: list[dict], prefixes: tuple[int, ...]) -> list[dict]:
    """Leave one capture/fold out and classify using only record saturation."""
    reference_rows = [
        row for row in rows if int(row.get("api_replicate_index", -1)) == 0
    ]
    folds = sorted({int(row["fold_index"]) for row in reference_rows})
    output = []
    for prefix in prefixes:
        prefix_rows = [
            row for row in reference_rows if int(row["prefix_packets"]) == prefix
        ]
        per_fold = []
        for held_out_fold in folds:
            train = [
                row for row in prefix_rows if int(row["fold_index"]) != held_out_fold
            ]
            test = [
                row for row in prefix_rows if int(row["fold_index"]) == held_out_fold
            ]
            global_counts = {
                label: sum(int(row["ground_truth"]) == label for row in train)
                for label in (0, 1)
            }
            global_fallback = 1 if global_counts[1] > global_counts[0] else 0
            mapping = {}
            for ended in (False, True):
                matching = [
                    row
                    for row in train
                    if bool(row["extracted_record_ended_before_budget"]) == ended
                ]
                support = {
                    label: sum(int(row["ground_truth"]) == label for row in matching)
                    for label in (0, 1)
                }
                mapping[ended] = (
                    1
                    if support[1] > support[0]
                    else (0 if support[0] > support[1] else global_fallback)
                )
            scored = [
                {
                    **row,
                    "prediction": mapping[
                        bool(row["extracted_record_ended_before_budget"])
                    ],
                }
                for row in test
            ]
            per_fold.append(
                {
                    "fold_index": held_out_fold,
                    "training_mapping": {
                        "reached_budget": int(mapping[False]),
                        "extracted_record_ended_before_budget": int(mapping[True]),
                    },
                    **_metrics(scored),
                }
            )
        output.append(
            {
                "prefix_packets": prefix,
                "scope": (
                    "leave-one-capture-out heuristic using only whether the complete "
                    "extracted record was shorter than the packet budget; audit only, "
                    "not supplied to the hosted model"
                ),
                "mean_balanced_accuracy_over_folds": sum(
                    float(row["balanced_accuracy"]) for row in per_fold
                )
                / max(len(per_fold), 1),
                "per_fold": per_fold,
            }
        )
    return output


def _prefix_payload(row: dict) -> dict:
    user_prompt = str(row.get("user_prompt") or "")
    marker = "Observed packet rows: "
    if marker not in user_prompt:
        raise RuntimeError("Corrected 4E row lacks its raw packet-prefix prompt")
    encoded = user_prompt.split(marker, 1)[1].strip()
    try:
        payload = json.loads(encoded)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Corrected 4E packet-prefix prompt is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Corrected 4E packet-prefix payload is not an object")
    if _sha256_text(encoded) != str(row.get("prefix_content_hash") or ""):
        raise RuntimeError("Corrected 4E prefix content hash does not match the prompt")
    return payload


def _decision_key(row: dict) -> tuple[int, int, int]:
    return (
        int(row["fold_index"]),
        int(row["packet_id"]),
        int(row["ground_truth"]),
    )


def _validate_provider(
    path: Path,
    *,
    prefixes: tuple[int, ...],
    expected_replicates: int,
    expected_per_fold: int,
    expected_folds: int,
    max_terminal_invalid_rate: float = 0.05,
) -> dict:
    all_rows = _load_rows(path)
    rows = [row for row in all_rows if row.get("record_type") == "test_prediction"]
    if not rows:
        raise RuntimeError(f"No test_prediction rows in {path}")
    if not 0.0 <= float(max_terminal_invalid_rate) <= 1.0:
        raise ValueError("Maximum terminal-invalid rate must be in [0, 1]")
    providers = {str(row.get("requested_provider") or "") for row in rows}
    models = {str(row.get("requested_model") or "") for row in rows}
    run_ids = {str(row.get("run_id") or "") for row in rows}
    if len(providers) != 1 or "" in providers:
        raise RuntimeError(f"Artifact mixes or omits providers: {providers}")
    if len(models) != 1 or "" in models:
        raise RuntimeError(f"Artifact mixes or omits models: {models}")
    if len(run_ids) != 1 or "" in run_ids:
        raise RuntimeError(f"Artifact mixes or omits run IDs: {run_ids}")

    grouped: dict[tuple[int, int, int], list[dict]] = defaultdict(list)
    seen: set[tuple[int, int, int, int]] = set()
    parsed_payloads: dict[tuple[int, int, int], dict] = {}
    condition_rows: dict[tuple[int, int, int], dict] = {}
    manifest_hashes: dict[int, set[str]] = defaultdict(set)
    model_input_hashes: dict[int, set[str]] = defaultdict(set)
    parent_subset_hashes: dict[int, set[str]] = defaultdict(set)
    partition_hashes: dict[int, set[str]] = defaultdict(set)
    decision_order_hashes: dict[tuple[int, int], set[str]] = defaultdict(set)
    cohort_hashes: set[str] = set()
    extraction_fingerprints: set[str] = set()
    terminal_status_counts: defaultdict[str, int] = defaultdict(int)
    returned_model_ids: set[str] = set()
    openrouter_route_keys: set[str] = set()
    total_http_attempts = 0
    known_total_tokens = 0
    for row in rows:
        if row.get("study") != "corrected_4e_bounded_packet_observation":
            raise RuntimeError("Artifact contains a non-corrected-4E decision")
        if (
            int(row.get("phase", -1)) != 8
            or int(row.get("pipeline_phase", -1)) != 8
            or int(row.get("engine_phase", -1)) != 7
        ):
            raise RuntimeError("Corrected 4E row has inconsistent phase metadata")
        if row.get("sample_unit") != "packet_prefix" or row.get("feature_set") != "minimal":
            raise RuntimeError("Corrected 4E requires minimal packet_prefix inputs")
        if row.get("evaluation_mode") != "balanced":
            raise RuntimeError("Corrected 4E artifact is not balanced evaluation")
        if row.get("split_mode") != "source_balanced_5fold":
            raise RuntimeError("Corrected 4E artifact is not source-balanced five-fold")
        if row.get("llm_context_mode") != "blind":
            raise RuntimeError("Corrected 4E artifact is not blind-only")
        if (
            row.get("prefix_observation_policy")
            != "up_to_n_or_extracted_record_end"
        ):
            raise RuntimeError("Corrected 4E artifact has the wrong observation policy")
        prefix = int(row.get("prefix_packets") or 0)
        replicate = int(row.get("api_replicate_index", -1))
        fold = int(row.get("fold_index", -1))
        if prefix not in prefixes:
            raise RuntimeError(f"Unexpected corrected 4E prefix={prefix}")
        if int(row.get("packet_id", -1)) != int(row.get("session_id", -2)):
            raise RuntimeError("Corrected packet-prefix identity must use packet_id=session_id")
        for field in (
            "cohort_content_hash",
            "model_input_content_hash",
            "partition_identity_hash",
        ):
            if not str(row.get(field) or "").strip():
                raise RuntimeError(f"Corrected 4E row lacks {field}")
        identity = (prefix, replicate, fold, int(row["packet_id"]))
        if identity in seen:
            raise RuntimeError(f"Duplicate corrected 4E decision={identity}")
        seen.add(identity)
        expected_prefix_order = _expected_prefix_order(prefixes, replicate)
        if row.get("prefix_execution_order") != expected_prefix_order:
            raise RuntimeError("Corrected 4E prefix execution order is inconsistent")
        if int(row.get("prefix_execution_position", -1)) != expected_prefix_order.index(
            prefix
        ):
            raise RuntimeError("Corrected 4E prefix execution position is inconsistent")
        if _sha256_text(str(row.get("system_prompt") or "")) != row.get(
            "system_prompt_hash"
        ):
            raise RuntimeError("System-prompt hash mismatch")
        if _sha256_text(str(row.get("user_prompt") or "")) != row.get(
            "user_prompt_hash"
        ):
            raise RuntimeError("User-prompt hash mismatch")
        payload = _prefix_payload(row)
        observed = int(row["observed_packet_count"])
        source_count = int(row["source_session_packet_count"])
        if observed != min(prefix, source_count):
            raise RuntimeError("Observed packet count is inconsistent with prefix policy")
        if bool(row.get("extracted_record_ended_before_budget")) != (
            source_count < prefix
        ):
            raise RuntimeError(
                "Extracted-record-end flag is inconsistent with prefix policy"
            )
        if int(payload.get("observed_packet_count", -1)) != observed:
            raise RuntimeError("Prompt and result disagree on observed packet count")
        if len(payload.get("packets") or []) != observed:
            raise RuntimeError("Prompt packet array has the wrong length")
        expected_features = [
            "packet_size",
            "payload_size",
            "payload_ratio",
            "ratio_to_prev",
            "time_diff",
        ]
        if set(payload) != {
            "observation",
            "feature_set",
            "feature_names",
            "observed_packet_count",
            "packets",
        }:
            raise RuntimeError("Corrected 4E prompt payload has unexpected fields")
        if (
            payload.get("observation") != "ordered_initial_packet_rows"
            or payload.get("feature_set") != "minimal"
        ):
            raise RuntimeError("Corrected 4E prompt has the wrong observation schema")
        if payload.get("feature_names") != expected_features:
            raise RuntimeError("Corrected 4E prompt has the wrong feature schema")
        if any(
            not isinstance(packet, list) or len(packet) != len(expected_features)
            for packet in payload.get("packets") or []
        ):
            raise RuntimeError("Corrected 4E prompt packet row has the wrong width")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for packet in payload.get("packets") or []
            for value in packet
        ):
            raise RuntimeError("Corrected 4E prompt contains a non-finite numeric value")
        if any(
            key in payload
            for key in (
                "prefix_packets",
                "source_session_packet_count",
                "record_closed_before_budget",
                "extracted_record_ended_before_budget",
            )
        ):
            raise RuntimeError(
                "Prompt leaks its cap, complete-record length, or extracted-record end"
            )
        grouped[(prefix, replicate, fold)].append(row)
        parsed_payloads[(prefix, replicate, int(row["packet_id"]))] = payload
        condition_rows[(prefix, replicate, int(row["packet_id"]))] = row
        manifest_hashes[prefix].add(str(row.get("manifest_hash") or ""))
        model_input_hashes[prefix].add(
            str(row.get("model_input_content_hash") or "")
        )
        parent_subset_hashes[fold].add(
            str(row.get("balanced_parent_subset_hash") or "")
        )
        partition_hashes[fold].add(str(row.get("partition_identity_hash") or ""))
        decision_order_hashes[(replicate, fold)].add(
            str(row.get("decision_order_sha256") or "")
        )
        cohort_hashes.add(str(row.get("cohort_content_hash") or ""))
        extraction_fingerprints.add(
            str(row.get("database_extraction_fingerprint") or "")
        )
        terminal_audit = _validate_terminal_provenance(row)
        terminal_status_counts[terminal_audit["terminal_status"]] += 1
        returned_model_ids.update(terminal_audit["returned_models"])
        openrouter_route_keys.update(terminal_audit["openrouter_route_keys"])
        total_http_attempts += int(terminal_audit["http_attempt_count"])
        known_total_tokens += int(terminal_audit["known_total_tokens"])

    expected_group_keys = {
        (prefix, replicate, fold)
        for prefix in prefixes
        for replicate in range(expected_replicates)
        for fold in range(expected_folds)
    }
    if set(grouped) != expected_group_keys:
        missing = sorted(expected_group_keys - set(grouped))
        extra = sorted(set(grouped) - expected_group_keys)
        raise RuntimeError(f"Incomplete corrected 4E matrix; missing={missing}, extra={extra}")
    for key, group in grouped.items():
        if len(group) != expected_per_fold:
            raise RuntimeError(f"Corrected 4E cell {key} has {len(group)} rows")
        labels = [int(row["ground_truth"]) for row in group]
        if labels.count(0) != expected_per_fold // 2 or labels.count(1) != expected_per_fold // 2:
            raise RuntimeError(f"Corrected 4E cell {key} is not exactly balanced")
        cell_invalid_rate = _metrics(group)["invalid_rate"]
        if float(cell_invalid_rate) > float(max_terminal_invalid_rate) + 1e-12:
            raise RuntimeError(
                f"Corrected 4E cell {key} terminal-invalid rate "
                f"{cell_invalid_rate:.6f} exceeds {max_terminal_invalid_rate:.6f}"
            )
        ordered_group = sorted(
            group, key=lambda row: int(row.get("decision_order_index", -1))
        )
        if [int(row.get("decision_order_index", -1)) for row in ordered_group] != list(
            range(expected_per_fold)
        ):
            raise RuntimeError(f"Corrected 4E cell {key} has an invalid decision order")
        order_hash = _sha256_text(
            json.dumps(
                [int(row["packet_id"]) for row in ordered_group],
                separators=(",", ":"),
            )
        )
        if any(str(row.get("decision_order_sha256") or "") != order_hash for row in group):
            raise RuntimeError(f"Corrected 4E cell {key} decision-order hash is corrupt")
    if len(extraction_fingerprints) != 1 or "" in extraction_fingerprints:
        raise RuntimeError("Corrected 4E artifact mixes database extractions")
    if any(len(values) != 1 or "" in values for values in manifest_hashes.values()):
        raise RuntimeError("A corrected 4E prefix mixes or omits manifest hashes")
    if any(len(values) != 1 or "" in values for values in model_input_hashes.values()):
        raise RuntimeError("A corrected 4E prefix mixes or omits model-input hashes")
    if any(len(values) != 1 or "" in values for values in parent_subset_hashes.values()):
        raise RuntimeError("Corrected 4E rows mix or omit their frozen parent subset")
    if any(len(values) != 1 or "" in values for values in partition_hashes.values()):
        raise RuntimeError("Corrected 4E rows mix or omit fold partition identities")
    if any(len(values) != 1 or "" in values for values in decision_order_hashes.values()):
        raise RuntimeError(
            "Corrected 4E prefixes do not preserve one decision order per replicate/fold"
        )
    if len(cohort_hashes) != 1 or "" in cohort_hashes:
        raise RuntimeError("Corrected 4E prefixes do not share one frozen cohort")
    global_invalid_rate = _metrics(rows)["invalid_rate"]
    if float(global_invalid_rate) > float(max_terminal_invalid_rate) + 1e-12:
        raise RuntimeError(
            f"Corrected 4E global terminal-invalid rate {global_invalid_rate:.6f} "
            f"exceeds {max_terminal_invalid_rate:.6f}"
        )

    reference_ids: dict[tuple[int, int], set[tuple[int, int, int]]] = {}
    for prefix in prefixes:
        for replicate in range(expected_replicates):
            ids = {
                _decision_key(row)
                for fold in range(expected_folds)
                for row in grouped[(prefix, replicate, fold)]
            }
            reference_ids[(prefix, replicate)] = ids
    reference = reference_ids[(prefixes[0], 0)]
    if any(ids != reference for ids in reference_ids.values()):
        raise RuntimeError("Prefixes/API replicates do not use identical frozen decisions")
    decision_bindings: dict[tuple[int, int], dict[tuple[int, int, int], tuple]] = {}
    prefix_bindings: dict[
        tuple[int, int], dict[tuple[int, int, int], tuple]
    ] = {}
    for prefix in prefixes:
        for replicate in range(expected_replicates):
            bound = {}
            for fold in range(expected_folds):
                for row in grouped[(prefix, replicate, fold)]:
                    key = _decision_key(row)
                    bound[key] = (
                        int(row["session_id"]),
                        int(row["dataset_id"]),
                        str(row["cohort_content_hash"]),
                        str(row["partition_identity_hash"]),
                        int(row["source_session_packet_count"]),
                    )
            decision_bindings[(prefix, replicate)] = bound
    reference_binding = decision_bindings[(prefixes[0], 0)]
    if any(binding != reference_binding for binding in decision_bindings.values()):
        raise RuntimeError(
            "Prefixes/API replicates disagree on selected-session provenance"
        )
    for prefix in prefixes:
        for replicate in range(expected_replicates):
            bound = {}
            for fold in range(expected_folds):
                for row in grouped[(prefix, replicate, fold)]:
                    key = _decision_key(row)
                    bound[key] = (
                        int(row["observed_packet_count"]),
                        bool(row["extracted_record_ended_before_budget"]),
                        str(row["prefix_content_hash"]),
                    )
            prefix_bindings[(prefix, replicate)] = bound
        reference_prefix_binding = prefix_bindings[(prefix, 0)]
        if any(
            prefix_bindings[(prefix, replicate)] != reference_prefix_binding
            for replicate in range(expected_replicates)
        ):
            raise RuntimeError(
                f"Same-input API replicates disagree on prefix-{prefix} evidence"
            )
    prompt_bindings: dict[tuple[int, int, int], set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        prompt_bindings[
            (int(row["prefix_packets"]), int(row["fold_index"]), int(row["packet_id"]))
        ].add((str(row["system_prompt_hash"]), str(row["user_prompt_hash"])))
    if any(len(values) != 1 for values in prompt_bindings.values()):
        raise RuntimeError("Same-input API replicates do not preserve exact prompts")

    for replicate in range(expected_replicates):
        for fold, packet_id, _truth in sorted(reference):
            previous_payload = None
            previous_row = None
            for prefix in prefixes:
                payload = parsed_payloads[(prefix, replicate, packet_id)]
                current_row = condition_rows[(prefix, replicate, packet_id)]
                if previous_payload is not None:
                    previous_packets = previous_payload["packets"]
                    if payload["packets"][: len(previous_packets)] != previous_packets:
                        raise RuntimeError("Packet-prefix payloads are not nested")
                    if (
                        len(payload["packets"]) == len(previous_packets)
                        and payload != previous_payload
                    ):
                        raise RuntimeError(
                            "Saturated packet-prefix payload changed at a larger budget"
                        )
                    if len(payload["packets"]) == len(previous_packets) and (
                        current_row.get("system_prompt_hash"),
                        current_row.get("user_prompt_hash"),
                        current_row.get("system_prompt"),
                        current_row.get("user_prompt"),
                    ) != (
                        previous_row.get("system_prompt_hash"),
                        previous_row.get("user_prompt_hash"),
                        previous_row.get("system_prompt"),
                        previous_row.get("user_prompt"),
                    ):
                        raise RuntimeError(
                            "Saturated packet-prefix evidence produced a different prompt"
                        )
                previous_payload = payload
                previous_row = current_row

    summaries: list[dict] = []
    for prefix in prefixes:
        by_replicate = {
            replicate: [
                row
                for fold in range(expected_folds)
                for row in grouped[(prefix, replicate, fold)]
            ]
            for replicate in range(expected_replicates)
        }
        prefix_rows = [row for rows_for_rep in by_replicate.values() for row in rows_for_rep]
        unique_samples = {
            (int(row["fold_index"]), int(row["packet_id"])) for row in prefix_rows
        }
        per_fold = []
        for fold in range(expected_folds):
            rows_by_replicate_for_fold = {
                replicate: list(grouped[(prefix, replicate, fold)])
                for replicate in range(expected_replicates)
            }
            reference_fold_rows = rows_by_replicate_for_fold[0]
            per_fold.append(
                {
                    "fold_index": fold,
                    "held_out_capture_ids": sorted(
                        {
                            int(row["dataset_id"])
                            for row in reference_fold_rows
                        }
                    ),
                    "held_out_scenario_metadata_names": sorted(
                        {
                            str(row.get("held_out_scenario_metadata_name") or "")
                            for row in reference_fold_rows
                            if str(row.get("held_out_scenario_metadata_name") or "")
                        }
                    ),
                    "availability": _availability(reference_fold_rows),
                    **_mean_metrics(rows_by_replicate_for_fold),
                }
            )
        summaries.append(
            {
                "prefix_packets": prefix,
                "unique_session_count": len(unique_samples),
                "extracted_record_ended_before_budget_count_per_replicate": int(
                    sum(
                        bool(row["extracted_record_ended_before_budget"])
                        for row in prefix_rows
                    )
                    / expected_replicates
                ),
                "reaches_budget_count_per_replicate": int(
                    sum(
                        not bool(row["extracted_record_ended_before_budget"])
                        for row in prefix_rows
                    )
                    / expected_replicates
                ),
                "unique_model_inputs_per_replicate": int(
                    len(
                        {
                            str(row["prefix_content_hash"])
                            for row in prefix_rows
                            if int(row["api_replicate_index"]) == 0
                        }
                    )
                ),
                "availability": _availability(by_replicate[0]),
                "per_fold_primary": per_fold,
                "across_fold_descriptive": _fold_descriptive(per_fold),
                "repeated_call_consistency": _replicate_consistency(prefix_rows),
                **_mean_metrics(by_replicate),
            }
        )

    transitions: list[dict] = []
    row_lookup = {
        (
            int(row["prefix_packets"]),
            int(row["api_replicate_index"]),
            int(row["fold_index"]),
            int(row["packet_id"]),
        ): row
        for row in rows
    }
    for lower, upper in zip(prefixes, prefixes[1:]):
        changed_from_rows: list[dict] = []
        changed_to_rows: list[dict] = []
        unchanged_from_rows: list[dict] = []
        unchanged_to_rows: list[dict] = []
        changed_unique: set[tuple[int, int, int]] = set()
        corrected = worsened = unchanged = 0
        changed_corrected = changed_worsened = changed_unchanged = 0
        saturated_corrected = saturated_worsened = saturated_unchanged = 0
        evidence_changed = 0
        for replicate in range(expected_replicates):
            for fold, packet_id, truth in reference:
                left = row_lookup[(lower, replicate, fold, packet_id)]
                right = row_lookup[(upper, replicate, fold, packet_id)]
                changed = left["prefix_content_hash"] != right["prefix_content_hash"]
                if changed:
                    evidence_changed += 1
                    changed_from_rows.append(left)
                    changed_to_rows.append(right)
                    changed_unique.add((fold, packet_id, truth))
                else:
                    unchanged_from_rows.append(left)
                    unchanged_to_rows.append(right)
                left_ok = int(left.get("prediction", -1)) == truth
                right_ok = int(right.get("prediction", -1)) == truth
                if not left_ok and right_ok:
                    corrected += 1
                    if changed:
                        changed_corrected += 1
                    else:
                        saturated_corrected += 1
                elif left_ok and not right_ok:
                    worsened += 1
                    if changed:
                        changed_worsened += 1
                    else:
                        saturated_worsened += 1
                else:
                    unchanged += 1
                    if changed:
                        changed_unchanged += 1
                    else:
                        saturated_unchanged += 1
        from_metrics = _metrics(changed_from_rows)
        to_metrics = _metrics(changed_to_rows)
        unchanged_from_metrics = _metrics(unchanged_from_rows)
        unchanged_to_metrics = _metrics(unchanged_to_rows)
        support_by_fold_and_label = []
        changed_metrics_by_fold = []
        for fold in range(expected_folds):
            support_by_fold_and_label.append(
                {
                    "fold_index": fold,
                    "changed_unique_support_0": sum(
                        item[0] == fold and item[2] == 0 for item in changed_unique
                    ),
                    "changed_unique_support_1": sum(
                        item[0] == fold and item[2] == 1 for item in changed_unique
                    ),
                }
            )
            from_by_replicate = {
                replicate: [
                    row
                    for row in changed_from_rows
                    if int(row["api_replicate_index"]) == replicate
                    and int(row["fold_index"]) == fold
                ]
                for replicate in range(expected_replicates)
            }
            to_by_replicate = {
                replicate: [
                    row
                    for row in changed_to_rows
                    if int(row["api_replicate_index"]) == replicate
                    and int(row["fold_index"]) == fold
                ]
                for replicate in range(expected_replicates)
            }
            fold_from = _mean_metrics(from_by_replicate)
            fold_to = _mean_metrics(to_by_replicate)
            changed_metrics_by_fold.append(
                {
                    "fold_index": fold,
                    "held_out_capture_ids": sorted(
                        {
                            int(
                                row_lookup[
                                    (lower, 0, reference_fold, packet_id)
                                ]["dataset_id"]
                            )
                            for reference_fold, packet_id, _truth in reference
                            if reference_fold == fold
                        }
                    ),
                    "changed_unique_support_0": support_by_fold_and_label[-1][
                        "changed_unique_support_0"
                    ],
                    "changed_unique_support_1": support_by_fold_and_label[-1][
                        "changed_unique_support_1"
                    ],
                    "from_prefix": fold_from,
                    "to_prefix": fold_to,
                    "delta_mean_over_api_replicates": {
                        name: (
                            None
                            if fold_from["mean_over_api_replicates"].get(name)
                            is None
                            or fold_to["mean_over_api_replicates"].get(name)
                            is None
                            else float(
                                fold_to["mean_over_api_replicates"][name]
                            )
                            - float(
                                fold_from["mean_over_api_replicates"][name]
                            )
                        )
                        for name in (
                            "accuracy",
                            "balanced_accuracy",
                            "specificity",
                            "policy_positive_recall",
                            "f1_positive",
                            "predicted_positive_rate",
                        )
                    },
                }
            )
        transitions.append(
            {
                "from_prefix_packets": lower,
                "to_prefix_packets": upper,
                "n_paired_decisions": len(reference) * expected_replicates,
                "evidence_changed_count": evidence_changed,
                "evidence_changed_unique_session_count": len(changed_unique),
                "evidence_unchanged_count": len(reference) * expected_replicates - evidence_changed,
                "changed_unique_support_by_fold_and_label": support_by_fold_and_label,
                "changed_evidence_metrics_by_fold": changed_metrics_by_fold,
                "decision_count_unit": "api_replicate_decision",
                "all_decisions_errors_corrected_count": corrected,
                "all_decisions_correct_calls_reversed_count": worsened,
                "all_decisions_correctness_unchanged_count": unchanged,
                "changed_evidence_errors_corrected_count": changed_corrected,
                "changed_evidence_correct_calls_reversed_count": changed_worsened,
                "changed_evidence_correctness_unchanged_count": changed_unchanged,
                "unchanged_evidence_errors_corrected_count": saturated_corrected,
                "unchanged_evidence_correct_calls_reversed_count": saturated_worsened,
                "unchanged_evidence_correctness_unchanged_count": saturated_unchanged,
                "changed_evidence_subset_from_metrics": from_metrics,
                "changed_evidence_subset_to_metrics": to_metrics,
                "changed_evidence_subset_delta": {
                    name: (
                        None
                        if from_metrics.get(name) is None or to_metrics.get(name) is None
                        else float(to_metrics[name]) - float(from_metrics[name])
                    )
                    for name in (
                        "accuracy", "balanced_accuracy", "specificity",
                        "policy_positive_recall", "f1_positive",
                        "predicted_positive_rate",
                    )
                },
                "unchanged_evidence_stochastic_control_from_metrics": (
                    unchanged_from_metrics
                ),
                "unchanged_evidence_stochastic_control_to_metrics": (
                    unchanged_to_metrics
                ),
                "unchanged_evidence_stochastic_control_delta": {
                    name: (
                        None
                        if unchanged_from_metrics.get(name) is None
                        or unchanged_to_metrics.get(name) is None
                        else float(unchanged_to_metrics[name])
                        - float(unchanged_from_metrics[name])
                    )
                    for name in (
                        "accuracy",
                        "balanced_accuracy",
                        "specificity",
                        "policy_positive_recall",
                        "f1_positive",
                        "predicted_positive_rate",
                    )
                },
            }
        )

    return {
        "artifact": str(path.resolve()),
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "run_id": next(iter(run_ids)),
        "requested_provider": next(iter(providers)),
        "requested_model": next(iter(models)),
        "database_extraction_fingerprint": next(iter(extraction_fingerprints)),
        "manifest_hash_by_prefix": {
            str(prefix): next(iter(manifest_hashes[prefix])) for prefix in prefixes
        },
        "model_input_content_hash_by_prefix": {
            str(prefix): next(iter(model_input_hashes[prefix]))
            for prefix in prefixes
        },
        "cohort_content_hash": next(iter(cohort_hashes)),
        "partition_identity_hash_by_fold": {
            str(fold): next(iter(partition_hashes[fold]))
            for fold in range(expected_folds)
        },
        "prefix_execution_order_by_api_replicate": {
            str(replicate): _expected_prefix_order(prefixes, replicate)
            for replicate in range(expected_replicates)
        },
        "decision_order_sha256_by_api_replicate_and_fold": {
            f"{replicate}:{fold}": next(
                iter(decision_order_hashes[(replicate, fold)])
            )
            for replicate in range(expected_replicates)
            for fold in range(expected_folds)
        },
        "balanced_parent_subset_hash_by_fold": {
            str(fold): next(iter(parent_subset_hashes[fold]))
            for fold in range(expected_folds)
        },
        "n_terminal_decisions": len(rows),
        "terminal_status_counts": dict(sorted(terminal_status_counts.items())),
        "returned_model_ids": sorted(returned_model_ids),
        "openrouter_route_keys": sorted(openrouter_route_keys),
        "retry_inclusive_http_attempt_count": int(total_http_attempts),
        "retry_inclusive_known_total_tokens": int(known_total_tokens),
        "maximum_terminal_invalid_rate": float(max_terminal_invalid_rate),
        "terminal_invalid_rate": float(global_invalid_rate),
        "n_unique_sessions": len(reference),
        "decision_identity_sha256": _sha256_text(
            json.dumps(sorted(reference), separators=(",", ":"))
        ),
        "prompt_matrix_sha256": _sha256_text(
            json.dumps(
                sorted(
                    (
                        int(row["prefix_packets"]),
                        int(row["api_replicate_index"]),
                        int(row["fold_index"]),
                        int(row["packet_id"]),
                        str(row["system_prompt_hash"]),
                        str(row["user_prompt_hash"]),
                    )
                    for row in rows
                ),
                separators=(",", ":"),
            )
        ),
        "extracted_record_end_only_shortcut_baseline": _record_end_only_shortcut(
            rows, prefixes
        ),
        "prefix_results": summaries,
        "adjacent_prefix_transitions": transitions,
    }


def _validate_journal(
    path: Path,
    provider_audit: dict,
    *,
    prefixes: tuple[int, ...],
    expected_replicates: int,
    expected_per_fold: int,
    expected_folds: int,
) -> dict:
    """Bind every paid corrected-4E decision to its durable recovery journal."""
    events = _load_journal(path)
    provider = str(provider_audit["requested_provider"])
    requested_model = str(provider_audit["requested_model"])
    run_id = str(provider_audit["run_id"])
    final_rows = [
        row
        for row in _load_rows(Path(provider_audit["artifact"]))
        if row.get("record_type") == "test_prediction"
    ]
    starts = [event for event in events if event.get("record_type") == "run_start"]
    if len(starts) != 1:
        raise RuntimeError(
            f"{provider} corrected 4E journal requires exactly one run_start"
        )
    start = starts[0]
    if str(start.get("run_id") or "") != run_id:
        raise RuntimeError(f"{provider} journal/final run ID mismatch")
    payload = start.get("run_signature_payload")
    if not isinstance(payload, dict):
        raise RuntimeError(f"{provider} journal lacks its recovery payload")
    if str(start.get("run_signature") or "") != _canonical_sha256(payload):
        raise RuntimeError(f"{provider} recovery signature is corrupt")
    expected_payload = {
        "recovery_schema_version": 2,
        "wire_attempt_journal_schema_version": 1,
        "provider": provider,
        "requested_model": requested_model,
        "provider_model": requested_model,
        "evaluation_mode": "balanced",
        "split_mode": "source_balanced_5fold",
        "include_censored": False,
        "context_modes": ["blind"],
        "allowed_repeat_indices": list(range(expected_folds)),
        "budget_profile": "corrected_4e",
        "balanced_samples_per_repeat": expected_per_fold,
        "balanced_parent_samples_per_repeat": 200,
        "packet_prefix_budgets": list(prefixes),
        "packet_prefix_observation_policy": "up_to_n_or_extracted_record_end",
        "api_replicates": expected_replicates,
        "family_stratified_balanced": True,
        "memory_family_mode": "neutral",
        "openai_api_path": "responses",
        "decision_execution_order": (
            "outcome_blind_sha256_rank_v1_by_fold_and_api_replicate"
        ),
    }
    for field, expected in expected_payload.items():
        if payload.get(field) != expected:
            raise RuntimeError(
                f"{provider} corrected 4E recovery mismatch for {field}: "
                f"{payload.get(field)!r} != {expected!r}"
            )
    expected_schedule = [
        {
            "api_replicate_index": replicate,
            "prefix_packets": _expected_prefix_order(prefixes, replicate),
        }
        for replicate in range(expected_replicates)
    ]
    if payload.get("prefix_execution_order_schedule") != expected_schedule:
        raise RuntimeError(f"{provider} journal has the wrong prefix schedule")
    specs = payload.get("specs")
    if not isinstance(specs, list) or len(specs) != len(prefixes):
        raise RuntimeError(f"{provider} journal does not bind all prefix specs")
    specs_by_prefix = {int(spec.get("prefix_packets", -1)): spec for spec in specs}
    if set(specs_by_prefix) != set(prefixes):
        raise RuntimeError(f"{provider} journal prefix specs are incomplete")
    for prefix, spec in specs_by_prefix.items():
        expectations = {
            "sample_unit": "packet_prefix",
            "feature_set": "minimal",
            "evaluation_mode": "balanced",
            "split_mode": "source_balanced_5fold",
            "window_seconds": None,
            "prefix_observation_policy": "up_to_n_or_extracted_record_end",
            "include_censored": False,
            "allow_capped_sensitivity": False,
        }
        for field, expected in expectations.items():
            if spec.get(field) != expected:
                raise RuntimeError(
                    f"{provider} journal prefix-{prefix} spec mismatch for {field}"
                )
    bindings = payload.get("manifest_bindings")
    if not isinstance(bindings, list) or len(bindings) != len(prefixes):
        raise RuntimeError(f"{provider} journal lacks all frozen manifest bindings")
    bindings_by_prefix = {
        int(binding.get("prefix_packets", -1)): binding for binding in bindings
    }
    if set(bindings_by_prefix) != set(prefixes):
        raise RuntimeError(f"{provider} manifest-binding prefixes are incomplete")
    for prefix, binding in bindings_by_prefix.items():
        expected_binding = {
            "sample_unit": "packet_prefix",
            "feature_set": "minimal",
            "prefix_observation_policy": "up_to_n_or_extracted_record_end",
            "manifest_hash": provider_audit["manifest_hash_by_prefix"][str(prefix)],
            "cohort_content_hash": provider_audit["cohort_content_hash"],
            "model_input_content_hash": provider_audit[
                "model_input_content_hash_by_prefix"
            ][str(prefix)],
            "database_extraction_fingerprint": provider_audit[
                "database_extraction_fingerprint"
            ],
        }
        for field, expected in expected_binding.items():
            if binding.get(field) != expected:
                raise RuntimeError(
                    f"{provider} manifest binding mismatch for prefix={prefix}, "
                    f"field={field}"
                )
    if payload.get("invalid_output_policy") != {
        "test": "count_as_wrong",
        "validation": "exclude_from_threshold_fit",
        "insufficient_calibration": "fixed_0.5_fallback",
        "fallback_threshold": 0.5,
    }:
        raise RuntimeError(f"{provider} journal invalid-output policy changed")
    if int(payload.get("provider_retry_max", -1)) != 3:
        raise RuntimeError(f"{provider} journal retry budget is not three attempts")
    expected_rpm = 20.0 if provider == "openrouter" else 50.0
    if not _close(payload.get("provider_requests_per_minute"), expected_rpm):
        raise RuntimeError(f"{provider} journal request rate changed")
    if {
        float(row.get("requested_requests_per_minute", -1.0)) for row in final_rows
    } != {expected_rpm}:
        raise RuntimeError(f"{provider} final rows do not preserve one request rate")
    semantics = payload.get("request_semantics")
    if not isinstance(semantics, dict):
        raise RuntimeError(f"{provider} journal lacks request semantics")
    semantic_expectations = {
        "classification_label_vocabulary": "policy",
        "response_format": "json_schema",
        "session_requested_max_tokens": 256,
        "configured_default_max_tokens": 512,
        "configured_legacy_temperature": 0.0,
        "retry_max": 3,
        "retry_delay_seconds": 5.0,
        "requests_per_minute": expected_rpm,
        "sdk_automatic_retries": 0,
    }
    if provider == "openai":
        semantic_expectations.update(
            {
                "openai_effective_temperature": None,
                "openai_sampling_parameters": "temperature_omitted",
                "openai_reasoning_effort": "medium",
                "openai_text_verbosity": "low",
                "openai_effective_max_output_tokens": 2048,
            }
        )
    elif provider == "anthropic":
        semantic_expectations.update(
            {
                "anthropic_effort": "medium",
                "anthropic_thinking": {"type": "adaptive"},
                "anthropic_effective_temperature": None,
                "anthropic_sampling_parameters": "omitted",
                "anthropic_effective_max_output_tokens": 2048,
            }
        )
    else:
        preference_values = {
            json.dumps(
                row.get("requested_openrouter_provider_preferences"),
                sort_keys=True,
                separators=(",", ":"),
            )
            for row in final_rows
        }
        if len(preference_values) != 1:
            raise RuntimeError("OpenRouter final rows mix routing preferences")
        expected_preferences = json.loads(next(iter(preference_values)))
        semantic_expectations.update(
            {
                "openrouter_base_url": "https://openrouter.ai/api/v1",
                "openrouter_reasoning": {"enabled": True},
                "openrouter_provider_preferences": expected_preferences,
                "openrouter_router_metadata": "enabled",
                "openrouter_response_cache": "false",
                "openrouter_effective_temperature": None,
                "openrouter_sampling_parameters": "omitted",
                "openrouter_effective_max_output_tokens": 2048,
            }
        )
        if payload.get("openrouter_transport_sdk") != "openai":
            raise RuntimeError("OpenRouter journal lacks transport-SDK binding")
    for field, expected in semantic_expectations.items():
        if semantics.get(field) != expected:
            raise RuntimeError(
                f"{provider} journal request semantics mismatch for {field}"
            )
    if (
        not str(payload.get("llm_config_sha256") or "")
        or not isinstance(payload.get("code_sha256"), dict)
        or not payload["code_sha256"]
        or any(not str(value or "") for value in payload["code_sha256"].values())
    ):
        raise RuntimeError(f"{provider} journal lacks code/configuration hashes")
    sdk_versions = payload.get("provider_sdk_versions")
    if not isinstance(sdk_versions, dict) or any(
        not str(sdk_versions.get(name) or "") for name in ("openai", "anthropic")
    ):
        raise RuntimeError(f"{provider} journal lacks provider SDK versions")

    final_by_key = {
        _journal_identity(row, record_type="test_api_attempt"): row
        for row in final_rows
    }
    if len(final_by_key) != len(final_rows):
        raise RuntimeError(f"{provider} final artifact has duplicate journal identities")
    terminal_by_key: dict[tuple, dict] = {}
    interruptions_by_key: defaultdict[tuple, list[dict]] = defaultdict(list)
    wire_starts: dict[tuple[tuple, int], dict] = {}
    wire_completions: dict[tuple[tuple, int], dict] = {}
    frozen_binding_fields = (
        "run_id",
        "experiment",
        "llm_context_mode",
        "api_replicate_index",
        "fold_index",
        "packet_id",
        "session_id",
        "dataset_id",
        "ground_truth",
        "manifest_hash",
        "cohort_content_hash",
        "model_input_content_hash",
        "database_extraction_fingerprint",
        "system_prompt",
        "user_prompt",
        "system_prompt_hash",
        "user_prompt_hash",
        "requested_provider",
        "requested_model",
        "study",
        "prefix_packets",
        "prefix_observation_policy",
        "observed_packet_count",
        "source_session_packet_count",
        "extracted_record_ended_before_budget",
        "prefix_content_hash",
        "balanced_parent_subset_hash",
        "prefix_execution_order",
        "prefix_execution_position",
        "decision_order_index",
        "decision_order_sha256",
    )
    for event in events:
        record_type = str(event.get("record_type") or "")
        if str(event.get("journal_event_id") or "") != _journal_event_digest(event):
            raise RuntimeError(f"{provider} journal event identity digest is corrupt")
        if record_type == "run_start":
            continue
        if str(event.get("run_id") or "") != run_id:
            raise RuntimeError(f"{provider} journal contains a foreign run ID")
        if str(event.get("requested_provider") or "") != provider:
            raise RuntimeError(f"{provider} journal contains a foreign provider")
        if str(event.get("requested_model") or "") != requested_model:
            raise RuntimeError(f"{provider} journal contains a foreign model")
        if record_type in {"wire_attempt_started", "wire_attempt_completed"}:
            if str(event.get("interrupted_record_type") or "") != "test_api_attempt":
                raise RuntimeError(
                    f"{provider} corrected 4E wire event has a foreign stage"
                )
            key = _journal_identity(event, record_type="test_api_attempt")
            if key not in final_by_key:
                raise RuntimeError(
                    f"{provider} wire attempt is not bound to a final decision"
                )
            frozen_final = final_by_key[key]
            for field in frozen_binding_fields:
                if event.get(field) != frozen_final.get(field):
                    raise RuntimeError(
                        f"{provider} wire/final mismatch for field={field}"
                    )
            decision_key = _journal_decision_digest(
                event, record_type="test_api_attempt"
            )
            attempt_index = int(event.get("attempt_index", -1))
            if (
                str(event.get("decision_key") or "") != decision_key
                or attempt_index not in {1, 2, 3}
                or str(event.get("attempt_key") or "")
                != _wire_attempt_digest(decision_key, attempt_index)
                or int(event.get("wire_attempt_schema_version", -1)) != 1
            ):
                raise RuntimeError(
                    f"{provider} wire attempt identity/schema is corrupt"
                )
            wire_attempt = event.get("wire_attempt")
            if (
                not isinstance(wire_attempt, dict)
                or int(wire_attempt.get("attempt_index", -1)) != attempt_index
                or str(wire_attempt.get("api_path") or "")
                != {
                    "openai": "openai_responses",
                    "anthropic": "anthropic_messages",
                    "openrouter": "openrouter_chat_completions",
                }[provider]
            ):
                raise RuntimeError(f"{provider} wire attempt payload is malformed")
            wire_key = (key, attempt_index)
            if record_type == "wire_attempt_started":
                if wire_key in wire_starts or wire_key in wire_completions:
                    raise RuntimeError(f"{provider} duplicates/reorders a wire start")
                if (
                    event.get("provider_request_id") is not None
                    or wire_attempt.get("provider_request_id") is not None
                    or wire_attempt.get("status") is not None
                    or wire_attempt.get("requested_provider") != provider
                    or wire_attempt.get("requested_model") != requested_model
                    or int(wire_attempt.get("requested_max_output_tokens", -1)) != 2048
                    or not str(wire_attempt.get("queried_at_utc") or "")
                ):
                    raise RuntimeError(f"{provider} wire start payload is inconsistent")
                wire_starts[wire_key] = event
            else:
                if wire_key not in wire_starts or wire_key in wire_completions:
                    raise RuntimeError(
                        f"{provider} wire completion lacks one prior unique start"
                    )
                if event.get("provider_request_id") != wire_attempt.get(
                    "provider_request_id"
                ):
                    raise RuntimeError(
                        f"{provider} wire completion request ID is inconsistent"
                    )
                started = wire_starts[wire_key]["wire_attempt"]
                if (
                    started.get("queried_at_utc") != wire_attempt.get("queried_at_utc")
                    or not _close(
                        started.get("throttle_wait_seconds_before_attempt"),
                        wire_attempt.get("throttle_wait_seconds_before_attempt"),
                    )
                ):
                    raise RuntimeError(
                        f"{provider} wire start/completion payloads disagree"
                    )
                wire_completions[wire_key] = event
            continue
        if record_type == "execution_interruption":
            if str(event.get("interrupted_record_type") or "") != "test_api_attempt":
                raise RuntimeError(
                    f"{provider} corrected 4E interruption has a foreign stage"
                )
            key = _journal_identity(event, record_type="test_api_attempt")
            if key not in final_by_key:
                raise RuntimeError(
                    f"{provider} interruption is not bound to a final decision"
                )
            frozen_final = final_by_key[key]
            for field in frozen_binding_fields:
                if event.get(field) != frozen_final.get(field):
                    raise RuntimeError(
                        f"{provider} interruption/final mismatch for field={field}"
                    )
            history = event.get("attempt_history")
            if not isinstance(history, list) or not history:
                raise RuntimeError(f"{provider} interruption has no attempt history")
            if [int(item.get("attempt_index", -1)) for item in history] != list(
                range(1, len(history) + 1)
            ):
                raise RuntimeError(f"{provider} interruption attempts are non-contiguous")
            if str(history[-1].get("status")) != "execution_interruption":
                raise RuntimeError(f"{provider} interruption lacks its wire stop")
            for attempt_index, attempt in enumerate(history, start=1):
                wire_key = (key, attempt_index)
                if wire_key not in wire_completions:
                    raise RuntimeError(
                        f"{provider} interruption precedes its wire completion"
                    )
                if wire_completions[wire_key].get("wire_attempt") != attempt:
                    raise RuntimeError(
                        f"{provider} interruption/wire history mismatch"
                    )
            previous = interruptions_by_key[key]
            if previous:
                prior = previous[-1]["attempt_history"]
                if len(history) <= len(prior) or history[: len(prior)] != prior:
                    raise RuntimeError(
                        f"{provider} interruption history is not cumulative"
                    )
            interruptions_by_key[key].append(event)
            continue
        if record_type != "test_api_attempt":
            raise RuntimeError(
                f"{provider} corrected 4E journal has unexpected event={record_type!r}"
            )
        if str(event.get("decision_key") or "") != _journal_decision_digest(event):
            raise RuntimeError(f"{provider} terminal decision-key digest is corrupt")
        key = _journal_identity(event)
        if key in terminal_by_key:
            raise RuntimeError(f"{provider} journal duplicates a terminal decision")
        history = event.get("attempt_history")
        if not isinstance(history, list) or not history:
            raise RuntimeError(f"{provider} terminal decision has no attempt history")
        for attempt_index, attempt in enumerate(history, start=1):
            wire_key = (key, attempt_index)
            if wire_key not in wire_completions:
                raise RuntimeError(
                    f"{provider} terminal decision precedes its wire completion"
                )
            if wire_completions[wire_key].get("wire_attempt") != attempt:
                raise RuntimeError(f"{provider} terminal/wire history mismatch")
        terminal_by_key[key] = event
    if set(terminal_by_key) != set(final_by_key):
        raise RuntimeError(
            f"{provider} journal/final decision identities are not identical"
        )
    expected_wire_keys: set[tuple[tuple, int]] = set()
    for key, final in final_by_key.items():
        terminal = terminal_by_key[key]
        for field, value in final.items():
            if field == "record_type":
                continue
            if terminal.get(field) != value:
                raise RuntimeError(
                    f"{provider} journal/final mismatch for field={field}, key={key}"
                )
        final_history = final.get("attempt_history")
        if not isinstance(final_history, list):
            raise RuntimeError(f"{provider} final decision has no attempt history")
        for attempt_index, attempt in enumerate(final_history, start=1):
            wire_key = (key, attempt_index)
            expected_wire_keys.add(wire_key)
            if wire_key not in wire_starts or wire_key not in wire_completions:
                raise RuntimeError(
                    f"{provider} final attempt lacks exact write-ahead coverage"
                )
            if wire_completions[wire_key].get("wire_attempt") != attempt:
                raise RuntimeError(
                    f"{provider} wire completion/final history mismatch"
                )
        interruption_positions = [
            index + 1
            for index, attempt in enumerate(final_history)
            if str(attempt.get("status")) == "execution_interruption"
        ]
        event_positions = [
            len(event["attempt_history"]) for event in interruptions_by_key.get(key, [])
        ]
        if event_positions != interruption_positions:
            raise RuntimeError(
                f"{provider} interruption events do not exactly cover the final history"
            )
        for event in interruptions_by_key.get(key, []):
            prefix_history = event["attempt_history"]
            if final_history[: len(prefix_history)] != prefix_history:
                raise RuntimeError(
                    f"{provider} terminal history does not preserve interruption calls"
                )
    if set(wire_starts) != expected_wire_keys or set(wire_completions) != expected_wire_keys:
        raise RuntimeError(
            f"{provider} wire-attempt journal contains missing or extra calls"
        )
    expected_terminal_count = (
        len(prefixes) * expected_replicates * expected_folds * expected_per_fold
    )
    if len(terminal_by_key) != expected_terminal_count:
        raise RuntimeError(f"{provider} journal terminal decision count is wrong")
    return {
        "journal": str(path.resolve()),
        "journal_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "run_id": run_id,
        "run_signature": str(start["run_signature"]),
        "terminal_decision_count": len(terminal_by_key),
        "execution_interruption_event_count": sum(
            len(value) for value in interruptions_by_key.values()
        ),
        "wire_attempt_start_count": len(wire_starts),
        "wire_attempt_completion_count": len(wire_completions),
        "provider_sdk_versions": dict(sdk_versions),
        "recovery_manifest_binding_count": len(bindings),
    }


def _local_subset_metrics(local_path: Path, provider_audit: dict) -> list[dict]:
    rows = [
        row
        for row in _load_rows(local_path)
        if row.get("record_type") == "sample_prediction"
        and row.get("algorithm") == "RF"
        and row.get("study") == "corrected_4e_bounded_packet_observation"
    ]
    if not rows:
        raise RuntimeError("Local artifact has no corrected-4E RF sample predictions")
    by_prefix: dict[int, dict[tuple[int, int], dict]] = defaultdict(dict)
    for row in rows:
        if (
            row.get("sample_unit") != "packet_prefix"
            or row.get("feature_set") != "minimal"
            or row.get("evaluation_mode") != "balanced"
            or row.get("split_mode") != "source_balanced_5fold"
            or row.get("prefix_observation_policy")
            != "up_to_n_or_extracted_record_end"
        ):
            raise RuntimeError("Local RF artifact has the wrong corrected-4E scope")
        if str(row.get("database_extraction_fingerprint") or "") != str(
            provider_audit["database_extraction_fingerprint"]
        ):
            raise RuntimeError("Local RF and hosted-model artifacts use different extractions")
        key = (int(row["fold_index"]), int(row["packet_id"]))
        prefix = int(row["prefix_packets"])
        expected_manifest = provider_audit["manifest_hash_by_prefix"].get(str(prefix))
        if not expected_manifest or str(row.get("manifest_hash") or "") != expected_manifest:
            raise RuntimeError(
                f"Local RF and hosted-model prefix-{prefix} manifests do not match"
            )
        if key in by_prefix[prefix]:
            raise RuntimeError("Duplicate local corrected-4E RF prediction")
        by_prefix[prefix][key] = row

    # Provider results identify the exact 40-row/fold budgeted subset. Re-read
    # their prompt artifact so the local comparator cannot select a different cohort.
    provider_rows = [
        row
        for row in _load_rows(Path(provider_audit["artifact"]))
        if row.get("record_type") == "test_prediction"
        and int(row.get("api_replicate_index", -1)) == 0
    ]
    selected_by_prefix: dict[int, dict[tuple[int, int], dict]] = defaultdict(dict)
    for row in provider_rows:
        prefix = int(row["prefix_packets"])
        key = (int(row["fold_index"]), int(row["packet_id"]))
        if key in selected_by_prefix[prefix]:
            raise RuntimeError("Provider artifact duplicates its selected 4E cohort")
        selected_by_prefix[prefix][key] = row
    output = []
    for prefix in sorted(selected_by_prefix):
        selected_rows = selected_by_prefix[prefix]
        selected = set(selected_rows)
        missing = selected - set(by_prefix[prefix])
        if missing:
            raise RuntimeError(
                f"Local RF artifact lacks {len(missing)} selected prefix-{prefix} rows"
            )
        subset = []
        for key in sorted(selected):
            local_row = by_prefix[prefix][key]
            provider_row = selected_rows[key]
            for field in (
                "session_id",
                "dataset_id",
                "ground_truth",
                "cohort_content_hash",
                "model_input_content_hash",
                "prefix_content_hash",
                "observed_packet_count",
                "source_session_packet_count",
                "extracted_record_ended_before_budget",
            ):
                if local_row.get(field) != provider_row.get(field):
                    raise RuntimeError(
                        "Local RF and hosted-model selected decisions disagree on "
                        f"field={field}, prefix={prefix}, key={key}"
                    )
            subset.append(local_row)
        per_fold = []
        for fold in sorted({int(row["fold_index"]) for row in subset}):
            fold_rows = [
                row for row in subset if int(row["fold_index"]) == fold
            ]
            per_fold.append(
                {
                    "fold_index": fold,
                    "held_out_capture_ids": sorted(
                        {int(row["dataset_id"]) for row in fold_rows}
                    ),
                    "metrics": _metrics(fold_rows),
                }
            )
        output.append(
            {
                "prefix_packets": prefix,
                "per_fold_primary": per_fold,
                "across_fold_descriptive": _fold_descriptive(per_fold),
                **_metrics(subset),
            }
        )
    return output


def _matched_full_session_reference(
    full_path: Path,
    provider_audits: list[dict],
    *,
    expected_api_replicates: int,
    expected_test_per_fold: int,
) -> dict:
    rows = [
        row
        for row in _load_rows(full_path)
        if row.get("record_type") == "test_prediction"
        and row.get("llm_context_mode") == "blind"
    ]
    if not rows:
        raise RuntimeError(f"No blind full-session test rows in {full_path}")
    for row in rows:
        if (
            row.get("sample_unit") != "session_sequence"
            or row.get("feature_set") != "minimal"
            or row.get("evaluation_mode") != "balanced"
            or row.get("split_mode") != "source_balanced_5fold"
            or bool(row.get("include_censored"))
        ):
            raise RuntimeError(
                "Full-session reference has the wrong paper-primary scope"
            )
    providers = {str(row.get("requested_provider") or "") for row in rows}
    models = {str(row.get("requested_model") or "") for row in rows}
    if len(providers) != 1 or len(models) != 1:
        raise RuntimeError("Full-session reference mixes provider/model identities")
    provider = next(iter(providers))
    model = next(iter(models))
    matching = [
        audit
        for audit in provider_audits
        if audit["requested_provider"] == provider
        and audit["requested_model"] == model
    ]
    if len(matching) != 1:
        raise RuntimeError(
            f"Full-session provider/model={provider}/{model} lacks one exact "
            "corrected-4E counterpart"
        )
    prefix_audit = matching[0]
    if {str(row.get("database_extraction_fingerprint") or "") for row in rows} != {
        prefix_audit["database_extraction_fingerprint"]
    }:
        raise RuntimeError("Full-session and corrected-4E artifacts use different extractions")

    full_groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in rows:
        full_groups[
            (
                int(row.get("api_replicate_index", -1)),
                int(row.get("fold_index", -1)),
            )
        ].append(row)
    expected_full_groups = {
        (replicate, fold)
        for replicate in range(expected_api_replicates)
        for fold in range(len(prefix_audit["balanced_parent_subset_hash_by_fold"]))
    }
    if set(full_groups) != expected_full_groups:
        raise RuntimeError("Full-session reference has an incomplete replicate/fold matrix")
    reference_parent_ids: dict[int, set[int]] = {}
    for (replicate, fold), group in sorted(full_groups.items()):
        ids = [int(row["packet_id"]) for row in group]
        if len(ids) != expected_test_per_fold or len(set(ids)) != expected_test_per_fold:
            raise RuntimeError(
                f"Full-session replicate/fold={(replicate, fold)} does not contain "
                f"exactly {expected_test_per_fold} unique decisions"
            )
        labels = [int(row["ground_truth"]) for row in group]
        if labels.count(0) != expected_test_per_fold // 2 or labels.count(1) != expected_test_per_fold // 2:
            raise RuntimeError("Full-session parent fold is not exactly balanced")
        id_set = set(ids)
        if fold not in reference_parent_ids:
            reference_parent_ids[fold] = id_set
        elif id_set != reference_parent_ids[fold]:
            raise RuntimeError("Full-session API replicates use different parent IDs")
        parent_hash = _sha256_text(
            json.dumps(sorted(ids), separators=(",", ":"))
        )
        expected_hash = prefix_audit["balanced_parent_subset_hash_by_fold"].get(
            str(fold)
        )
        if parent_hash != expected_hash:
            raise RuntimeError(
                f"Full-session fold={fold} does not match the frozen 4E parent subset"
            )

    all_prefix_rows = [
        row
        for row in _load_rows(Path(prefix_audit["artifact"]))
        if row.get("record_type") == "test_prediction"
    ]
    minimum_prefix = min(int(row["prefix_packets"]) for row in all_prefix_rows)
    prefix_rows = [
        row
        for row in all_prefix_rows
        if int(row.get("prefix_packets", -1)) == minimum_prefix
        and int(row.get("api_replicate_index", -1)) == 0
    ]
    selected_reference: dict[tuple[int, int], dict] = {}
    for row in prefix_rows:
        key = (int(row["fold_index"]), int(row["packet_id"]))
        if key in selected_reference:
            raise RuntimeError("Corrected-4E reference duplicates a selected decision")
        selected_reference[key] = row
    selected = set(selected_reference)
    for fold, parent_ids in reference_parent_ids.items():
        selected_fold = {
            packet_id for selected_fold, packet_id in selected if selected_fold == fold
        }
        if not selected_fold <= parent_ids:
            raise RuntimeError("Corrected-4E selected IDs are outside the parent cohort")
    by_replicate: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        key = (int(row["fold_index"]), int(row["packet_id"]))
        if key in selected:
            prefix_row = selected_reference[key]
            for field in (
                "session_id",
                "dataset_id",
                "ground_truth",
                "cohort_content_hash",
                "partition_identity_hash",
                "database_extraction_fingerprint",
            ):
                if row.get(field) != prefix_row.get(field):
                    raise RuntimeError(
                        "Full-session and corrected-4E selected decisions disagree on "
                        f"field={field}, key={key}"
                    )
            by_replicate[int(row.get("api_replicate_index", 0))].append(row)
    if not by_replicate:
        raise RuntimeError("Full-session reference does not contain the selected 4E cohort")
    if set(by_replicate) != set(range(expected_api_replicates)):
        raise RuntimeError(
            "Full-session reference does not contain the expected complete API "
            f"replicate set: {sorted(by_replicate)}"
        )
    for replicate, selected_rows in by_replicate.items():
        identities = {
            (int(row["fold_index"]), int(row["packet_id"])) for row in selected_rows
        }
        if identities != selected or len(selected_rows) != len(selected):
            raise RuntimeError(
                f"Full-session replicate={replicate} is incomplete on the 4E cohort"
            )
    per_fold = []
    for fold in sorted(reference_parent_ids):
        rows_by_replicate_for_fold = {
            replicate: [
                row
                for row in selected_rows
                if int(row["fold_index"]) == fold
            ]
            for replicate, selected_rows in by_replicate.items()
        }
        reference_fold_rows = rows_by_replicate_for_fold[0]
        per_fold.append(
            {
                "fold_index": fold,
                "held_out_capture_ids": sorted(
                    {int(row["dataset_id"]) for row in reference_fold_rows}
                ),
                **_mean_metrics(rows_by_replicate_for_fold),
            }
        )
    return {
        "artifact": str(full_path.resolve()),
        "artifact_sha256": hashlib.sha256(full_path.read_bytes()).hexdigest(),
        "requested_provider": provider,
        "requested_model": model,
        "n_unique_sessions": len(selected),
        "n_api_replicates": int(expected_api_replicates),
        "parent_test_per_fold": int(expected_test_per_fold),
        "parent_subset_hash_by_fold": dict(
            prefix_audit["balanced_parent_subset_hash_by_fold"]
        ),
        "representation": "full-record ordered segment summaries",
        "comparison_status": (
            "matched-session external reference; not a fifth point on the raw-prefix curve"
        ),
        "per_fold_primary": per_fold,
        "across_fold_descriptive": _fold_descriptive(per_fold),
        **_mean_metrics(dict(by_replicate)),
    }


def _provider_paired_discordance(provider_audits: list[dict]) -> list[dict]:
    """Describe paired correctness differences without treating repeats as IID."""
    indexed: dict[str, dict[tuple[int, int, int, int], dict]] = {}
    labels: dict[str, str] = {}
    for audit in provider_audits:
        provider = str(audit["requested_provider"])
        labels[provider] = str(audit["requested_model"])
        rows = [
            row
            for row in _load_rows(Path(audit["artifact"]))
            if row.get("record_type") == "test_prediction"
        ]
        mapping = {
            (
                int(row["prefix_packets"]),
                int(row["api_replicate_index"]),
                int(row["fold_index"]),
                int(row["packet_id"]),
            ): row
            for row in rows
        }
        if len(mapping) != len(rows):
            raise RuntimeError(f"{provider} duplicates a paired provider decision")
        indexed[provider] = mapping
    output = []
    for left, right in combinations(sorted(indexed), 2):
        if set(indexed[left]) != set(indexed[right]):
            raise RuntimeError("Provider discordance inputs are not exactly paired")
        grouped: defaultdict[tuple[int, int], list[tuple[dict, dict]]] = defaultdict(
            list
        )
        for key in sorted(indexed[left]):
            left_row = indexed[left][key]
            right_row = indexed[right][key]
            if int(left_row["ground_truth"]) != int(right_row["ground_truth"]):
                raise RuntimeError("Paired providers disagree on ground truth")
            grouped[(key[0], key[1])].append((left_row, right_row))
        cells = []
        for (prefix, replicate), pairs in sorted(grouped.items()):
            counts = {
                "both_correct": 0,
                f"{left}_only_correct": 0,
                f"{right}_only_correct": 0,
                "both_wrong": 0,
                "prediction_disagreement": 0,
            }
            for left_row, right_row in pairs:
                truth = int(left_row["ground_truth"])
                left_prediction = int(left_row.get("prediction", -1))
                right_prediction = int(right_row.get("prediction", -1))
                left_correct = left_prediction == truth
                right_correct = right_prediction == truth
                if left_correct and right_correct:
                    counts["both_correct"] += 1
                elif left_correct:
                    counts[f"{left}_only_correct"] += 1
                elif right_correct:
                    counts[f"{right}_only_correct"] += 1
                else:
                    counts["both_wrong"] += 1
                counts["prediction_disagreement"] += int(
                    left_prediction != right_prediction
                )
            cells.append(
                {
                    "prefix_packets": prefix,
                    "api_replicate_index": replicate,
                    "n": len(pairs),
                    **counts,
                }
            )
        output.append(
            {
                "left_provider": left,
                "left_model": labels[left],
                "right_provider": right,
                "right_model": labels[right],
                "scope": (
                    "paired descriptive counts on identical sessions/prompts; API "
                    "replicates are reported separately"
                ),
                "per_prefix_and_api_replicate": cells,
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and summarize corrected 4E record-prefix results"
    )
    parser.add_argument("--llm", type=Path, action="append", required=True)
    parser.add_argument(
        "--journal",
        type=Path,
        action="append",
        required=True,
        help=(
            "Append-only call journal corresponding positionally to each --llm "
            "artifact"
        ),
    )
    parser.add_argument("--local", type=Path)
    parser.add_argument(
        "--full-session-llm",
        type=Path,
        action="append",
        default=[],
        help=(
            "Existing blind+memory balanced artifact; blind rows on the exact selected "
            "sessions are reported separately because their serialization differs"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-prefixes", default="5,10,20,50")
    parser.add_argument("--expected-api-replicates", type=int, default=3)
    parser.add_argument("--expected-folds", type=int, default=5)
    parser.add_argument("--expected-test-per-fold", type=int, default=40)
    parser.add_argument("--max-terminal-invalid-rate", type=float, default=0.05)
    parser.add_argument(
        "--expected-full-session-api-replicates", type=int, default=5
    )
    parser.add_argument("--expected-full-session-test-per-fold", type=int, default=200)
    args = parser.parse_args()

    prefixes = tuple(int(value) for value in args.expected_prefixes.split(","))
    if prefixes != tuple(sorted(set(prefixes))) or any(value <= 0 for value in prefixes):
        raise RuntimeError("--expected-prefixes must be unique positive ascending integers")
    if args.expected_test_per_fold % 2:
        raise RuntimeError("--expected-test-per-fold must be even")
    if len(args.journal) != len(args.llm):
        raise RuntimeError("Supply exactly one positional --journal for every --llm")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    provider_audits = [
        _validate_provider(
            path,
            prefixes=prefixes,
            expected_replicates=args.expected_api_replicates,
            expected_per_fold=args.expected_test_per_fold,
            expected_folds=args.expected_folds,
            max_terminal_invalid_rate=args.max_terminal_invalid_rate,
        )
        for path in args.llm
    ]
    provider_names = [audit["requested_provider"] for audit in provider_audits]
    if len(provider_names) != len(set(provider_names)):
        raise RuntimeError("Supply at most one corrected 4E artifact per provider")
    provider_journal_audits = [
        _validate_journal(
            journal_path,
            provider_audit,
            prefixes=prefixes,
            expected_replicates=args.expected_api_replicates,
            expected_per_fold=args.expected_test_per_fold,
            expected_folds=args.expected_folds,
        )
        for journal_path, provider_audit in zip(args.journal, provider_audits)
    ]

    reference = provider_audits[0]
    for audit in provider_audits[1:]:
        if audit["database_extraction_fingerprint"] != reference[
            "database_extraction_fingerprint"
        ]:
            raise RuntimeError("Provider artifacts use different database extractions")
        if audit["manifest_hash_by_prefix"] != reference["manifest_hash_by_prefix"]:
            raise RuntimeError("Provider artifacts use different prefix manifests")
        if audit["model_input_content_hash_by_prefix"] != reference[
            "model_input_content_hash_by_prefix"
        ]:
            raise RuntimeError("Provider artifacts use different prefix model inputs")
        if audit["cohort_content_hash"] != reference["cohort_content_hash"]:
            raise RuntimeError("Provider artifacts use different frozen cohorts")
        if audit["partition_identity_hash_by_fold"] != reference[
            "partition_identity_hash_by_fold"
        ]:
            raise RuntimeError("Provider artifacts use different fold partitions")
        if audit["prefix_execution_order_by_api_replicate"] != reference[
            "prefix_execution_order_by_api_replicate"
        ]:
            raise RuntimeError("Provider artifacts use different prefix schedules")
        if audit["decision_order_sha256_by_api_replicate_and_fold"] != reference[
            "decision_order_sha256_by_api_replicate_and_fold"
        ]:
            raise RuntimeError("Provider artifacts use different decision schedules")
        if audit["balanced_parent_subset_hash_by_fold"] != reference[
            "balanced_parent_subset_hash_by_fold"
        ]:
            raise RuntimeError("Provider artifacts use different frozen parent subsets")
        if audit["decision_identity_sha256"] != reference["decision_identity_sha256"]:
            raise RuntimeError("Provider artifacts use different selected decisions")
        if audit["prompt_matrix_sha256"] != reference["prompt_matrix_sha256"]:
            raise RuntimeError("Provider artifacts do not contain the same prompts")

    output = {
        "schema_version": 1,
        "study": "corrected_4e_bounded_packet_observation",
        "observation_policy": (
            "first up to N packet rows from each extracted record"
        ),
        "primary_scope": (
            "blind, minimal-feature, balanced, source-balanced five-capture folds"
        ),
        "prefixes": list(prefixes),
        "provider_audits": provider_audits,
        "provider_journal_audits": provider_journal_audits,
        "provider_paired_discordance": _provider_paired_discordance(
            provider_audits
        ),
        "local_rf_selected_subset": (
            None if args.local is None else _local_subset_metrics(args.local, reference)
        ),
        "matched_full_session_blind_references": [
            _matched_full_session_reference(
                path,
                provider_audits,
                expected_api_replicates=args.expected_full_session_api_replicates,
                expected_test_per_fold=args.expected_full_session_test_per_fold,
            )
            for path in args.full_session_llm
        ],
        "interpretation": {
            "all_cohort_curve": (
                "All fixed sessions remain in every budget; short records saturate."
            ),
            "changed_evidence_subset": (
                "Adjacent-budget rows whose serialized packet evidence changed."
            ),
            "not_exact_legacy_4e": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Validated corrected 4E artifacts and wrote {args.output}")


if __name__ == "__main__":
    main()
