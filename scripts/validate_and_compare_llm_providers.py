#!/usr/bin/env python3
"""Fail closed on corrected Phase-7 artifacts and pair provider pipelines."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


_PROVIDER_SAFETY_STOP_REASONS = frozenset(
    {"refusal", "content_filter", "safety", "error"}
)

_CORRECTED_WHOLE_RECORD_FEATURE_PROFILES = {
    "minimal": "paper_primary",
    "mercury": "paper_mercury",
}

_CORRECTED_WHOLE_RECORD_BUDGET_PROFILES = {
    "paper_primary": "minimal",
    "paper_mercury": "mercury",
    "paper_mercury_3rep": "mercury",
}


def _resolve_expected_budget_profile(
    expected_feature_set: str,
    expected_budget_profile: str | None = None,
) -> tuple[str, str]:
    """Bind a validator invocation to one explicit feature/profile protocol."""
    feature_set = str(expected_feature_set).strip().lower()
    if feature_set not in _CORRECTED_WHOLE_RECORD_FEATURE_PROFILES:
        raise ValueError(
            "Corrected whole-record feature set must be minimal or mercury"
        )
    budget_profile = (
        str(expected_budget_profile).strip()
        if expected_budget_profile is not None
        else _CORRECTED_WHOLE_RECORD_FEATURE_PROFILES[feature_set]
    )
    profile_feature_set = _CORRECTED_WHOLE_RECORD_BUDGET_PROFILES.get(
        budget_profile
    )
    if profile_feature_set is None:
        raise ValueError(
            "Corrected whole-record budget profile must be paper_primary, "
            "paper_mercury, or paper_mercury_3rep"
        )
    if profile_feature_set != feature_set:
        raise ValueError(
            "Corrected whole-record feature/profile mismatch: "
            f"{feature_set!r} cannot use {budget_profile!r}"
        )
    return feature_set, budget_profile


def _require_expected_budget_profile_protocol(
    *,
    expected_feature_set: str,
    expected_budget_profile: str,
    evaluation_mode: str,
    contexts: set[str],
    api_replicates: int,
    folds: int | None,
    test_per_fold: int | None,
    validation_per_fold: int | None,
) -> None:
    """Fail closed on either immutable Mercury publication protocol."""
    required_replicates = {
        "paper_mercury": 5,
        "paper_mercury_3rep": 3,
    }.get(expected_budget_profile)
    if required_replicates is None:
        return
    observed = {
        "feature_set": expected_feature_set,
        "evaluation_mode": str(evaluation_mode),
        "contexts": set(contexts),
        "api_replicates": int(api_replicates),
        "folds": None if folds is None else int(folds),
        "test_per_fold": (
            None if test_per_fold is None else int(test_per_fold)
        ),
        "validation_per_fold": (
            None
            if validation_per_fold is None
            else int(validation_per_fold)
        ),
    }
    expected = {
        "feature_set": "mercury",
        "evaluation_mode": "balanced",
        "contexts": {"blind", "memory"},
        "api_replicates": required_replicates,
        "folds": 5,
        "test_per_fold": 200,
        "validation_per_fold": 0,
    }
    mismatches = {
        field: (observed[field], expected_value)
        for field, expected_value in expected.items()
        if observed[field] != expected_value
    }
    if mismatches:
        raise ValueError(
            f"{expected_budget_profile} validator requires the exact balanced "
            f"Mercury protocol (blind,memory; {required_replicates} API "
            "replicates; 5 folds; 200 test and "
            f"0 validation sessions per fold); mismatches={mismatches}"
        )


def _safety_stop_values(*values: object) -> set[str]:
    return {
        normalized
        for value in values
        if (normalized := str(value or "").strip().lower())
        in _PROVIDER_SAFETY_STOP_REASONS
    }


def _openrouter_route_identity(metadata: object, requested_model: str) -> dict:
    """Validate and return the exact selected route from router metadata."""
    if not isinstance(metadata, dict) or not metadata:
        raise RuntimeError(
            "OpenRouter provider response lacks openrouter_metadata; cache replays "
            "or uninstrumented routes cannot support publication route attribution"
        )
    if str(metadata.get("requested") or "") != str(requested_model):
        raise RuntimeError(
            "OpenRouter metadata requested-model mismatch: "
            f"{metadata.get('requested')!r} != {requested_model!r}"
        )
    strategy = str(metadata.get("strategy") or "").strip()
    endpoints = metadata.get("endpoints")
    available = endpoints.get("available") if isinstance(endpoints, dict) else None
    if not strategy or not isinstance(available, list):
        raise RuntimeError("OpenRouter metadata lacks strategy/endpoints.available")
    selected = [
        endpoint
        for endpoint in available
        if isinstance(endpoint, dict) and endpoint.get("selected") is True
    ]
    if len(selected) != 1:
        raise RuntimeError(
            "OpenRouter successful response must identify exactly one selected route; "
            f"observed={len(selected)}"
        )
    provider = str(selected[0].get("provider") or "").strip()
    routed_model = str(selected[0].get("model") or "").strip()
    if not provider or not routed_model:
        raise RuntimeError("OpenRouter selected route lacks provider/model identity")
    return {
        "provider": provider,
        "model": routed_model,
        "strategy": strategy,
        "region": metadata.get("region"),
        "is_byok": metadata.get("is_byok"),
    }


def _openrouter_route_key(route: dict) -> str:
    """Keep every route dimension that can change the experimental condition."""
    return "|".join(
        (
            f"provider={route.get('provider')}",
            f"model={route.get('model')}",
            f"strategy={route.get('strategy')}",
            f"region={route.get('region')}",
            f"is_byok={route.get('is_byok')}",
        )
    )


def _openrouter_guardrail_block(metadata: object) -> bool:
    if not isinstance(metadata, dict):
        return False
    pipeline = metadata.get("pipeline")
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
        if action == "blocked" or "blocked" in str(
            stage.get("summary") or ""
        ).lower():
            return True
    return False


def _validate_openrouter_response_envelope(attempt: dict) -> None:
    """Reconstruct all extracted OpenRouter response fields from the envelope."""
    envelope = attempt.get("provider_response_envelope")
    if not isinstance(envelope, dict) or not envelope:
        raise RuntimeError(
            "OpenRouter provider-response attempt lacks its safe full response envelope"
        )
    if str(envelope.get("id") or "") != str(
        attempt.get("provider_request_id") or ""
    ):
        raise RuntimeError("OpenRouter response-envelope ID mismatch")
    if str(envelope.get("model") or "") != str(
        attempt.get("provider_model") or ""
    ):
        raise RuntimeError("OpenRouter response-envelope model mismatch")
    if envelope.get("openrouter_metadata") != attempt.get("openrouter_metadata"):
        raise RuntimeError("OpenRouter response-envelope router metadata mismatch")
    if envelope.get("usage") != attempt.get("openrouter_usage"):
        raise RuntimeError("OpenRouter response-envelope usage mismatch")
    if envelope.get("provider") != attempt.get("openrouter_routed_provider"):
        raise RuntimeError("OpenRouter response-envelope routed provider mismatch")
    choices = envelope.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(
            "OpenRouter response envelope must preserve exactly one requested choice"
        )
    choice = choices[0]
    if not isinstance(choice, dict):
        raise RuntimeError("OpenRouter response-envelope choice is not an object")
    if choice.get("finish_reason") != attempt.get("provider_stop_reason"):
        raise RuntimeError("OpenRouter response-envelope finish reason mismatch")
    if choice.get("native_finish_reason") != attempt.get(
        "openrouter_native_finish_reason"
    ):
        raise RuntimeError("OpenRouter response-envelope native finish mismatch")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise RuntimeError("OpenRouter response-envelope message is not an object")
    expected_message_fields = {
        "content": attempt.get("raw_response"),
        "reasoning": attempt.get("provider_reasoning"),
        "reasoning_details": attempt.get("provider_reasoning_details"),
        "refusal": attempt.get("provider_refusal"),
    }
    for field, expected_value in expected_message_fields.items():
        if message.get(field) != expected_value:
            raise RuntimeError(
                f"OpenRouter response-envelope message {field} mismatch"
            )


def _nested_numeric(payload: object, *path: str) -> float | None:
    current = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        return None
    value = float(current)
    return value if math.isfinite(value) else None


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON row list: {path}")
    return payload


def _resolve_provider_artifact(
    *,
    explicit_path: str | None,
    run_id: str | None,
    provider: str,
    evaluation_mode: str,
    context_artifact_label: str,
    results_dir: Path,
) -> Path:
    if bool(explicit_path) == bool(run_id):
        raise ValueError(
            f"Specify exactly one of --{provider} or --{provider}-run-id"
        )
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()
    matches = sorted(
        results_dir.glob(
            "session_llm_results_source_balanced_5fold_"
            f"{evaluation_mode}_*_{provider}_{context_artifact_label}_{run_id}.json"
        )
    )
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {provider} final artifact for run_id={run_id!r}; "
            f"found={matches}"
        )
    return matches[0].resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def _journal_event_id(row: dict) -> str:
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
    return _canonical_sha256(identity)


def _journal_decision_key(row: dict, *, record_type: str | None = None) -> str:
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
    return _canonical_sha256(identity)


def _journal_wire_attempt_key(decision_key: str, attempt_index: int) -> str:
    index = int(attempt_index)
    if index <= 0:
        raise ValueError("Wire-attempt index must be positive")
    return _canonical_sha256(
        {"decision_key": str(decision_key), "attempt_index": index}
    )


def _load_journal(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    events: list[dict] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        try:
            event = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Malformed journal JSON at {path}:{line_number}"
            ) from exc
        if not isinstance(event, dict):
            raise RuntimeError(f"Non-object journal event at {path}:{line_number}")
        events.append(event)
    if not events:
        raise RuntimeError(f"Empty provider journal: {path}")
    return events


def _variant_key(row: dict) -> tuple:
    return (
        str(row.get("feature_set")),
        str(row.get("sample_unit")),
        row.get("window_seconds"),
        str(row.get("evaluation_mode")),
        str(row.get("split_mode")),
        int(row.get("fold_index", -1)),
        int(row["packet_id"]),
    )


def _decision_key(row: dict) -> tuple:
    return (
        str(row.get("record_type")),
        str(row.get("llm_context_mode")),
        int(row.get("api_replicate_index", -1)),
        *_variant_key(row),
    )


def _condition_key(row: dict, *, include_fold: bool = True) -> tuple:
    base = (
        str(row.get("llm_context_mode")),
        int(row.get("api_replicate_index", -1)),
        str(row.get("feature_set")),
        str(row.get("sample_unit")),
        row.get("window_seconds"),
    )
    return (*base, int(row.get("fold_index", -1))) if include_fold else base


def _stage_identity(row: dict, stage: str) -> tuple:
    return (
        stage,
        str(row.get("llm_context_mode")),
        int(row.get("api_replicate_index", -1)),
        str(row.get("feature_set")),
        str(row.get("sample_unit")),
        row.get("window_seconds"),
        str(row.get("evaluation_mode")),
        str(row.get("split_mode")),
        int(row.get("fold_index", -1)),
        int(row["packet_id"]),
    )


def _metrics(rows: list[dict], prediction_field: str = "prediction") -> dict:
    truth = [int(row["ground_truth"]) for row in rows]
    raw = [int(row.get(prediction_field, -1)) for row in rows]
    prediction = [p if p in {0, 1} else 1 - t for t, p in zip(truth, raw)]
    tp = sum(t == 1 and p == 1 for t, p in zip(truth, prediction))
    tn = sum(t == 0 and p == 0 for t, p in zip(truth, prediction))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, prediction))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, prediction))
    return {
        "n": int(len(rows)),
        "accuracy": float((tp + tn) / max(len(rows), 1)),
        "f1_positive": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "invalid_count": int(sum(p not in {0, 1} for p in raw)),
        "invalid_rate": float(sum(p not in {0, 1} for p in raw) / max(len(rows), 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _strict_policy_response(text: str) -> dict | None:
    """Independently reconstruct one corrected structured-output decision."""
    if not isinstance(text, str):
        return None
    try:
        payload = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or set(payload) != {
        "classification",
        "confidence",
        "reasoning",
    }:
        return None
    classification = payload["classification"]
    confidence = payload["confidence"]
    reasoning = payload["reasoning"]
    if (
        classification not in {"policy_positive", "policy_negative"}
        or not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not math.isfinite(float(confidence))
        or not 0.0 <= float(confidence) <= 1.0
        or not isinstance(reasoning, str)
    ):
        return None
    return {
        "prediction": 1 if classification == "policy_positive" else 0,
        "confidence": float(confidence),
        "reasoning": reasoning,
    }


def _recompute_deployment_threshold(validation_rows: list[dict]) -> dict:
    """Independently reconstruct the prespecified Phase-7 threshold protocol."""
    valid = [row for row in validation_rows if int(row.get("raw_prediction", -1)) in {0, 1}]
    labels = np.asarray([int(row["ground_truth"]) for row in valid], dtype=int)
    scores = np.asarray([float(row["positive_score"]) for row in valid], dtype=float)
    support_0 = int(np.sum(labels == 0))
    support_1 = int(np.sum(labels == 1))
    invalid_count = int(len(validation_rows) - len(valid))
    common = {
        "valid_count": int(len(valid)),
        "invalid_count": invalid_count,
        "valid_support_0": support_0,
        "valid_support_1": support_1,
        "minimum_resolvable_fpr": float(1.0 / max(support_0, 1)),
    }
    if support_0 == 0 or support_1 == 0:
        return {
            **common,
            "threshold": 0.5,
            "threshold_strategy": "fixed_0.5_fallback_insufficient_valid_calibration",
            "calibration_status": "fallback_insufficient_valid_calibration_classes",
            "validation_fpr": None,
            "threshold_metric_score": None,
        }
    clipped = np.clip(scores, 0.0, 1.0)
    unique_scores = np.unique(clipped)
    if len(unique_scores) <= 101:
        candidates = np.unique(
            np.concatenate(
                ([0.0, 0.5, 1.0, np.nextafter(1.0, 2.0)], unique_scores)
            )
        )
    else:
        candidates = np.unique(
            np.concatenate(
                (
                    [0.0, 0.5, 1.0, np.nextafter(1.0, 2.0)],
                    np.quantile(clipped, np.linspace(0.0, 1.0, 101)),
                )
            )
        )
    best: tuple[tuple[float, ...], float, float] | None = None
    for threshold in candidates:
        prediction = (clipped >= float(threshold)).astype(int)
        tp = int(np.sum((labels == 1) & (prediction == 1)))
        tn = int(np.sum((labels == 0) & (prediction == 0)))
        fp = int(np.sum((labels == 0) & (prediction == 1)))
        fn = int(np.sum((labels == 1) & (prediction == 0)))
        recall = float(tp / max(tp + fn, 1))
        precision = float(tp / max(tp + fp, 1))
        f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
        fpr = float(fp / max(fp + tn, 1))
        if fpr > 0.05 + 1e-12:
            continue
        tie_key = (recall, precision, f1, -fpr, float(threshold))
        if best is None or tie_key > best[0]:
            best = (tie_key, float(threshold), fpr)
    if best is None:
        raise RuntimeError("Independent threshold reconstruction found no feasible value")
    return {
        **common,
        "threshold": best[1],
        "threshold_strategy": "max_recall_at_fpr",
        "calibration_status": (
            "fit_on_all_validation_rows"
            if invalid_count == 0
            else "fit_on_valid_validation_rows_terminal_invalids_excluded"
        ),
        "validation_fpr": best[2],
        "threshold_metric_score": best[0][0],
    }


def _replicate_consistency(rows: list[dict], api_replicates: int) -> dict:
    grouped: defaultdict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("llm_context_mode")),
            str(row.get("feature_set")),
            str(row.get("sample_unit")),
            row.get("window_seconds"),
            int(row.get("fold_index", -1)),
            int(row["packet_id"]),
        )
        grouped[key].append(row)

    def summarise(groups: list[list[dict]], prediction_field: str) -> dict:
        if not groups:
            return {
                "unique_input_count": 0,
                "unanimous_raw_rate": None,
                "any_raw_disagreement_rate": None,
                "all_valid_rate": None,
                "any_terminal_invalid_rate": None,
                "valid_prediction_flip_rate": None,
                "mean_pairwise_raw_disagreement": None,
                "mean_pairwise_valid_only_disagreement": None,
                "fleiss_kappa_three_category": None,
            }
        unanimous = 0
        all_valid = 0
        any_invalid = 0
        valid_flip = 0
        valid_comparable_groups = 0
        raw_disagreements = 0
        raw_pairs = 0
        valid_disagreements = 0
        valid_pairs = 0
        category_totals = {-1: 0, 0: 0, 1: 0}
        agreement_sum = 0.0
        for group in groups:
            by_replicate = {
                int(row.get("api_replicate_index", -1)): int(
                    row.get(prediction_field, -1)
                )
                for row in group
            }
            if set(by_replicate) != set(range(api_replicates)):
                raise RuntimeError("Replicate-consistency group is incomplete")
            predictions = [by_replicate[index] for index in range(api_replicates)]
            normalized = [value if value in {0, 1} else -1 for value in predictions]
            if len(set(normalized)) == 1:
                unanimous += 1
            valid = [value for value in normalized if value in {0, 1}]
            if len(valid) == api_replicates:
                all_valid += 1
            if len(valid) != api_replicates:
                any_invalid += 1
            if len(valid) >= 2:
                valid_comparable_groups += 1
                if len(set(valid)) > 1:
                    valid_flip += 1
            for left in range(api_replicates):
                category_totals[normalized[left]] += 1
                for right in range(left + 1, api_replicates):
                    raw_pairs += 1
                    raw_disagreements += int(normalized[left] != normalized[right])
                    if normalized[left] in {0, 1} and normalized[right] in {0, 1}:
                        valid_pairs += 1
                        valid_disagreements += int(
                            normalized[left] != normalized[right]
                        )
            counts = [normalized.count(category) for category in (-1, 0, 1)]
            agreement_sum += sum(count * (count - 1) for count in counts) / max(
                api_replicates * (api_replicates - 1), 1
            )
        group_count = len(groups)
        observed_agreement = agreement_sum / group_count
        rating_count = group_count * api_replicates
        expected_agreement = sum(
            (category_totals[category] / rating_count) ** 2
            for category in (-1, 0, 1)
        )
        kappa = (
            None
            if expected_agreement >= 1.0
            else (observed_agreement - expected_agreement)
            / (1.0 - expected_agreement)
        )
        return {
            "unique_input_count": int(group_count),
            "unanimous_raw_rate": float(unanimous / group_count),
            "any_raw_disagreement_rate": float(1.0 - unanimous / group_count),
            "all_valid_rate": float(all_valid / group_count),
            "any_terminal_invalid_rate": float(any_invalid / group_count),
            "valid_prediction_flip_rate": (
                None
                if valid_comparable_groups == 0
                else float(valid_flip / valid_comparable_groups)
            ),
            "mean_pairwise_raw_disagreement": float(
                raw_disagreements / max(raw_pairs, 1)
            ),
            "mean_pairwise_valid_only_disagreement": (
                None
                if valid_pairs == 0
                else float(valid_disagreements / valid_pairs)
            ),
            "fleiss_kappa_three_category": None if kappa is None else float(kappa),
        }

    def summarise_both(groups: list[list[dict]]) -> dict:
        raw = summarise(groups, "raw_prediction")
        raw["prediction_field"] = "raw_prediction"
        raw["final_pipeline_output"] = {
            **summarise(groups, "prediction"),
            "prediction_field": "prediction",
        }
        return raw

    all_groups = list(grouped.values())
    contexts = sorted({key[0] for key in grouped})
    return {
        "scope": (
            "same-input repeated-call consistency; terminal invalid is a third "
            "raw-output category; calls may be temporally/cache correlated"
        ),
        "overall": summarise_both(all_groups),
        "by_context": {
            context: summarise_both(
                [values for key, values in grouped.items() if key[0] == context]
            )
            for context in contexts
        },
    }


def _validate_provider(
    rows: list[dict],
    *,
    provider: str,
    requested_model: str,
    evaluation_mode: str,
    contexts: set[str],
    api_replicates: int,
    folds: int,
    test_per_fold: int,
    validation_per_fold: int,
    expected_feature_set: str = "minimal",
    expected_budget_profile: str | None = None,
    allowed_returned_models: set[str] | None = None,
    expected_requests_per_minute: float = 50.0,
    expected_max_output_tokens: int = 2048,
    max_terminal_invalid_rate: float = 1.0,
    require_single_openrouter_route: bool = True,
    expected_openrouter_provider_preferences: dict | None = None,
) -> tuple[dict[tuple, dict], dict[tuple, dict], dict]:
    # Historical low-level callers use small synthetic matrices without naming
    # a publication profile.  The CLI always resolves and passes an explicit
    # profile, so real artifact audits remain immutable and fail closed.
    enforce_expected_budget_protocol = expected_budget_profile is not None
    expected_feature_set, expected_budget_profile = (
        _resolve_expected_budget_profile(
            expected_feature_set,
            expected_budget_profile,
        )
    )
    if enforce_expected_budget_protocol:
        _require_expected_budget_profile_protocol(
            expected_feature_set=expected_feature_set,
            expected_budget_profile=expected_budget_profile,
            evaluation_mode=evaluation_mode,
            contexts=contexts,
            api_replicates=api_replicates,
            folds=folds,
            test_per_fold=test_per_fold,
            validation_per_fold=validation_per_fold,
        )
    test_rows = [row for row in rows if row.get("record_type") == "test_prediction"]
    validation_rows = [
        row for row in rows if row.get("record_type") == "validation_prediction"
    ]
    if not test_rows:
        raise RuntimeError(f"{provider} artifact has no test predictions")
    expected_replicates = set(range(api_replicates))
    expected_folds = set(range(folds))
    observed_contexts = {str(row.get("llm_context_mode")) for row in test_rows}
    if observed_contexts != contexts:
        raise RuntimeError(
            f"{provider} context mismatch: {observed_contexts} != {contexts}"
        )
    allowed_models = set(allowed_returned_models or {requested_model})
    if not allowed_models or any(not value.strip() for value in allowed_models):
        raise ValueError(f"{provider} returned-model allow-list is empty or invalid")
    if not 0.0 <= float(max_terminal_invalid_rate) <= 1.0:
        raise ValueError("Maximum terminal-invalid rate must be in [0, 1]")
    expected_controls = {
        "requested_response_format": "json_schema",
        "classification_label_vocabulary": "policy",
        "requested_max_output_tokens": int(expected_max_output_tokens),
        "requested_requests_per_minute": float(expected_requests_per_minute),
        "requested_reasoning_effort": "medium" if provider == "openai" else None,
        "requested_text_verbosity": "low" if provider == "openai" else None,
        "requested_anthropic_effort": "medium" if provider == "anthropic" else None,
        "requested_anthropic_thinking": (
            {"type": "adaptive"} if provider == "anthropic" else None
        ),
        "requested_openrouter_reasoning": (
            {"enabled": True} if provider == "openrouter" else None
        ),
        "requested_openrouter_provider_preferences": (
            dict(
                expected_openrouter_provider_preferences
                or {"require_parameters": True}
            )
            if provider == "openrouter"
            else None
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
    returned_models: set[str] = set()
    terminal_status_counts = {
        "valid": 0,
        "invalid_structured_output": 0,
        "request_error": 0,
    }
    terminal_status_counts_by_stage = {
        "test": dict.fromkeys(terminal_status_counts, 0),
        "validation": dict.fromkeys(terminal_status_counts, 0),
    }
    terminal_status_counts_by_cell: dict[tuple, dict[str, int]] = {}
    terminal_refusal_counts_by_stage = {"test": 0, "validation": 0}
    terminal_refusal_counts_by_cell: defaultdict[tuple, int] = defaultdict(int)
    provider_response_attempt_count = 0
    provider_response_attempt_refusal_count = 0
    provider_response_attempt_stop_reason_counts: defaultdict[str, int] = (
        defaultdict(int)
    )
    provider_response_attempt_safety_stop_count = 0
    terminal_safety_stop_counts_by_stage = {"test": 0, "validation": 0}
    terminal_safety_stop_counts_by_cell: defaultdict[tuple, int] = defaultdict(int)
    openrouter_route_counts: Counter[str] = Counter()
    openrouter_route_details: dict[str, dict] = {}
    openrouter_route_counts_by_cell: defaultdict[tuple, Counter[str]] = defaultdict(
        Counter
    )
    openrouter_usage_response_count = 0
    openrouter_usage_cost_count = 0
    openrouter_usage_cost_total = 0.0
    openrouter_reasoning_token_count_available = 0
    openrouter_reasoning_tokens_total = 0.0
    openrouter_cached_token_count_available = 0
    openrouter_cached_tokens_total = 0.0
    openrouter_guardrail_block_attempt_count = 0
    for row in test_rows + validation_rows:
        row_stage = (
            "validation"
            if str(row.get("record_type")) == "validation_prediction"
            else "test"
        )
        row_cell_key = (
            row_stage,
            str(row.get("llm_context_mode")),
            int(row.get("api_replicate_index", -1)),
            int(row.get("fold_index", -1)),
        )
        if str(row.get("requested_provider")) != provider:
            raise RuntimeError(f"{provider} artifact contains a foreign provider row")
        if str(row.get("requested_model")) != requested_model:
            raise RuntimeError(
                f"{provider} requested model mismatch: {row.get('requested_model')}"
            )
        if str(row.get("evaluation_mode")) != evaluation_mode:
            raise RuntimeError(f"{provider} evaluation-mode mismatch")
        expected_scope = {
            "feature_set": expected_feature_set,
            "sample_unit": "session_sequence",
            "window_seconds": None,
            "split_mode": "source_balanced_5fold",
        }
        observed_scope = {
            "feature_set": str(row.get("feature_set") or ""),
            "sample_unit": str(row.get("sample_unit") or ""),
            "window_seconds": row.get("window_seconds"),
            "split_mode": str(row.get("split_mode") or ""),
        }
        if observed_scope != expected_scope:
            raise RuntimeError(
                f"{provider} corrected feature/scope mismatch: "
                f"{observed_scope} != {expected_scope}"
            )
        expected_api_path = {
            "openai": "openai_responses",
            "anthropic": "anthropic_messages",
            "openrouter": "openrouter_chat_completions",
        }.get(provider)
        if expected_api_path is None:
            raise ValueError(f"Unsupported provider validator: {provider}")
        if str(row.get("api_path")) != expected_api_path:
            raise RuntimeError(
                f"{provider} API path mismatch: {row.get('api_path')}"
            )
        returned_model = str(row.get("model") or "").strip()
        for field, expected_value in expected_controls.items():
            if row.get(field) != expected_value:
                raise RuntimeError(
                    f"{provider} request-control mismatch for {field}: "
                    f"{row.get(field)!r} != {expected_value!r}"
                )
        for field in (
            "manifest_hash",
            "cohort_content_hash",
            "model_input_content_hash",
            "database_extraction_fingerprint",
            "system_prompt_hash",
            "user_prompt_hash",
        ):
            if not str(row.get(field) or "").strip():
                raise RuntimeError(f"{provider} row lacks {field}")
        for prompt_field, hash_field in (
            ("system_prompt", "system_prompt_hash"),
            ("user_prompt", "user_prompt_hash"),
        ):
            prompt = row.get(prompt_field)
            if not isinstance(prompt, str) or not prompt:
                raise RuntimeError(f"{provider} row lacks preserved {prompt_field}")
            observed_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if observed_hash != str(row[hash_field]):
                raise RuntimeError(
                    f"{provider} {prompt_field} hash mismatch: preserved prompt "
                    "does not match its recorded digest"
                )
        if "raw_response" not in row or not isinstance(row["raw_response"], str):
            raise RuntimeError(f"{provider} row lacks preserved raw_response")
        if not isinstance(row.get("attempt_history"), list) or not row["attempt_history"]:
            raise RuntimeError(f"{provider} row lacks provider-attempt history")
        attempt_history = row["attempt_history"]
        if len(attempt_history) > 3:
            raise RuntimeError(f"{provider} row exceeds the three-attempt budget")
        if int(row.get("http_attempts_for_decision", -1)) != len(attempt_history):
            raise RuntimeError(f"{provider} row has inconsistent HTTP-attempt count")
        if [int(item.get("attempt_index", -1)) for item in attempt_history] != list(
            range(1, len(attempt_history) + 1)
        ):
            raise RuntimeError(f"{provider} row has non-contiguous attempt indices")
        for attempt_offset, attempt in enumerate(attempt_history):
            attempt_status = str(attempt.get("status"))
            if attempt_status not in {
                "valid",
                "invalid_structured_output",
                "request_error",
                "execution_interruption",
            }:
                raise RuntimeError(f"{provider} row has unknown attempt status")
            for field in (
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "request_latency_ms",
                "throttle_wait_seconds_before_attempt",
                "retry_backoff_seconds_after_attempt",
            ):
                if field not in attempt:
                    raise RuntimeError(
                        f"{provider} attempt history lacks accounting field {field}"
                    )
            for field in (
                "total_token_usage_available",
                "input_output_token_split_available",
            ):
                if field not in attempt:
                    raise RuntimeError(
                        f"{provider} attempt history lacks completeness field {field}"
                    )
            attempt_api_path = str(attempt.get("api_path") or "")
            if attempt_api_path != expected_api_path:
                raise RuntimeError(
                    f"{provider} attempt API path mismatch: {attempt_api_path!r}"
                )
            attempt_model = str(attempt.get("provider_model") or "").strip()
            attempt_request_id = str(
                attempt.get("provider_request_id") or ""
            ).strip()
            attempt_raw_response = attempt.get("raw_response")
            attempt_stop_reason = str(
                attempt.get("provider_stop_reason") or "missing"
            ).strip().lower() or "missing"
            attempt_safety_values = _safety_stop_values(
                attempt_stop_reason,
                attempt.get("openrouter_native_finish_reason"),
                "refusal" if attempt.get("provider_refusal") is not None else None,
            )
            attempt_is_safety_stop = bool(attempt_safety_values)
            attempt_is_refusal = "refusal" in attempt_safety_values
            if attempt_status in {"request_error", "execution_interruption"}:
                if attempt_model or attempt_request_id:
                    raise RuntimeError(
                        f"{provider} request-error attempt claims returned provider "
                        "provenance"
                    )
                if attempt_raw_response not in {None, ""}:
                    raise RuntimeError(
                        f"{provider} request-error attempt claims a raw provider response"
                    )
                if not str(attempt.get("error") or "").strip():
                    raise RuntimeError(f"{provider} error attempt lacks its error")
                if attempt_status == "execution_interruption":
                    if attempt_stop_reason != "quota_or_rate_limit":
                        raise RuntimeError(
                            f"{provider} execution interruption has an unknown stop"
                        )
                    if attempt_offset == len(attempt_history) - 1:
                        raise RuntimeError(
                            f"{provider} final artifact ends in an execution interruption"
                        )
                    continue
                if provider == "openrouter" and attempt_is_safety_stop:
                    if not _openrouter_guardrail_block(
                        attempt.get("openrouter_metadata")
                    ):
                        raise RuntimeError(
                            "OpenRouter safety request-error lacks a blocked guardrail "
                            "pipeline"
                        )
                    envelope = attempt.get("provider_response_envelope")
                    if not isinstance(envelope, dict) or envelope.get(
                        "openrouter_metadata"
                    ) != attempt.get("openrouter_metadata"):
                        raise RuntimeError(
                            "OpenRouter guardrail error envelope/metadata mismatch"
                        )
                    openrouter_guardrail_block_attempt_count += 1
                continue
            provider_response_attempt_count += 1
            provider_response_attempt_stop_reason_counts[attempt_stop_reason] += 1
            if attempt_is_safety_stop:
                provider_response_attempt_safety_stop_count += 1
            if attempt_is_refusal:
                provider_response_attempt_refusal_count += 1
            if attempt_model not in allowed_models:
                raise RuntimeError(
                    f"{provider} attempt returned unapproved model ID "
                    f"{attempt_model!r}; allowed={sorted(allowed_models)}"
                )
            returned_models.add(attempt_model)
            if not attempt_request_id:
                raise RuntimeError(
                    f"{provider} provider-response attempt lacks a request identifier"
                )
            if not isinstance(attempt_raw_response, str):
                raise RuntimeError(
                    f"{provider} provider-response attempt lacks raw_response"
                )
            if provider == "openrouter":
                route = _openrouter_route_identity(
                    attempt.get("openrouter_metadata"), requested_model
                )
                route_key = _openrouter_route_key(route)
                legacy_routed_provider = str(
                    attempt.get("openrouter_routed_provider") or ""
                ).strip()
                if (
                    legacy_routed_provider
                    and legacy_routed_provider.casefold()
                    != str(route["provider"]).casefold()
                ):
                    raise RuntimeError(
                        "OpenRouter response.provider disagrees with selected router "
                        f"metadata: {legacy_routed_provider!r} != {route['provider']!r}"
                    )
                openrouter_route_counts[route_key] += 1
                openrouter_route_details[route_key] = route
                openrouter_route_counts_by_cell[row_cell_key][route_key] += 1
                _validate_openrouter_response_envelope(attempt)
                usage = attempt.get("openrouter_usage")
                if not isinstance(usage, dict) or not usage:
                    raise RuntimeError(
                        "OpenRouter provider-response attempt lacks full usage metadata"
                    )
                openrouter_usage_response_count += 1
                cost = _nested_numeric(usage, "cost")
                if cost is not None:
                    openrouter_usage_cost_count += 1
                    openrouter_usage_cost_total += cost
                reasoning_tokens = _nested_numeric(
                    usage, "completion_tokens_details", "reasoning_tokens"
                )
                if reasoning_tokens is not None:
                    openrouter_reasoning_token_count_available += 1
                    openrouter_reasoning_tokens_total += reasoning_tokens
                cached_tokens = _nested_numeric(
                    usage, "prompt_tokens_details", "cached_tokens"
                )
                if cached_tokens is not None:
                    openrouter_cached_token_count_available += 1
                    openrouter_cached_tokens_total += cached_tokens
            reconstructed = _strict_policy_response(attempt_raw_response)
            if attempt_status == "valid":
                if attempt_is_safety_stop:
                    raise RuntimeError(
                        f"{provider} safety-stop attempt {sorted(attempt_safety_values)} "
                        "is marked as a valid decision"
                    )
                if attempt_offset != len(attempt_history) - 1:
                    raise RuntimeError(
                        f"{provider} attempt history continues after a valid response"
                    )
                if reconstructed is None:
                    raise RuntimeError(
                        f"{provider} attempt marked valid but raw JSON is schema-invalid"
                    )
                for field in ("prediction", "reasoning"):
                    if attempt.get(field) != reconstructed[field]:
                        raise RuntimeError(
                            f"{provider} valid attempt disagrees with raw JSON for {field}"
                        )
                if not math.isclose(
                    float(attempt.get("confidence", -1.0)),
                    reconstructed["confidence"],
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                ):
                    raise RuntimeError(
                        f"{provider} valid attempt disagrees with raw JSON for confidence"
                    )
            else:
                if reconstructed is not None and not attempt_is_safety_stop:
                    raise RuntimeError(
                        f"{provider} attempt marked schema-invalid but raw JSON is valid"
                    )
                if int(attempt.get("prediction", -1)) != -1:
                    raise RuntimeError(
                        f"{provider} schema-invalid attempt has a valid prediction"
                    )
                if not attempt_raw_response and not str(
                    attempt.get("provider_stop_reason") or ""
                ).strip():
                    raise RuntimeError(
                        f"{provider} empty schema-invalid attempt lacks stop reason"
                    )
        if "raw_prediction" not in row:
            raise RuntimeError(f"{provider} corrected row lacks raw_prediction")
        raw_prediction = int(row["raw_prediction"])
        last_status = str(attempt_history[-1]["status"])
        terminal_attempt = attempt_history[-1]
        terminal_bindings = {
            "api_path": terminal_attempt.get("api_path"),
            "provider_request_id": terminal_attempt.get("provider_request_id"),
            "model": terminal_attempt.get("provider_model"),
            "provider_stop_reason": terminal_attempt.get("provider_stop_reason"),
            "raw_response": str(terminal_attempt.get("raw_response") or ""),
        }
        if provider == "openrouter":
            terminal_bindings.update(
                {
                    "provider_reasoning": terminal_attempt.get(
                        "provider_reasoning"
                    ),
                    "provider_reasoning_details": terminal_attempt.get(
                        "provider_reasoning_details"
                    ),
                    "provider_refusal": terminal_attempt.get("provider_refusal"),
                    "openrouter_routed_provider": terminal_attempt.get(
                        "openrouter_routed_provider"
                    ),
                    "openrouter_native_finish_reason": terminal_attempt.get(
                        "openrouter_native_finish_reason"
                    ),
                    "openrouter_metadata": terminal_attempt.get(
                        "openrouter_metadata"
                    ),
                    "openrouter_usage": terminal_attempt.get("openrouter_usage"),
                    "provider_response_envelope": terminal_attempt.get(
                        "provider_response_envelope"
                    ),
                }
            )
        for field, expected_value in terminal_bindings.items():
            if row.get(field) != expected_value:
                raise RuntimeError(
                    f"{provider} terminal row/attempt mismatch for {field}: "
                    f"{row.get(field)!r} != {expected_value!r}"
                )
        reconstructed_terminal = _strict_policy_response(row["raw_response"])
        if last_status == "valid":
            if reconstructed_terminal is None:
                raise RuntimeError(
                    f"{provider} valid terminal row has schema-invalid raw JSON"
                )
            expected_terminal = {
                "raw_prediction": reconstructed_terminal["prediction"],
                "confidence": reconstructed_terminal["confidence"],
                "reasoning": reconstructed_terminal["reasoning"],
            }
            if raw_prediction != expected_terminal["raw_prediction"]:
                raise RuntimeError(
                    f"{provider} terminal prediction disagrees with raw JSON"
                )
            if not math.isclose(
                float(row.get("confidence", -1.0)),
                expected_terminal["confidence"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    f"{provider} terminal confidence disagrees with raw JSON"
                )
            if row.get("reasoning") != expected_terminal["reasoning"]:
                raise RuntimeError(
                    f"{provider} terminal reasoning disagrees with raw JSON"
                )
        stage = row_stage
        terminal_safety_values = _safety_stop_values(
            row.get("provider_stop_reason"),
            row.get("openrouter_native_finish_reason"),
            "refusal" if row.get("provider_refusal") is not None else None,
        )
        terminal_is_safety_stop = bool(terminal_safety_values)
        terminal_is_refusal = "refusal" in terminal_safety_values
        if terminal_is_safety_stop and last_status == "valid":
            raise RuntimeError(
                f"{provider} terminal safety stop {sorted(terminal_safety_values)} "
                "is marked as a valid decision"
            )
        final_prediction = int(row.get("prediction", -999))
        positive_score = row.get("positive_score")
        if last_status == "valid":
            confidence = float(row["confidence"])
            expected_positive_score = (
                confidence if raw_prediction == 1 else 1.0 - confidence
            )
            if positive_score is None or not math.isfinite(float(positive_score)):
                raise RuntimeError(f"{provider} valid row lacks a finite positive score")
            if not math.isclose(
                float(positive_score),
                expected_positive_score,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    f"{provider} positive score disagrees with raw class/confidence"
                )
        else:
            if positive_score is not None:
                raise RuntimeError(
                    f"{provider} terminal-invalid row has a positive score"
                )
            if final_prediction != -1:
                raise RuntimeError(
                    f"{provider} terminal-invalid row was converted to a valid prediction"
                )
        if stage == "validation":
            if bool(row.get("calibration_included")) != (last_status == "valid"):
                raise RuntimeError(
                    f"{provider} validation calibration-inclusion flag disagrees "
                    "with terminal validity"
                )
            if final_prediction != raw_prediction:
                raise RuntimeError(
                    f"{provider} validation prediction differs from its raw decision"
                )
        elif evaluation_mode == "balanced":
            if row.get("selected_threshold") is not None:
                raise RuntimeError(
                    f"{provider} balanced row falsely claims a selected threshold"
                )
            if final_prediction != raw_prediction:
                raise RuntimeError(
                    f"{provider} balanced prediction differs from its raw decision"
                )
        else:
            threshold = row.get("selected_threshold")
            if threshold is None or not math.isfinite(float(threshold)):
                raise RuntimeError(
                    f"{provider} deployment test row lacks a finite threshold"
                )
            if not 0.0 <= float(threshold) <= math.nextafter(1.0, 2.0):
                raise RuntimeError(f"{provider} deployment threshold is out of range")
            if last_status == "valid":
                expected_prediction = int(float(positive_score) >= float(threshold))
                if final_prediction != expected_prediction:
                    raise RuntimeError(
                        f"{provider} deployment prediction disagrees with score/threshold"
                    )
        terminal_status_counts[last_status] += 1
        terminal_status_counts_by_stage[stage][last_status] += 1
        cell_key = row_cell_key
        cell_counts = terminal_status_counts_by_cell.setdefault(
            cell_key, dict.fromkeys(terminal_status_counts, 0)
        )
        cell_counts[last_status] += 1
        if terminal_is_refusal:
            terminal_refusal_counts_by_stage[stage] += 1
            terminal_refusal_counts_by_cell[cell_key] += 1
        if terminal_is_safety_stop:
            terminal_safety_stop_counts_by_stage[stage] += 1
            terminal_safety_stop_counts_by_cell[cell_key] += 1
        if last_status == "request_error":
            if returned_model:
                raise RuntimeError(
                    f"{provider} request-error row falsely claims returned model "
                    f"{returned_model!r}"
                )
        else:
            if returned_model not in allowed_models:
                raise RuntimeError(
                    f"{provider} returned unapproved model ID {returned_model!r}; "
                    f"allowed={sorted(allowed_models)}"
                )
            returned_models.add(returned_model)
            if not str(row.get("provider_request_id") or "").strip():
                raise RuntimeError(
                    f"{provider} provider response lacks a request identifier"
                )
        if last_status == "valid" and not row["raw_response"]:
            raise RuntimeError(
                f"{provider} valid row has an empty raw_response"
            )
        if (
            last_status == "invalid_structured_output"
            and not row["raw_response"]
            and not str(row.get("provider_stop_reason") or "").strip()
        ):
            raise RuntimeError(
                f"{provider} empty schema-invalid response lacks a provider stop reason"
            )
        if (raw_prediction in {0, 1}) != (last_status == "valid"):
            raise RuntimeError(
                f"{provider} terminal attempt status disagrees with raw prediction"
            )
        for field in (
            "final_attempt_tokens",
            "final_attempt_latency_ms",
            "decision_known_input_tokens",
            "decision_known_output_tokens",
            "decision_known_total_tokens",
            "decision_total_token_usage_complete",
            "decision_input_output_token_split_complete",
            "decision_total_request_latency_ms",
            "decision_total_throttle_wait_seconds",
            "decision_total_retry_backoff_seconds",
            "decision_total_wall_latency_ms",
        ):
            if field not in row:
                raise RuntimeError(f"{provider} row lacks retry-inclusive {field}")
        expected_accounting = {
            "final_attempt_tokens": int(attempt_history[-1].get("total_tokens") or 0),
            "final_attempt_latency_ms": float(
                attempt_history[-1].get("request_latency_ms") or 0.0
            ),
            "decision_known_input_tokens": sum(
                int(attempt.get("input_tokens") or 0)
                for attempt in attempt_history
                if attempt.get("input_tokens") is not None
            ),
            "decision_known_output_tokens": sum(
                int(attempt.get("output_tokens") or 0)
                for attempt in attempt_history
                if attempt.get("output_tokens") is not None
            ),
            "decision_known_total_tokens": sum(
                int(attempt.get("total_tokens") or 0)
                for attempt in attempt_history
                if attempt.get("total_tokens") is not None
            ),
            "decision_total_token_usage_complete": all(
                bool(attempt.get("total_token_usage_available"))
                for attempt in attempt_history
            ),
            "decision_input_output_token_split_complete": all(
                bool(attempt.get("input_output_token_split_available"))
                for attempt in attempt_history
            ),
            "decision_total_request_latency_ms": sum(
                float(attempt.get("request_latency_ms") or 0.0)
                for attempt in attempt_history
            ),
            "decision_total_throttle_wait_seconds": sum(
                float(attempt.get("throttle_wait_seconds_before_attempt") or 0.0)
                for attempt in attempt_history
            ),
            "decision_total_retry_backoff_seconds": sum(
                float(attempt.get("retry_backoff_seconds_after_attempt") or 0.0)
                for attempt in attempt_history
            ),
        }
        for field, expected_value in expected_accounting.items():
            observed_value = row.get(field)
            if isinstance(expected_value, float):
                matches = math.isclose(
                    float(observed_value), expected_value, rel_tol=1e-9, abs_tol=1e-6
                )
            else:
                matches = observed_value == expected_value
            if not matches:
                raise RuntimeError(
                    f"{provider} retry accounting mismatch for {field}: "
                    f"{observed_value!r} != {expected_value!r}"
                )
        if int(row.get("tokens", -1)) != int(
            expected_accounting["decision_known_total_tokens"]
        ):
            raise RuntimeError(f"{provider} legacy token aggregate is inconsistent")
        active_component_lower_bound_ms = (
            float(row["decision_total_request_latency_ms"])
            + 1000.0 * float(row["decision_total_throttle_wait_seconds"])
            + 1000.0 * float(row["decision_total_retry_backoff_seconds"])
        )
        if (
            float(row["decision_total_wall_latency_ms"]) + 1e-6
            < active_component_lower_bound_ms
        ):
            raise RuntimeError(
                f"{provider} wall latency is shorter than its recorded active "
                "request/throttle/backoff components"
            )
        if provider == "openrouter":
            resumed = any(
                str(attempt.get("status")) == "execution_interruption"
                for attempt in attempt_history
            )
            expected_scope = (
                "active_execution_components_exclude_resume_pause"
                if resumed
                else "single_process_measured_or_component_lower_bound"
            )
            if row.get("decision_wall_latency_scope") != expected_scope:
                raise RuntimeError(
                    "OpenRouter decision wall-latency scope does not match its "
                    "interruption history"
                )

    def index(stage_rows: list[dict], stage: str) -> dict[tuple, dict]:
        output: dict[tuple, dict] = {}
        counts: defaultdict[tuple, int] = defaultdict(int)
        for row in stage_rows:
            key = _decision_key(row)
            if key in output:
                raise RuntimeError(f"Duplicate {provider} {stage} decision: {key}")
            output[key] = row
            counts[_condition_key(row)] += 1
        expected_count = test_per_fold if stage == "test" else validation_per_fold
        if expected_count == 0 and stage_rows:
            raise RuntimeError(f"Unexpected {provider} validation decisions")
        expected_cells = {
            (
                context,
                replicate,
                expected_feature_set,
                "session_sequence",
                None,
                fold,
            )
            for context in contexts
            for replicate in expected_replicates
            for fold in expected_folds
        }
        if set(counts) != expected_cells:
            raise RuntimeError(
                f"{provider} {stage} cells mismatch; missing={sorted(expected_cells-set(counts), key=str)[:3]}, "
                f"extra={sorted(set(counts)-expected_cells, key=str)[:3]}"
            )
        wrong_counts = {key: value for key, value in counts.items() if value != expected_count}
        if wrong_counts:
            raise RuntimeError(
                f"{provider} {stage} decisions per cell differ from {expected_count}: "
                f"{list(wrong_counts.items())[:3]}"
            )
        return output

    test_index = index(test_rows, "test")
    if validation_per_fold == 0 and validation_rows:
        raise RuntimeError(f"Unexpected {provider} validation decisions")
    validation_index = index(validation_rows, "validation") if validation_per_fold else {}

    if evaluation_mode == "deployment":
        def threshold_cell(row: dict) -> tuple:
            return (
                str(row["llm_context_mode"]),
                int(row["api_replicate_index"]),
                str(row["feature_set"]),
                str(row["sample_unit"]),
                row.get("window_seconds"),
                int(row["fold_index"]),
            )

        validation_by_cell: defaultdict[tuple, list[dict]] = defaultdict(list)
        test_by_cell: defaultdict[tuple, list[dict]] = defaultdict(list)
        for row in validation_rows:
            validation_by_cell[threshold_cell(row)].append(row)
        for row in test_rows:
            test_by_cell[threshold_cell(row)].append(row)
        if set(validation_by_cell) != set(test_by_cell):
            raise RuntimeError(
                f"{provider} deployment validation/test threshold cells differ"
            )
        for cell, cell_validation in validation_by_cell.items():
            reconstructed = _recompute_deployment_threshold(cell_validation)
            expected_invalid_rate = float(
                reconstructed["invalid_count"] / max(len(cell_validation), 1)
            )
            for row in [*cell_validation, *test_by_cell[cell]]:
                scalar_expectations = {
                    "selected_threshold": reconstructed["threshold"],
                    "validation_valid_count": reconstructed["valid_count"],
                    "validation_invalid_count": reconstructed["invalid_count"],
                    "validation_invalid_rate": expected_invalid_rate,
                    "validation_valid_support_0": reconstructed["valid_support_0"],
                    "validation_valid_support_1": reconstructed["valid_support_1"],
                    "validation_negative_count": reconstructed["valid_support_0"],
                    "minimum_resolvable_validation_fpr": reconstructed[
                        "minimum_resolvable_fpr"
                    ],
                    "validation_max_fpr_constraint": 0.05,
                }
                for field, expected_value in scalar_expectations.items():
                    observed = row.get(field)
                    if isinstance(expected_value, float):
                        matches = observed is not None and math.isclose(
                            float(observed), expected_value, rel_tol=1e-12, abs_tol=1e-12
                        )
                    else:
                        matches = observed == expected_value
                    if not matches:
                        raise RuntimeError(
                            f"{provider} deployment calibration mismatch for {field} "
                            f"in cell={cell}: {observed!r} != {expected_value!r}"
                        )
                for field in ("threshold_strategy", "calibration_status"):
                    if row.get(field) != reconstructed[field]:
                        raise RuntimeError(
                            f"{provider} deployment calibration mismatch for {field} "
                            f"in cell={cell}"
                        )
                expected_fpr = reconstructed["validation_fpr"]
                observed_fpr = row.get("validation_fpr")
                if expected_fpr is None:
                    if observed_fpr is not None:
                        raise RuntimeError(
                            f"{provider} fallback calibration falsely reports FPR"
                        )
                elif observed_fpr is None or not math.isclose(
                    float(observed_fpr), float(expected_fpr), rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise RuntimeError(
                        f"{provider} deployment validation FPR mismatch in cell={cell}"
                    )
            for row in test_by_cell[cell]:
                expected_metric_score = reconstructed["threshold_metric_score"]
                observed_metric_score = row.get("threshold_metric_score")
                if expected_metric_score is None:
                    if observed_metric_score is not None or row.get("threshold_metric") is not None:
                        raise RuntimeError(
                            f"{provider} fallback calibration reports a threshold metric"
                        )
                else:
                    if observed_metric_score is None or not math.isclose(
                        float(observed_metric_score),
                        float(expected_metric_score),
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    ):
                        raise RuntimeError(
                            f"{provider} deployment threshold metric mismatch in cell={cell}"
                        )
                    if row.get("threshold_metric") != "validation_recall_at_fpr_constraint":
                        raise RuntimeError(
                            f"{provider} deployment threshold metric name mismatch"
                        )

    # API replicates must reuse the identical frozen IDs and prompts. They add
    # repeated-call evidence, not independent data support.
    for stage_rows, stage in ((test_rows, "test"), (validation_rows, "validation")):
        if not stage_rows:
            continue
        grouped: defaultdict[tuple, dict[int, set[tuple]]] = defaultdict(dict)
        for row in stage_rows:
            group_key = (
                stage,
                str(row["llm_context_mode"]),
                str(row["feature_set"]),
                str(row["sample_unit"]),
                row.get("window_seconds"),
                int(row["fold_index"]),
            )
            grouped[group_key].setdefault(
                int(row["api_replicate_index"]), set()
            ).add(
                (
                    int(row["packet_id"]),
                    int(row["ground_truth"]),
                    str(row["system_prompt_hash"]),
                    str(row["user_prompt_hash"]),
                )
            )
        for key, by_replicate in grouped.items():
            if set(by_replicate) != expected_replicates:
                raise RuntimeError(f"{provider} replicate set mismatch for {key}")
            if len({frozenset(values) for values in by_replicate.values()}) != 1:
                raise RuntimeError(
                    f"{provider} repeated calls use different frozen inputs for {key}"
                )
        # Blind and memory are paired prompt conditions on the same exact
        # frozen records. Equal counts are insufficient: a disjoint sample of
        # the same size would invalidate the context comparison.
        by_replicate_context: defaultdict[tuple, dict[str, set[tuple]]] = (
            defaultdict(dict)
        )
        for row in stage_rows:
            key = (stage, int(row["api_replicate_index"]))
            context = str(row["llm_context_mode"])
            by_replicate_context[key].setdefault(context, set()).add(
                (
                    str(row["feature_set"]),
                    str(row["sample_unit"]),
                    row.get("window_seconds"),
                    int(row["fold_index"]),
                    int(row["packet_id"]),
                    int(row["session_id"]),
                    int(row["dataset_id"]),
                    int(row["ground_truth"]),
                    str(row["manifest_hash"]),
                    str(row["cohort_content_hash"]),
                    str(row["model_input_content_hash"]),
                    str(row["database_extraction_fingerprint"]),
                )
            )
        for key, by_context in by_replicate_context.items():
            if set(by_context) != contexts:
                raise RuntimeError(f"{provider} context set mismatch for {key}")
            if len({frozenset(values) for values in by_context.values()}) != 1:
                raise RuntimeError(
                    f"{provider} blind/memory conditions use different frozen "
                    f"records for {key}"
                )
    run_ids = sorted({str(row.get("run_id") or "") for row in test_rows + validation_rows})
    if len(run_ids) != 1 or not run_ids[0]:
        raise RuntimeError(f"{provider} artifact mixes or omits run IDs: {run_ids}")
    terminal_total = sum(terminal_status_counts.values())
    terminal_invalid_count = terminal_total - terminal_status_counts["valid"]
    terminal_invalid_rate = terminal_invalid_count / max(terminal_total, 1)
    terminal_refusal_count = sum(terminal_refusal_counts_by_stage.values())
    terminal_refusal_rate = terminal_refusal_count / max(terminal_total, 1)
    terminal_safety_stop_count = sum(
        terminal_safety_stop_counts_by_stage.values()
    )
    terminal_safety_stop_rate = terminal_safety_stop_count / max(terminal_total, 1)
    if terminal_status_counts["valid"] == 0:
        raise RuntimeError(
            f"{provider} artifact contains no valid provider response; "
            f"terminal_status_counts={terminal_status_counts}"
        )
    if terminal_invalid_rate > float(max_terminal_invalid_rate) + 1e-12:
        raise RuntimeError(
            f"{provider} terminal-invalid rate {terminal_invalid_rate:.6f} exceeds "
            f"the predeclared maximum {float(max_terminal_invalid_rate):.6f}; "
            f"terminal_status_counts={terminal_status_counts}"
        )
    terminal_cell_audit = []
    for cell_key, counts in sorted(terminal_status_counts_by_cell.items()):
        cell_total = sum(counts.values())
        cell_invalid_count = cell_total - counts["valid"]
        cell_invalid_rate = cell_invalid_count / max(cell_total, 1)
        cell_refusal_count = int(terminal_refusal_counts_by_cell[cell_key])
        cell_refusal_rate = cell_refusal_count / max(cell_total, 1)
        cell_safety_stop_count = int(
            terminal_safety_stop_counts_by_cell[cell_key]
        )
        cell_safety_stop_rate = cell_safety_stop_count / max(cell_total, 1)
        terminal_cell_audit.append(
            {
                "stage": cell_key[0],
                "llm_context_mode": cell_key[1],
                "api_replicate_index": int(cell_key[2]),
                "fold_index": int(cell_key[3]),
                "terminal_status_counts": counts,
                "terminal_invalid_count": int(cell_invalid_count),
                "terminal_invalid_rate": float(cell_invalid_rate),
                "terminal_refusal_count": cell_refusal_count,
                "terminal_refusal_rate": float(cell_refusal_rate),
                "terminal_safety_stop_count": cell_safety_stop_count,
                "terminal_safety_stop_rate": float(cell_safety_stop_rate),
            }
        )
        if cell_invalid_rate > float(max_terminal_invalid_rate) + 1e-12:
            raise RuntimeError(
                f"{provider} terminal-invalid rate {cell_invalid_rate:.6f} for "
                f"cell={cell_key} exceeds the predeclared maximum "
                f"{float(max_terminal_invalid_rate):.6f}; counts={counts}"
            )

    if (
        provider == "openrouter"
        and require_single_openrouter_route
        and len(openrouter_route_counts) != 1
    ):
        raise RuntimeError(
            "OpenRouter publication validation requires one stable selected upstream "
            f"route; observed={dict(sorted(openrouter_route_counts.items()))}. "
            "Pin one provider with fallbacks disabled and rerun, or explicitly use "
            "--allow-mixed-openrouter-routes for a routed-pipeline-only analysis."
        )
    openrouter_route_counts_by_cell_payload = [
        {
            "stage": cell_key[0],
            "llm_context_mode": cell_key[1],
            "api_replicate_index": int(cell_key[2]),
            "fold_index": int(cell_key[3]),
            "selected_route_counts": dict(sorted(counts.items())),
        }
        for cell_key, counts in sorted(openrouter_route_counts_by_cell.items())
    ]

    def accounting(stage_rows: list[dict]) -> dict:
        return {
            "logical_decisions": int(len(stage_rows)),
            "http_attempts": int(
                sum(int(row["http_attempts_for_decision"]) for row in stage_rows)
            ),
            "known_input_tokens": int(
                sum(int(row["decision_known_input_tokens"]) for row in stage_rows)
            ),
            "known_output_tokens": int(
                sum(int(row["decision_known_output_tokens"]) for row in stage_rows)
            ),
            "known_total_tokens": int(
                sum(int(row["decision_known_total_tokens"]) for row in stage_rows)
            ),
            "decisions_with_complete_total_token_usage": int(
                sum(bool(row["decision_total_token_usage_complete"]) for row in stage_rows)
            ),
            "decisions_with_complete_input_output_split": int(
                sum(
                    bool(row["decision_input_output_token_split_complete"])
                    for row in stage_rows
                )
            ),
            "request_latency_ms": float(
                sum(float(row["decision_total_request_latency_ms"]) for row in stage_rows)
            ),
            "throttle_wait_seconds": float(
                sum(float(row["decision_total_throttle_wait_seconds"]) for row in stage_rows)
            ),
            "retry_backoff_seconds": float(
                sum(float(row["decision_total_retry_backoff_seconds"]) for row in stage_rows)
            ),
            "decision_wall_latency_ms": float(
                sum(float(row["decision_total_wall_latency_ms"]) for row in stage_rows)
            ),
        }

    accounting_by_stage = {
        "test": accounting(test_rows),
        "validation": accounting(validation_rows),
        "overall": accounting([*test_rows, *validation_rows]),
    }
    return test_index, validation_index, {
        "test_decisions": int(len(test_rows)),
        "validation_decisions": int(len(validation_rows)),
        "test_metrics": _metrics(test_rows),
        "returned_models": sorted(returned_models),
        "allowed_returned_models": sorted(allowed_models),
        "terminal_status_counts": terminal_status_counts,
        "terminal_status_counts_by_stage": terminal_status_counts_by_stage,
        "terminal_status_counts_by_cell": terminal_cell_audit,
        "terminal_invalid_count": int(terminal_invalid_count),
        "terminal_invalid_rate": float(terminal_invalid_rate),
        "terminal_refusal_count": int(terminal_refusal_count),
        "terminal_refusal_rate": float(terminal_refusal_rate),
        "terminal_refusal_counts_by_stage": terminal_refusal_counts_by_stage,
        "terminal_refusal_rates_by_stage": {
            stage: float(
                terminal_refusal_counts_by_stage[stage]
                / max(sum(terminal_status_counts_by_stage[stage].values()), 1)
            )
            for stage in ("test", "validation")
        },
        "terminal_safety_stop_count": int(terminal_safety_stop_count),
        "terminal_safety_stop_rate": float(terminal_safety_stop_rate),
        "terminal_safety_stop_counts_by_stage": terminal_safety_stop_counts_by_stage,
        "provider_response_attempt_safety_stop_count": int(
            provider_response_attempt_safety_stop_count
        ),
        "provider_response_attempt_count": int(provider_response_attempt_count),
        "provider_response_attempt_refusal_count": int(
            provider_response_attempt_refusal_count
        ),
        "provider_response_attempt_refusal_rate": float(
            provider_response_attempt_refusal_count
            / max(provider_response_attempt_count, 1)
        ),
        "provider_response_attempt_stop_reason_counts": dict(
            sorted(provider_response_attempt_stop_reason_counts.items())
        ),
        "openrouter_route_policy": (
            "single_selected_upstream_route_required"
            if provider == "openrouter" and require_single_openrouter_route
            else (
                "mixed_routes_allowed_routed_pipeline_only"
                if provider == "openrouter"
                else None
            )
        ),
        "openrouter_selected_route_counts": (
            dict(sorted(openrouter_route_counts.items()))
            if provider == "openrouter"
            else None
        ),
        "openrouter_selected_route_details": (
            [openrouter_route_details[key] for key in sorted(openrouter_route_details)]
            if provider == "openrouter"
            else None
        ),
        "openrouter_selected_route_counts_by_cell": (
            openrouter_route_counts_by_cell_payload
            if provider == "openrouter"
            else None
        ),
        "openrouter_usage_audit": (
            {
                "provider_response_attempts": int(provider_response_attempt_count),
                "attempts_with_full_usage": int(openrouter_usage_response_count),
                "attempts_with_cost": int(openrouter_usage_cost_count),
                "reported_cost_total": float(openrouter_usage_cost_total),
                "attempts_with_reasoning_tokens": int(
                    openrouter_reasoning_token_count_available
                ),
                "reported_reasoning_tokens_total": float(
                    openrouter_reasoning_tokens_total
                ),
                "attempts_with_cached_tokens": int(
                    openrouter_cached_token_count_available
                ),
                "reported_cached_tokens_total": float(
                    openrouter_cached_tokens_total
                ),
                "router_guardrail_block_attempts": int(
                    openrouter_guardrail_block_attempt_count
                ),
                "currency_claim_status": (
                    "provider_reported_cost_complete"
                    if openrouter_usage_cost_count == provider_response_attempt_count
                    else "not_estimated_incomplete_provider_cost_fields"
                ),
            }
            if provider == "openrouter"
            else None
        ),
        "maximum_terminal_invalid_rate": float(max_terminal_invalid_rate),
        "request_controls": expected_controls,
        "retry_inclusive_accounting_by_stage": accounting_by_stage,
        "cost_interpretation": (
            "Known token totals include all recorded attempts and both validation/test "
            "stages; exact currency requires provider billing/cache records."
        ),
        "run_id": run_ids[0],
        "feature_set": expected_feature_set,
        "budget_profile": expected_budget_profile,
        "replicate_consistency": _replicate_consistency(test_rows, api_replicates),
    }


def _validate_write_ahead_manifest_binding(
    payload: dict,
    *,
    final_by_stage: dict[tuple, dict],
    provider: str,
) -> dict:
    bindings = payload.get("manifest_bindings")
    if not isinstance(bindings, list) or len(bindings) != 1:
        raise RuntimeError(
            f"{provider} paper_mercury_3rep journal must sign exactly one "
            "manifest binding"
        )
    if not final_by_stage:
        raise RuntimeError(
            f"{provider} cannot validate a manifest binding without final decisions"
        )
    binding = bindings[0]
    if not isinstance(binding, dict):
        raise RuntimeError(f"{provider} journal manifest binding is malformed")
    expected = {
        "sample_unit": "session_sequence",
        "feature_set": "mercury",
        "prefix_packets": None,
        "prefix_observation_policy": None,
    }
    for field in (
        "manifest_hash",
        "cohort_content_hash",
        "model_input_content_hash",
        "database_extraction_fingerprint",
    ):
        values = {
            str(row.get(field) or "").strip()
            for row in final_by_stage.values()
        }
        if len(values) != 1 or not next(iter(values)):
            raise RuntimeError(
                f"{provider} final artifact mixes or omits {field}"
            )
        expected[field] = next(iter(values))
    if set(binding) != set(expected) or binding != expected:
        raise RuntimeError(
            f"{provider} signed manifest binding differs from the final artifact"
        )
    return dict(binding)


def _validate_write_ahead_journal(
    events: list[dict],
    *,
    final_by_stage: dict[tuple, dict],
    provider: str,
    requested_model: str,
    expected_run_id: str,
) -> dict:
    """Independently reconstruct the schema-v1 paid-wire audit."""
    if not events or str(events[0].get("record_type") or "") != "run_start":
        raise RuntimeError(
            f"{provider} write-ahead journal must begin with run_start"
        )
    if any(key[0] != "test" for key in final_by_stage):
        raise RuntimeError(
            f"{provider} balanced Mercury write-ahead audit is test-only"
        )

    expected_api_path = {
        "openai": "openai_responses",
        "anthropic": "anthropic_messages",
        "openrouter": "openrouter_chat_completions",
    }.get(provider)
    if expected_api_path is None:
        raise ValueError(f"Unsupported provider validator: {provider}")
    frozen_binding_fields = (
        "run_id",
        "experiment",
        "llm_context_mode",
        "api_replicate_index",
        "repeat_index",
        "fold_index",
        "split_mode",
        "packet_id",
        "session_id",
        "dataset_id",
        "ground_truth",
        "manifest_hash",
        "cohort_content_hash",
        "model_input_content_hash",
        "database_extraction_fingerprint",
        "feature_set",
        "sample_unit",
        "evaluation_mode",
        "memory_n_examples",
        "memory_context_hash",
        "memory_family_mode",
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
    terminal_by_stage: dict[tuple, dict] = {}
    terminal_positions: dict[tuple, int] = {}
    interruptions_by_stage: defaultdict[tuple, list[tuple[int, dict]]] = (
        defaultdict(list)
    )
    wire_starts: dict[tuple[tuple, int], dict] = {}
    wire_start_positions: dict[tuple[tuple, int], int] = {}
    wire_completions: dict[tuple[tuple, int], dict] = {}
    wire_completion_positions: dict[tuple[tuple, int], int] = {}

    for position, event in enumerate(events):
        record_type = str(event.get("record_type") or "")
        if str(event.get("journal_event_id") or "") != _journal_event_id(event):
            raise RuntimeError(
                f"{provider} write-ahead journal event identity digest is corrupt"
            )
        if record_type == "run_start":
            if position != 0:
                raise RuntimeError(
                    f"{provider} write-ahead journal reorders run_start"
                )
            continue
        if record_type not in {
            "wire_attempt_started",
            "wire_attempt_completed",
            "execution_interruption",
            "test_api_attempt",
        }:
            raise RuntimeError(
                f"{provider} write-ahead journal has unexpected event={record_type!r}"
            )
        if str(event.get("run_id") or "") != expected_run_id:
            raise RuntimeError(
                f"{provider} write-ahead journal contains a foreign run ID"
            )
        if str(event.get("requested_provider") or "") != provider:
            raise RuntimeError(
                f"{provider} write-ahead journal contains a foreign provider"
            )
        if str(event.get("requested_model") or "") != requested_model:
            raise RuntimeError(
                f"{provider} write-ahead journal contains a foreign model"
            )

        if record_type in {"wire_attempt_started", "wire_attempt_completed"}:
            if str(event.get("interrupted_record_type") or "") != "test_api_attempt":
                raise RuntimeError(
                    f"{provider} Mercury wire event has a foreign logical stage"
                )
            key = _stage_identity(event, "test")
            if key not in final_by_stage:
                raise RuntimeError(
                    f"{provider} wire attempt is not bound to a final decision"
                )
            final_row = final_by_stage[key]
            for field in frozen_binding_fields:
                if event.get(field) != final_row.get(field):
                    raise RuntimeError(
                        f"{provider} wire/final mismatch for field={field}"
                    )
            decision_key = _journal_decision_key(
                event, record_type="test_api_attempt"
            )
            attempt_index = int(event.get("attempt_index", -1))
            try:
                expected_attempt_key = _journal_wire_attempt_key(
                    decision_key, attempt_index
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{provider} wire attempt has an invalid attempt index"
                ) from exc
            if (
                str(event.get("decision_key") or "") != decision_key
                or attempt_index not in {1, 2, 3}
                or str(event.get("attempt_key") or "") != expected_attempt_key
                or int(event.get("wire_attempt_schema_version", -1)) != 1
            ):
                raise RuntimeError(
                    f"{provider} wire attempt identity/schema is corrupt"
                )
            wire_attempt = event.get("wire_attempt")
            if (
                not isinstance(wire_attempt, dict)
                or int(wire_attempt.get("attempt_index", -1)) != attempt_index
                or str(wire_attempt.get("api_path") or "") != expected_api_path
                or event.get("provider_request_id")
                != wire_attempt.get("provider_request_id")
                or event.get("queried_at_utc")
                != wire_attempt.get("queried_at_utc")
            ):
                raise RuntimeError(f"{provider} wire attempt payload is malformed")
            wire_key = (key, attempt_index)
            if record_type == "wire_attempt_started":
                if wire_key in wire_starts or wire_key in wire_completions:
                    raise RuntimeError(
                        f"{provider} duplicates or reorders a wire-attempt start"
                    )
                if (
                    event.get("provider_request_id") is not None
                    or wire_attempt.get("provider_request_id") is not None
                    or wire_attempt.get("status") is not None
                    or wire_attempt.get("requested_provider") != provider
                    or wire_attempt.get("requested_model") != requested_model
                    or int(wire_attempt.get("requested_max_output_tokens", -1))
                    != int(final_row.get("requested_max_output_tokens", -2))
                    or not str(wire_attempt.get("queried_at_utc") or "")
                ):
                    raise RuntimeError(
                        f"{provider} wire-attempt start payload is inconsistent"
                    )
                wire_starts[wire_key] = event
                wire_start_positions[wire_key] = position
            else:
                if wire_key not in wire_starts or wire_key in wire_completions:
                    raise RuntimeError(
                        f"{provider} wire-attempt completion lacks one prior "
                        "unique start"
                    )
                started = wire_starts[wire_key]
                excluded_pair_fields = {
                    "record_type",
                    "journal_event_id",
                    "provider_request_id",
                    "wire_attempt",
                }
                for field in (set(started) | set(event)) - excluded_pair_fields:
                    if started.get(field) != event.get(field):
                        raise RuntimeError(
                            f"{provider} wire start/completion provenance changed "
                            f"for field={field}"
                        )
                started_wire = started["wire_attempt"]
                for field in (
                    "attempt_index",
                    "api_path",
                    "throttle_wait_seconds_before_attempt",
                    "queried_at_utc",
                ):
                    if started_wire.get(field) != wire_attempt.get(field):
                        raise RuntimeError(
                            f"{provider} wire start/completion payload changed "
                            f"for field={field}"
                        )
                if str(wire_attempt.get("status") or "") not in {
                    "valid",
                    "invalid_structured_output",
                    "request_error",
                    "execution_interruption",
                }:
                    raise RuntimeError(
                        f"{provider} wire completion has an unknown status"
                    )
                wire_completions[wire_key] = event
                wire_completion_positions[wire_key] = position
            continue

        if record_type == "execution_interruption":
            if str(event.get("interrupted_record_type") or "") != "test_api_attempt":
                raise RuntimeError(
                    f"{provider} Mercury interruption has a foreign logical stage"
                )
            key = _stage_identity(event, "test")
            if key not in final_by_stage:
                raise RuntimeError(
                    f"{provider} interruption is not bound to a final decision"
                )
            final_row = final_by_stage[key]
            for field in frozen_binding_fields:
                if event.get(field) != final_row.get(field):
                    raise RuntimeError(
                        f"{provider} interruption/final mismatch for field={field}"
                    )
            history = event.get("attempt_history")
            if not isinstance(history, list) or not history:
                raise RuntimeError(f"{provider} interruption has no attempt history")
            if [int(item.get("attempt_index", -1)) for item in history] != list(
                range(1, len(history) + 1)
            ):
                raise RuntimeError(
                    f"{provider} interruption attempts are non-contiguous"
                )
            if str(history[-1].get("status") or "") != "execution_interruption":
                raise RuntimeError(
                    f"{provider} interruption lacks its wire stop"
                )
            for attempt_index, attempt in enumerate(history, start=1):
                wire_key = (key, attempt_index)
                completion = wire_completions.get(wire_key)
                if completion is None:
                    raise RuntimeError(
                        f"{provider} interruption precedes its wire completion"
                    )
                if completion.get("wire_attempt") != attempt:
                    raise RuntimeError(
                        f"{provider} interruption/wire history mismatch"
                    )
                if wire_completion_positions[wire_key] >= position:
                    raise RuntimeError(
                        f"{provider} interruption precedes its wire completion"
                    )
            prior = interruptions_by_stage[key]
            if prior:
                prior_history = prior[-1][1]["attempt_history"]
                if (
                    len(history) <= len(prior_history)
                    or history[: len(prior_history)] != prior_history
                ):
                    raise RuntimeError(
                        f"{provider} interruption history is not cumulative"
                    )
            interruptions_by_stage[key].append((position, event))
            continue

        key = _stage_identity(event, "test")
        if key not in final_by_stage:
            raise RuntimeError(
                f"{provider} terminal event is not bound to a final decision"
            )
        if str(event.get("decision_key") or "") != _journal_decision_key(event):
            raise RuntimeError(
                f"{provider} terminal decision-key digest is corrupt"
            )
        if key in terminal_by_stage:
            raise RuntimeError(f"Duplicate {provider} terminal journal decision: {key}")
        history = event.get("attempt_history")
        if not isinstance(history, list) or not history:
            raise RuntimeError(
                f"{provider} terminal decision has no attempt history"
            )
        for attempt_index, attempt in enumerate(history, start=1):
            wire_key = (key, attempt_index)
            completion = wire_completions.get(wire_key)
            if completion is None or wire_completion_positions[wire_key] >= position:
                raise RuntimeError(
                    f"{provider} terminal decision precedes its wire completion"
                )
            if completion.get("wire_attempt") != attempt:
                raise RuntimeError(f"{provider} terminal/wire history mismatch")
        terminal_by_stage[key] = event
        terminal_positions[key] = position

    if set(terminal_by_stage) != set(final_by_stage):
        raise RuntimeError(
            f"{provider} write-ahead journal/final decision identities differ"
        )
    expected_wire_keys: set[tuple[tuple, int]] = set()
    for key, final_row in final_by_stage.items():
        terminal = terminal_by_stage[key]
        for field, value in final_row.items():
            if field != "record_type" and terminal.get(field) != value:
                raise RuntimeError(
                    f"{provider} write-ahead terminal/final mismatch for "
                    f"field={field}, key={key}"
                )
        history = final_row.get("attempt_history")
        if not isinstance(history, list) or not history:
            raise RuntimeError(
                f"{provider} final decision has no provider-attempt history"
            )
        if [int(item.get("attempt_index", -1)) for item in history] != list(
            range(1, len(history) + 1)
        ) or len(history) > 3:
            raise RuntimeError(
                f"{provider} final decision has invalid attempt indices"
            )
        for attempt_index, attempt in enumerate(history, start=1):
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
            for index, attempt in enumerate(history)
            if str(attempt.get("status") or "") == "execution_interruption"
        ]
        keyed_interruptions = interruptions_by_stage.get(key, [])
        event_attempt_positions = [
            len(event["attempt_history"]) for _position, event in keyed_interruptions
        ]
        if event_attempt_positions != interruption_positions:
            raise RuntimeError(
                f"{provider} interruption events do not exactly cover the final "
                "attempt history"
            )
        for (event_position, event), attempt_position in zip(
            keyed_interruptions, interruption_positions
        ):
            prefix_history = event["attempt_history"]
            if history[: len(prefix_history)] != prefix_history:
                raise RuntimeError(
                    f"{provider} terminal history does not preserve interruption calls"
                )
            if event_position >= terminal_positions[key]:
                raise RuntimeError(
                    f"{provider} interruption occurs after its terminal decision"
                )
            next_wire_key = (key, attempt_position + 1)
            if (
                next_wire_key in wire_start_positions
                and wire_start_positions[next_wire_key] <= event_position
            ):
                raise RuntimeError(
                    f"{provider} resumed wire attempt precedes its interruption"
                )
    if (
        set(wire_starts) != expected_wire_keys
        or set(wire_completions) != expected_wire_keys
    ):
        raise RuntimeError(
            f"{provider} wire-attempt journal contains missing or extra calls"
        )
    return {
        "schema_version": 1,
        "terminal_decision_count": int(len(terminal_by_stage)),
        "wire_attempt_start_count": int(len(wire_starts)),
        "wire_attempt_completion_count": int(len(wire_completions)),
        "execution_interruption_event_count": int(
            sum(len(values) for values in interruptions_by_stage.values())
        ),
        "coverage": "exact_start_completion_terminal_and_resume_history",
    }


def _validate_journal(
    events: list[dict],
    *,
    provider: str,
    requested_model: str,
    evaluation_mode: str,
    contexts: set[str],
    api_replicates: int,
    test_index: dict[tuple, dict],
    validation_index: dict[tuple, dict],
    expected_run_id: str,
    expected_feature_set: str = "minimal",
    expected_budget_profile: str | None = None,
    expected_folds: int | None = None,
    expected_test_per_fold: int | None = None,
    expected_validation_per_fold: int | None = None,
    expected_requests_per_minute: float = 50.0,
    expected_openrouter_provider_preferences: dict | None = None,
) -> dict:
    # Match _validate_provider's low-level fixture compatibility.  Production
    # CLI calls always supply the resolved profile explicitly.
    enforce_expected_budget_protocol = expected_budget_profile is not None
    expected_feature_set, expected_budget_profile = (
        _resolve_expected_budget_profile(
            expected_feature_set,
            expected_budget_profile,
        )
    )
    if enforce_expected_budget_protocol:
        _require_expected_budget_profile_protocol(
            expected_feature_set=expected_feature_set,
            expected_budget_profile=expected_budget_profile,
            evaluation_mode=evaluation_mode,
            contexts=contexts,
            api_replicates=api_replicates,
            folds=expected_folds,
            test_per_fold=expected_test_per_fold,
            validation_per_fold=expected_validation_per_fold,
        )
    starts = [event for event in events if event.get("record_type") == "run_start"]
    if len(starts) != 1:
        raise RuntimeError(
            f"{provider} journal requires exactly one run_start; observed={len(starts)}"
        )
    start = starts[0]
    if str(start.get("run_id") or "") != expected_run_id:
        raise RuntimeError(
            f"{provider} journal run_id differs from final artifact: "
            f"{start.get('run_id')!r} != {expected_run_id!r}"
        )
    payload = start.get("run_signature_payload")
    if not isinstance(payload, dict):
        raise RuntimeError(f"{provider} journal lacks a recovery-signature payload")
    if str(start.get("run_signature")) != _canonical_sha256(payload):
        raise RuntimeError(f"{provider} journal recovery signature is corrupt")
    expected_payload = {
        "recovery_schema_version": 2,
        "provider": provider,
        "requested_model": requested_model,
        "evaluation_mode": evaluation_mode,
        "budget_profile": expected_budget_profile,
        "api_replicates": int(api_replicates),
        "family_stratified_balanced": True,
        "memory_family_mode": "neutral",
        "openai_api_path": "responses",
        "context_execution_order": (
            "counterbalanced_by_api_replicate: even=configured_order, "
            "odd=reversed_order"
        ),
    }
    for field, expected_value in expected_payload.items():
        if payload.get(field) != expected_value:
            raise RuntimeError(
                f"{provider} journal signature mismatch for {field}: "
                f"{payload.get(field)!r} != {expected_value!r}"
            )
    write_ahead_required = expected_budget_profile == "paper_mercury_3rep"
    if write_ahead_required and int(
        payload.get("wire_attempt_journal_schema_version", -1)
    ) != 1:
        raise RuntimeError(
            f"{provider} paper_mercury_3rep journal lacks its signed "
            "write-ahead wire-attempt schema"
        )
    if provider == "openrouter" and payload.get("provider_model") != requested_model:
        raise RuntimeError("openrouter journal provider-model binding mismatch")
    if set(payload.get("context_modes") or []) != contexts:
        raise RuntimeError(f"{provider} journal context set differs from final artifact")
    observed_folds = sorted(
        {
            int(row.get("fold_index", -1))
            for row in [*test_index.values(), *validation_index.values()]
        }
    )
    if payload.get("allowed_repeat_indices") != observed_folds:
        raise RuntimeError(
            f"{provider} journal repeat/fold set differs from final artifact"
        )
    if str(payload.get("split_mode")) != "source_balanced_5fold":
        raise RuntimeError(f"{provider} journal uses a foreign split mode")
    if bool(payload.get("include_censored")):
        raise RuntimeError(f"{provider} primary journal includes censored records")
    specs = payload.get("specs")
    if not isinstance(specs, list) or len(specs) != 1:
        raise RuntimeError(f"{provider} primary journal must bind exactly one spec")
    spec = specs[0]
    spec_expectations = {
        "sample_unit": "session_sequence",
        "feature_set": expected_feature_set,
        "evaluation_mode": evaluation_mode,
        "split_mode": "source_balanced_5fold",
        "window_seconds": None,
        "include_censored": False,
        "allow_capped_sensitivity": False,
    }
    for field, expected_value in spec_expectations.items():
        if spec.get(field) != expected_value:
            raise RuntimeError(f"{provider} journal spec mismatch for {field}")
    expected_test_per_fold = len(test_index) // max(
        len(contexts) * int(api_replicates) * len(observed_folds), 1
    )
    expected_validation_per_fold = len(validation_index) // max(
        len(contexts) * int(api_replicates) * len(observed_folds), 1
    )
    if int(payload.get("balanced_samples_per_repeat", -1)) != expected_test_per_fold:
        raise RuntimeError(f"{provider} journal balanced sample budget mismatch")
    if evaluation_mode == "deployment":
        if int(payload.get("deployment_test_samples_per_repeat", -1)) != expected_test_per_fold:
            raise RuntimeError(f"{provider} journal deployment test budget mismatch")
        if int(payload.get("deployment_validation_samples_per_repeat", -1)) != expected_validation_per_fold:
            raise RuntimeError(
                f"{provider} journal deployment validation budget mismatch"
            )
    expected_invalid_policy = {
        "test": "count_as_wrong",
        "validation": "exclude_from_threshold_fit",
        "insufficient_calibration": "fixed_0.5_fallback",
        "fallback_threshold": 0.5,
    }
    if payload.get("invalid_output_policy") != expected_invalid_policy:
        raise RuntimeError(f"{provider} journal invalid-output policy mismatch")
    if int(payload.get("provider_retry_max", -1)) != 3:
        raise RuntimeError(f"{provider} journal retry budget mismatch")
    if float(payload.get("provider_requests_per_minute", -1)) != float(
        expected_requests_per_minute
    ):
        raise RuntimeError(f"{provider} journal RPM mismatch")
    if not str(payload.get("llm_config_sha256") or ""):
        raise RuntimeError(f"{provider} journal lacks LLM configuration hash")
    sdk_versions = payload.get("provider_sdk_versions")
    if (
        not isinstance(sdk_versions, dict)
        or not str(sdk_versions.get("openai") or "")
        or not str(sdk_versions.get("anthropic") or "")
    ):
        raise RuntimeError(f"{provider} journal lacks provider SDK versions")
    code_hashes = payload.get("code_sha256")
    if not isinstance(code_hashes, dict) or not code_hashes or any(
        not str(value or "") for value in code_hashes.values()
    ):
        raise RuntimeError(f"{provider} journal lacks complete code hashes")
    request_semantics = payload.get("request_semantics") or {}
    semantic_expectations = {
        "classification_label_vocabulary": "policy",
        "response_format": "json_schema",
        "configured_legacy_temperature": 0.0,
        "openai_effective_temperature": None,
        "openai_sampling_parameters": "temperature_omitted",
        "openai_reasoning_effort": "medium",
        "openai_text_verbosity": "low",
        "openai_effective_max_output_tokens": 2048,
        "anthropic_effort": "medium",
        "anthropic_thinking": {"type": "adaptive"},
        "anthropic_effective_temperature": None,
        "anthropic_sampling_parameters": "omitted",
        "anthropic_effective_max_output_tokens": 2048,
        "requests_per_minute": float(expected_requests_per_minute),
        "sdk_automatic_retries": 0,
        "retry_max": 3,
        "retry_delay_seconds": 5.0,
    }
    if provider == "openrouter":
        semantic_expectations.update(
            {
                "openrouter_base_url": "https://openrouter.ai/api/v1",
                "openrouter_reasoning": {"enabled": True},
                "openrouter_provider_preferences": dict(
                    expected_openrouter_provider_preferences
                    or {"require_parameters": True}
                ),
                "openrouter_router_metadata": "enabled",
                "openrouter_response_cache": "false",
                "openrouter_free_max_planned_decisions": 2,
                "openrouter_effective_temperature": None,
                "openrouter_sampling_parameters": "omitted",
                "openrouter_effective_max_output_tokens": 2048,
            }
        )
        if payload.get("openrouter_transport_sdk") != "openai":
            raise RuntimeError("openrouter journal lacks its OpenAI-SDK transport binding")
    for field, expected_value in semantic_expectations.items():
        if request_semantics.get(field) != expected_value:
            raise RuntimeError(
                f"{provider} journal request semantics mismatch for {field}"
            )

    final_by_stage: dict[tuple, dict] = {}
    for row in test_index.values():
        final_by_stage[_stage_identity(row, "test")] = row
    for row in validation_index.values():
        final_by_stage[_stage_identity(row, "validation")] = row
    write_ahead_audit = (
        {
            **_validate_write_ahead_journal(
                events,
                final_by_stage=final_by_stage,
                provider=provider,
                requested_model=requested_model,
                expected_run_id=expected_run_id,
            ),
            "manifest_binding": _validate_write_ahead_manifest_binding(
                payload,
                final_by_stage=final_by_stage,
                provider=provider,
            ),
        }
        if write_ahead_required
        else None
    )
    journal_by_stage: dict[tuple, dict] = {}
    interruption_events: list[dict] = []
    interruption_events_by_stage: defaultdict[tuple, list[dict]] = defaultdict(list)
    for event in events:
        record_type = str(event.get("record_type"))
        if record_type == "execution_interruption":
            if str(event.get("run_id") or "") != expected_run_id:
                raise RuntimeError(
                    f"{provider} interruption journal contains a foreign run ID"
                )
            if str(event.get("requested_provider") or "") != provider:
                raise RuntimeError(
                    f"{provider} interruption journal contains a foreign provider"
                )
            if str(event.get("requested_model") or "") != requested_model:
                raise RuntimeError(
                    f"{provider} interruption journal contains a foreign model"
                )
            attempts = event.get("attempt_history")
            if not isinstance(attempts, list) or not attempts:
                raise RuntimeError(
                    f"{provider} interruption journal lacks attempted wire calls"
                )
            interrupted_record_type = str(event.get("interrupted_record_type") or "")
            if interrupted_record_type not in {
                "test_api_attempt",
                "validation_api_attempt",
            }:
                raise RuntimeError(
                    f"{provider} interruption journal lacks its logical stage"
                )
            interrupted_stage = (
                "test"
                if interrupted_record_type == "test_api_attempt"
                else "validation"
            )
            try:
                interruption_key = _stage_identity(event, interrupted_stage)
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{provider} interruption journal lacks decision identity"
                ) from exc
            if interruption_key not in final_by_stage:
                raise RuntimeError(
                    f"{provider} interruption journal is not bound to a final "
                    f"decision: {interruption_key}"
                )
            attempt_indices = [
                int(attempt.get("attempt_index", -1)) for attempt in attempts
            ]
            if attempt_indices != list(range(1, len(attempts) + 1)):
                raise RuntimeError(
                    f"{provider} interruption journal has non-contiguous attempts"
                )
            if any(str(attempt.get("status")) == "valid" for attempt in attempts):
                raise RuntimeError(
                    f"{provider} interruption journal continues after a valid response"
                )
            terminal = attempts[-1]
            if terminal.get("status") != "execution_interruption":
                raise RuntimeError(
                    f"{provider} interruption journal has no terminal interruption"
                )
            if str(terminal.get("provider_stop_reason")) != "quota_or_rate_limit":
                raise RuntimeError(
                    f"{provider} interruption journal has an unknown stop reason"
                )
            if terminal.get("provider_model") or terminal.get(
                "provider_request_id"
            ):
                raise RuntimeError(
                    f"{provider} interruption claims returned model provenance"
                )
            prior_events = interruption_events_by_stage[interruption_key]
            if prior_events:
                prior_attempts = prior_events[-1]["attempt_history"]
                if (
                    len(attempts) <= len(prior_attempts)
                    or attempts[: len(prior_attempts)] != prior_attempts
                ):
                    raise RuntimeError(
                        f"{provider} cumulative interruption history does not "
                        "strictly extend its prior prefix"
                    )
            interruption_events_by_stage[interruption_key].append(event)
            interruption_events.append(event)
            continue
        if record_type not in {"test_api_attempt", "validation_api_attempt"}:
            continue
        if str(event.get("run_id") or "") != expected_run_id:
            raise RuntimeError(f"{provider} journal contains a foreign run ID")
        if str(event.get("requested_provider") or "") != provider:
            raise RuntimeError(f"{provider} journal contains a foreign provider")
        if str(event.get("requested_model") or "") != requested_model:
            raise RuntimeError(f"{provider} journal contains a foreign requested model")
        stage = "test" if record_type == "test_api_attempt" else "validation"
        key = _stage_identity(event, stage)
        if key in journal_by_stage:
            raise RuntimeError(f"Duplicate {provider} terminal journal decision: {key}")
        journal_by_stage[key] = event
    if set(journal_by_stage) != set(final_by_stage):
        raise RuntimeError(
            f"{provider} journal/final decision mismatch: "
            f"journal_only={list(set(journal_by_stage)-set(final_by_stage))[:3]}, "
            f"final_only={list(set(final_by_stage)-set(journal_by_stage))[:3]}"
        )
    for key, final_row in final_by_stage.items():
        keyed_interruptions = interruption_events_by_stage.get(key, [])
        terminal_history = final_by_stage[key].get("attempt_history")
        journal_terminal_history = journal_by_stage[key].get("attempt_history")
        if not isinstance(terminal_history, list) or not isinstance(
            journal_terminal_history, list
        ):
            raise RuntimeError(
                f"{provider} interrupted decision lacks terminal attempt history"
            )
        if terminal_history != journal_terminal_history:
            raise RuntimeError(
                f"{provider} interrupted terminal journal/final histories differ"
            )
        interruption_attempt_positions = [
            index + 1
            for index, attempt in enumerate(terminal_history)
            if str(attempt.get("status")) == "execution_interruption"
        ]
        interruption_event_positions = [
            len(event["attempt_history"]) for event in keyed_interruptions
        ]
        if interruption_event_positions != interruption_attempt_positions:
            raise RuntimeError(
                f"{provider} interruption-event coverage does not match the "
                f"terminal attempt history for {key}: "
                f"events={interruption_event_positions}, "
                f"attempts={interruption_attempt_positions}"
            )
        for interruption_event in keyed_interruptions:
            interrupted_history = interruption_event["attempt_history"]
            if terminal_history[: len(interrupted_history)] != interrupted_history:
                raise RuntimeError(
                    f"{provider} terminal decision does not preserve its "
                    "interruption-history prefix"
                )
    for key, final_row in final_by_stage.items():
        journal_row = journal_by_stage[key]
        for field in (
            "run_id",
            "experiment",
            "ground_truth",
            "session_id",
            "dataset_id",
            "manifest_hash",
            "cohort_content_hash",
            "model_input_content_hash",
            "database_extraction_fingerprint",
            "system_prompt_hash",
            "user_prompt_hash",
            "system_prompt",
            "user_prompt",
            "raw_response",
            "requested_provider",
            "requested_model",
            "model",
            "api_path",
            "provider_request_id",
            "provider_stop_reason",
            "raw_prediction",
            "positive_score",
            "confidence",
            "reasoning",
            "invalid_output_reason",
            "attempt_history",
            "provider_reasoning",
            "provider_reasoning_details",
            "provider_refusal",
            "openrouter_routed_provider",
            "openrouter_native_finish_reason",
            "openrouter_metadata",
            "openrouter_usage",
            "provider_response_envelope",
            "decision_wall_latency_scope",
            "requested_openrouter_reasoning",
            "requested_openrouter_provider_preferences",
            "requested_openrouter_base_url",
            "requested_openrouter_router_metadata",
            "requested_openrouter_response_cache",
        ):
            final_value = (
                final_row.get("prediction")
                if field == "raw_prediction" and "raw_prediction" not in final_row
                else final_row.get(field)
            )
            if journal_row.get(field) != final_value:
                raise RuntimeError(
                    f"{provider} journal/final mismatch for {field}, key={key}"
                )
        if key[0] == "test":
            for field in (
                "prediction",
                "selected_threshold",
                "threshold_metric",
                "threshold_metric_score",
                "threshold_strategy",
                "validation_fpr",
                "validation_max_fpr_constraint",
                "validation_negative_count",
                "validation_valid_count",
                "validation_invalid_count",
                "validation_invalid_rate",
                "validation_valid_support_0",
                "validation_valid_support_1",
                "calibration_status",
                "minimum_resolvable_validation_fpr",
            ):
                if journal_row.get(field) != final_row.get(field):
                    raise RuntimeError(
                        f"{provider} journal/final mismatch for {field}, key={key}"
                    )
    return {
        "event_count": int(len(events)),
        "terminal_decision_count": int(len(journal_by_stage)),
        "execution_interruption_event_count": int(len(interruption_events)),
        # Each event adds exactly one new terminal interruption to a cumulative
        # history.  Counting history lengths would double-count earlier calls.
        "execution_interruption_http_attempt_count": int(len(interruption_events)),
        "execution_interruption_accounting_scope": (
            "interruption wire calls only; completed final-row accounting already "
            "contains the cumulative attempt history"
        ),
        "run_signature": str(start["run_signature"]),
        "run_id": str(start.get("run_id")),
        "recovery_schema_version": int(payload["recovery_schema_version"]),
        "wire_attempt_journal_schema_version": (
            int(payload["wire_attempt_journal_schema_version"])
            if write_ahead_required
            else payload.get("wire_attempt_journal_schema_version")
        ),
        "write_ahead_wire_audit": write_ahead_audit,
        "provider_sdk_versions": dict(sdk_versions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openai")
    parser.add_argument("--anthropic")
    parser.add_argument("--openrouter")
    parser.add_argument("--openai-run-id")
    parser.add_argument("--anthropic-run-id")
    parser.add_argument("--openrouter-run-id")
    parser.add_argument("--openai-journal")
    parser.add_argument("--anthropic-journal")
    parser.add_argument("--openrouter-journal")
    parser.add_argument(
        "--openrouter-model",
        default="z-ai/glm-5.2",
        help="Exact OpenRouter model requested by the additional artifact",
    )
    parser.add_argument(
        "--allow-mixed-openrouter-routes",
        action="store_true",
        help=(
            "Allow more than one selected upstream OpenRouter route. This weakens "
            "the condition to a mixed routed-pipeline analysis and is not the "
            "default publication gate."
        ),
    )
    parser.add_argument(
        "--expected-openrouter-provider-preferences-json",
        default='{"require_parameters":true}',
        help=(
            "Exact JSON object sent as OpenRouter provider preferences. Pass the "
            "pinned only/order/allow_fallbacks object after routing is amended."
        ),
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--allowed-openai-returned-model",
        action="append",
        default=None,
        help="Exact approved returned OpenAI model ID; repeat if needed",
    )
    parser.add_argument(
        "--allowed-anthropic-returned-model",
        action="append",
        default=None,
        help="Exact approved returned Anthropic model ID; repeat if needed",
    )
    parser.add_argument(
        "--allowed-openrouter-returned-model",
        action="append",
        default=None,
        help="Exact approved OpenRouter returned model ID; repeat if needed",
    )
    parser.add_argument(
        "--expected-openrouter-requests-per-minute",
        type=float,
        default=20.0,
    )
    parser.add_argument("--evaluation-mode", choices=["balanced", "deployment"], required=True)
    parser.add_argument(
        "--expected-feature-set",
        choices=sorted(_CORRECTED_WHOLE_RECORD_FEATURE_PROFILES),
        default="minimal",
        help=(
            "Exact corrected whole-record feature family. minimal requires the "
            "paper_primary journal profile; mercury defaults to paper_mercury."
        ),
    )
    parser.add_argument(
        "--expected-budget-profile",
        choices=sorted(_CORRECTED_WHOLE_RECORD_BUDGET_PROFILES),
        default=None,
        help=(
            "Exact journal budget profile. Omission preserves the existing "
            "feature-family default. Select paper_mercury_3rep explicitly for "
            "the immutable three-replicate Mercury protocol."
        ),
    )
    parser.add_argument("--expected-contexts", default="blind,memory")
    parser.add_argument("--expected-api-replicates", type=int, default=5)
    parser.add_argument("--expected-folds", type=int, default=5)
    parser.add_argument("--expected-test-per-fold", type=int, default=200)
    parser.add_argument("--expected-validation-per-fold", type=int, default=None)
    parser.add_argument(
        "--max-terminal-invalid-rate",
        type=float,
        default=0.05,
        help=(
            "Fail if request errors plus schema-invalid terminal outputs exceed this "
            "fraction; invalid decisions remain retained and scored as wrong"
        ),
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        expected_openrouter_provider_preferences = json.loads(
            args.expected_openrouter_provider_preferences_json
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            "--expected-openrouter-provider-preferences-json must be valid JSON"
        ) from exc
    if not isinstance(expected_openrouter_provider_preferences, dict):
        raise ValueError(
            "--expected-openrouter-provider-preferences-json must be a JSON object"
        )
    contexts = {item.strip() for item in args.expected_contexts.split(",") if item.strip()}
    if contexts == {"blind", "memory"}:
        context_artifact_label = "both"
    elif len(contexts) == 1 and next(iter(contexts)) in {"blind", "memory"}:
        context_artifact_label = next(iter(contexts))
    else:
        raise ValueError(
            "Expected contexts must be blind, memory, or the pair blind,memory"
        )
    validation_per_fold = (
        int(args.expected_validation_per_fold)
        if args.expected_validation_per_fold is not None
        else (200 if args.evaluation_mode == "deployment" else 0)
    )
    for value, name in (
        (args.expected_api_replicates, "replicates"),
        (args.expected_folds, "folds"),
        (args.expected_test_per_fold, "test rows"),
    ):
        if int(value) <= 0:
            raise ValueError(f"Expected {name} must be positive")
    if validation_per_fold < 0:
        raise ValueError("Expected validation rows cannot be negative")
    expected_feature_set, expected_budget_profile = (
        _resolve_expected_budget_profile(
            args.expected_feature_set,
            args.expected_budget_profile,
        )
    )
    _require_expected_budget_profile_protocol(
        expected_feature_set=expected_feature_set,
        expected_budget_profile=expected_budget_profile,
        evaluation_mode=args.evaluation_mode,
        contexts=contexts,
        api_replicates=args.expected_api_replicates,
        folds=args.expected_folds,
        test_per_fold=args.expected_test_per_fold,
        validation_per_fold=validation_per_fold,
    )

    results_dir = Path(args.results_dir).expanduser().resolve()
    paths: dict[str, Path] = {}
    include_openai = bool(args.openai or args.openai_run_id)
    include_anthropic = bool(args.anthropic or args.anthropic_run_id)
    for provider, explicit_path, run_id in (
        ("openai", args.openai, args.openai_run_id),
        ("anthropic", args.anthropic, args.anthropic_run_id),
    ):
        if explicit_path or run_id:
            paths[provider] = _resolve_provider_artifact(
                explicit_path=explicit_path,
                run_id=run_id,
                provider=provider,
                evaluation_mode=args.evaluation_mode,
                context_artifact_label=context_artifact_label,
                results_dir=results_dir,
            )
    include_openrouter = bool(args.openrouter or args.openrouter_run_id)
    if include_openrouter:
        paths["openrouter"] = _resolve_provider_artifact(
            explicit_path=args.openrouter,
            run_id=args.openrouter_run_id,
            provider="openrouter",
            evaluation_mode=args.evaluation_mode,
            context_artifact_label=context_artifact_label,
            results_dir=results_dir,
        )
    elif args.openrouter_journal or args.allowed_openrouter_returned_model:
        raise ValueError(
            "OpenRouter journal/model allow-list options require --openrouter or "
            "--openrouter-run-id"
        )
    if not paths:
        raise ValueError("Select at least one provider artifact or run ID")
    if not include_openai and (
        args.openai_journal or args.allowed_openai_returned_model
    ):
        raise ValueError("OpenAI journal/allow-list options require an OpenAI artifact")
    if not include_anthropic and (
        args.anthropic_journal or args.allowed_anthropic_returned_model
    ):
        raise ValueError(
            "Anthropic journal/allow-list options require an Anthropic artifact"
        )
    journal_paths: dict[str, Path] = {}
    if include_openai:
        journal_paths["openai"] = (
            Path(args.openai_journal).expanduser().resolve()
            if args.openai_journal
            else paths["openai"].with_suffix(".journal.jsonl")
        )
    if include_anthropic:
        journal_paths["anthropic"] = (
            Path(args.anthropic_journal).expanduser().resolve()
            if args.anthropic_journal
            else paths["anthropic"].with_suffix(".journal.jsonl")
        )
    if include_openrouter:
        journal_paths["openrouter"] = (
            Path(args.openrouter_journal).expanduser().resolve()
            if args.openrouter_journal
            else paths["openrouter"].with_suffix(".journal.jsonl")
        )
    allowed_returned_models = {}
    if include_openai:
        allowed_returned_models["openai"] = set(
            args.allowed_openai_returned_model or ["gpt-5.6-sol"]
        )
    if include_anthropic:
        allowed_returned_models["anthropic"] = set(
            args.allowed_anthropic_returned_model or ["claude-sonnet-5"]
        )
    if include_openrouter:
        allowed_returned_models["openrouter"] = set(
            args.allowed_openrouter_returned_model or [args.openrouter_model]
        )
    provider_models = {}
    provider_rpm = {}
    if include_openai:
        provider_models["openai"] = "gpt-5.6-sol"
        provider_rpm["openai"] = 50.0
    if include_anthropic:
        provider_models["anthropic"] = "claude-sonnet-5"
        provider_rpm["anthropic"] = 50.0
    if include_openrouter:
        provider_models["openrouter"] = str(args.openrouter_model)
        provider_rpm["openrouter"] = float(
            args.expected_openrouter_requests_per_minute
        )
    provider_data = {}
    for provider, model in provider_models.items():
        rows = _load(paths[provider])
        test_index, validation_index, audit = _validate_provider(
            rows,
            provider=provider,
            requested_model=model,
            evaluation_mode=args.evaluation_mode,
            contexts=contexts,
            api_replicates=int(args.expected_api_replicates),
            folds=int(args.expected_folds),
            test_per_fold=int(args.expected_test_per_fold),
            validation_per_fold=validation_per_fold,
            expected_feature_set=expected_feature_set,
            expected_budget_profile=expected_budget_profile,
            allowed_returned_models=allowed_returned_models[provider],
            expected_requests_per_minute=provider_rpm[provider],
            max_terminal_invalid_rate=float(args.max_terminal_invalid_rate),
            require_single_openrouter_route=(
                not args.allow_mixed_openrouter_routes
            ),
            expected_openrouter_provider_preferences=(
                expected_openrouter_provider_preferences
                if provider == "openrouter"
                else None
            ),
        )
        journal_events = _load_journal(journal_paths[provider])
        journal_audit = _validate_journal(
            journal_events,
            provider=provider,
            requested_model=model,
            evaluation_mode=args.evaluation_mode,
            contexts=contexts,
            api_replicates=int(args.expected_api_replicates),
            test_index=test_index,
            validation_index=validation_index,
            expected_run_id=str(audit["run_id"]),
            expected_feature_set=expected_feature_set,
            expected_budget_profile=expected_budget_profile,
            expected_folds=int(args.expected_folds),
            expected_test_per_fold=int(args.expected_test_per_fold),
            expected_validation_per_fold=validation_per_fold,
            expected_requests_per_minute=provider_rpm[provider],
            expected_openrouter_provider_preferences=(
                expected_openrouter_provider_preferences
                if provider == "openrouter"
                else None
            ),
        )
        provider_data[provider] = {
            "test": test_index,
            "validation": validation_index,
            "audit": audit,
            "journal_audit": journal_audit,
        }

    provider_names = list(provider_data)
    for left_name, right_name in combinations(provider_names, 2):
        for stage in ("test", "validation"):
            left = provider_data[left_name][stage]
            right = provider_data[right_name][stage]
            if set(left) != set(right):
                raise RuntimeError(
                    f"Provider {stage} decision sets differ for "
                    f"{left_name}/{right_name}: "
                    f"{left_name}-only={list(set(left)-set(right))[:3]}, "
                    f"{right_name}-only={list(set(right)-set(left))[:3]}"
                )
            for decision_key in left:
                for field in (
                    "ground_truth",
                    "session_id",
                    "dataset_id",
                    "manifest_hash",
                    "cohort_content_hash",
                    "model_input_content_hash",
                    "database_extraction_fingerprint",
                    "system_prompt_hash",
                    "user_prompt_hash",
                ):
                    if left[decision_key].get(field) != right[decision_key].get(field):
                        raise RuntimeError(
                            "Cross-provider mismatch for "
                            f"providers={left_name}/{right_name}, stage={stage}, "
                            f"field={field}, key={decision_key}"
                        )

    comparisons = []
    for left_name, right_name in combinations(provider_names, 2):
        grouped: defaultdict[tuple, list[tuple[dict, dict]]] = defaultdict(list)
        for decision_key, left_row in provider_data[left_name]["test"].items():
            right_row = provider_data[right_name]["test"][decision_key]
            grouped[_condition_key(left_row, include_fold=False)].append(
                (left_row, right_row)
            )
        for condition_key, pairs in sorted(
            grouped.items(), key=lambda item: str(item[0])
        ):
            left_rows = [pair[0] for pair in pairs]
            right_rows = [pair[1] for pair in pairs]
            left_metrics = _metrics(left_rows)
            right_metrics = _metrics(right_rows)
            truth = [int(row["ground_truth"]) for row in left_rows]
            left_scored = [
                int(row["prediction"])
                if int(row["prediction"]) in {0, 1}
                else 1 - target
                for row, target in zip(left_rows, truth)
            ]
            right_scored = [
                int(row["prediction"])
                if int(row["prediction"]) in {0, 1}
                else 1 - target
                for row, target in zip(right_rows, truth)
            ]
            comparisons.append(
                {
                    "left_provider": left_name,
                    "right_provider": right_name,
                    "llm_context_mode": condition_key[0],
                    "api_replicate_index": condition_key[1],
                    "feature_set": condition_key[2],
                    "sample_unit": condition_key[3],
                    "window_seconds": condition_key[4],
                    "paired_sample_hash": hashlib.sha256(
                        json.dumps(
                            sorted(
                                (int(row["fold_index"]), int(row["packet_id"]))
                                for row in left_rows
                            ),
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest(),
                    "left_metrics": left_metrics,
                    "right_metrics": right_metrics,
                    "delta_accuracy_left_minus_right": (
                        left_metrics["accuracy"] - right_metrics["accuracy"]
                    ),
                    "delta_f1_left_minus_right": (
                        left_metrics["f1_positive"]
                        - right_metrics["f1_positive"]
                    ),
                    "left_only_correct": int(
                        sum(
                            left_prediction == target
                            and right_prediction != target
                            for target, left_prediction, right_prediction in zip(
                                truth, left_scored, right_scored
                            )
                        )
                    ),
                    "right_only_correct": int(
                        sum(
                            right_prediction == target
                            and left_prediction != target
                            for target, left_prediction, right_prediction in zip(
                                truth, left_scored, right_scored
                            )
                        )
                    ),
                }
            )

    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite provider audit: {output}")
    payload = {
        "schema_version": 3,
        "scope": (
            "descriptive same-input routed/provider pipeline comparison among "
            f"{', '.join(provider_names)}; not intrinsic model superiority"
        ),
        "terminal_invalid_policy": "retain and score as wrong",
        "repeated_call_scope": (
            "API replicates reuse identical records/prompts and may be temporally "
            "or provider-cache correlated; they do not increase data support"
        ),
        "artifacts": {
            provider: {
                "path": str(path),
                "sha256": _sha256(path),
                "journal_path": str(journal_paths[provider]),
                "journal_sha256": _sha256(journal_paths[provider]),
            }
            for provider, path in paths.items()
        },
        "expected": {
            "contexts": sorted(contexts),
            "api_replicates": int(args.expected_api_replicates),
            "folds": int(args.expected_folds),
            "test_per_fold": int(args.expected_test_per_fold),
            "validation_per_fold": int(validation_per_fold),
            "feature_set": expected_feature_set,
            "budget_profile": expected_budget_profile,
            "maximum_terminal_invalid_rate": float(args.max_terminal_invalid_rate),
        },
        "provider_audits": {
            provider: values["audit"] for provider, values in provider_data.items()
        },
        "journal_audits": {
            provider: values["journal_audit"]
            for provider, values in provider_data.items()
        },
        "comparisons": comparisons,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
