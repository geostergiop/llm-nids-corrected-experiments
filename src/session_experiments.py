#!/usr/bin/env python3
"""Session-based major-version experiment suite."""

from __future__ import annotations

import json
import hashlib
import importlib.metadata
import math
import os
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate

from configs.config import (
    LLM_CONFIG,
    ML_CONFIG,
    RESULTS_DIR,
    SESSION_CONFIG,
    SESSION_SPLIT_CONFIG,
)
from src.classical_ml_v2 import (
    BOOSTER_ALGORITHMS,
    SHORT_NAMES,
    ensure_algorithms_available,
    get_algorithm,
)
from src.llm_experiments import LLMClient, ProviderExecutionInterruption
from src.session_dataset import SessionDatasetSpec, load_or_create_session_manifest
from src.session_finetune import create_openai_finetune_job, export_finetune_corpus
from src.session_prompts import build_system_prompt, build_user_prompt
from src.session_support import require_source_balanced_support
from src.database import get_db
from src.session_splits import (
    CAPTURE_DISJOINT_5FOLD,
    SOURCE_BALANCED_5FOLD,
    SESSION_SPLIT_MODES,
    WITHIN_CAPTURE_TEMPORAL,
    SessionSplitFeasibilityError,
    materialize_session_splits,
)


@dataclass(frozen=True)
class SessionLLMRunConfig:
    budget_profile: str
    result_label: str
    feature_sets: list[str] | None
    sample_units: list[str] | None
    behavior_window_seconds: list[float] | None
    repeat_indices: list[int] | None
    repeat_limit: int | None
    balanced_samples_per_repeat: int
    deployment_validation_samples_per_repeat: int
    deployment_test_samples_per_repeat: int
    max_calls: int | None
    family_stratified_balanced: bool
    api_replicates: int
    run_id: str
    memory_family_mode: str
    openai_api_path: str
    provider_model: str
    packet_prefix_budgets: list[int] | None = None
    packet_prefix_observation_policy: str | None = None
    balanced_parent_samples_per_repeat: int | None = None


def _json_scalar(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if pd.isna(value):
        return None
    return value


def _packet_prefix_metadata(row: dict) -> dict:
    """Return explicit bounded-observation provenance for one sample row."""
    if str(row.get("sample_unit", "")) != "packet_prefix":
        return {
            "study": "corrected_phase7",
            "prefix_packets": None,
            "prefix_observation_policy": None,
            "observed_packet_count": None,
            "source_session_packet_count": None,
            "extracted_record_ended_before_budget": None,
            "prefix_content_hash": None,
        }
    return {
        "study": "corrected_4e_bounded_packet_observation",
        "prefix_packets": int(row["prefix_packets"]),
        "prefix_observation_policy": str(row["prefix_observation_policy"]),
        "observed_packet_count": int(row["observed_packet_count"]),
        "source_session_packet_count": int(row["source_session_packet_count"]),
        "extracted_record_ended_before_budget": bool(
            row["extracted_record_ended_before_budget"]
        ),
        "prefix_content_hash": str(row["prefix_content_hash"]),
    }


def _pipeline_phase_metadata(sample_unit: str) -> dict:
    """Distinguish the isolated Phase-8 protocol from its shared Phase-7 engine."""
    if str(sample_unit) == "packet_prefix":
        return {"phase": 8, "pipeline_phase": 8, "engine_phase": 7}
    return {"phase": 7, "pipeline_phase": 7, "engine_phase": 7}


def _condition_execution_metadata(
    order: list[int] | None, position: int | None
) -> dict:
    return {
        "prefix_execution_order": (
            None if order is None else [int(value) for value in order]
        ),
        "prefix_execution_position": (
            None if position is None else int(position)
        ),
    }


def _decision_execution_metadata(row: dict) -> dict:
    return {
        "decision_order_index": _json_scalar(row.get("decision_order_index")),
        "decision_order_sha256": row.get("decision_order_sha256"),
    }


def _llm_response_accounting(response: dict) -> dict:
    """Return retry-inclusive provider accounting fields for result artifacts."""
    return {
        "final_attempt_tokens": int(response.get("final_attempt_tokens", 0) or 0),
        "final_attempt_latency_ms": float(
            response.get("final_attempt_latency_ms", 0.0) or 0.0
        ),
        "decision_known_input_tokens": int(
            response.get("decision_known_input_tokens", 0) or 0
        ),
        "decision_known_output_tokens": int(
            response.get("decision_known_output_tokens", 0) or 0
        ),
        "decision_known_total_tokens": int(
            response.get("decision_known_total_tokens", 0) or 0
        ),
        "decision_total_token_usage_complete": bool(
            response.get("decision_total_token_usage_complete", False)
        ),
        "decision_input_output_token_split_complete": bool(
            response.get("decision_input_output_token_split_complete", False)
        ),
        "decision_total_request_latency_ms": float(
            response.get("decision_total_request_latency_ms", 0.0) or 0.0
        ),
        "decision_total_throttle_wait_seconds": float(
            response.get("decision_total_throttle_wait_seconds", 0.0) or 0.0
        ),
        "decision_total_retry_backoff_seconds": float(
            response.get("decision_total_retry_backoff_seconds", 0.0) or 0.0
        ),
        "decision_total_wall_latency_ms": float(
            response.get("decision_total_wall_latency_ms", 0.0) or 0.0
        ),
        "decision_wall_latency_scope": response.get(
            "decision_wall_latency_scope"
        ),
    }


def _openrouter_response_provenance(response: dict) -> dict:
    """Preserve routed-provider, response, usage, and reasoning provenance."""
    return {
        "provider_reasoning": response.get("provider_reasoning"),
        "provider_reasoning_details": response.get("provider_reasoning_details"),
        "provider_refusal": response.get("provider_refusal"),
        "openrouter_routed_provider": response.get("openrouter_routed_provider"),
        "openrouter_native_finish_reason": response.get(
            "openrouter_native_finish_reason"
        ),
        "openrouter_metadata": response.get("openrouter_metadata"),
        "openrouter_usage": response.get("openrouter_usage"),
        "provider_response_envelope": response.get("provider_response_envelope"),
        "requested_openrouter_reasoning": response.get(
            "requested_openrouter_reasoning"
        ),
        "requested_openrouter_provider_preferences": response.get(
            "requested_openrouter_provider_preferences"
        ),
        "requested_openrouter_base_url": response.get(
            "requested_openrouter_base_url"
        ),
        "requested_openrouter_router_metadata": response.get(
            "requested_openrouter_router_metadata"
        ),
        "requested_openrouter_response_cache": response.get(
            "requested_openrouter_response_cache"
        ),
    }


def _manifest_extraction_fingerprint(manifest: dict) -> str:
    """Return the frozen DB-extraction identity embedded in a v3 manifest."""
    fingerprint = str(
        (((manifest.get("eligibility") or {}).get("database_extraction") or {}).get(
            "fingerprint"
        ))
        or ""
    ).strip()
    if not fingerprint:
        raise RuntimeError(
            "Corrected Session results require a manifest-bound database extraction "
            "fingerprint; rebuild the v3 manifest from the corrected database"
        )
    return fingerprint


def _parse_csv_choice(value: str | None, *, allowed: set[str], field_name: str) -> list[str] | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized or normalized == "all":
        return None
    items = [item.strip().lower() for item in normalized.split(",") if item.strip()]
    invalid = sorted(set(items) - allowed)
    if invalid:
        raise ValueError(f"Unknown {field_name} values: {invalid}; allowed={sorted(allowed)}")
    return items


def _parse_window_seconds(value: str | None) -> list[float] | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized or normalized == "all":
        return None
    windows: list[float] = []
    for item in normalized.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            window = float(item)
        except ValueError as exc:
            raise ValueError(f"Invalid --session-window-seconds value {item!r}") from exc
        if window <= 0:
            raise ValueError("--session-window-seconds values must be positive")
        windows.append(window)
    return windows or None


def _parse_prefix_packets(value: str | None) -> list[int] | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized or normalized == "all":
        return None
    budgets: list[int] = []
    for item in normalized.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            budget = int(item)
        except ValueError as exc:
            raise ValueError(
                f"Invalid --session-prefix-packets value {item!r}"
            ) from exc
        if budget <= 0:
            raise ValueError("--session-prefix-packets values must be positive")
        budgets.append(budget)
    return sorted(set(budgets)) or None


def _positive_optional_int(value: int | None, field_name: str) -> int | None:
    if value is None:
        return None
    if int(value) <= 0:
        raise ValueError(f"{field_name} must be positive when supplied")
    return int(value)


def _parse_repeat_indices(value: str | None) -> list[int] | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized or normalized == "all":
        return None
    indices: list[int] = []
    for item in normalized.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            index = int(item)
        except ValueError as exc:
            raise ValueError(f"Invalid --session-repeat-indices value {item!r}") from exc
        if index < 0:
            raise ValueError("--session-repeat-indices values must be non-negative")
        indices.append(index)
    if not indices:
        return None
    return sorted(set(indices))


def _resolve_llm_run_config(
    *,
    budget_profile: str,
    feature_set: str | None,
    sample_unit: str | None,
    window_seconds: str | None,
    prefix_packets: str | None,
    prefix_observation_policy: str | None,
    repeat_indices: str | None,
    repeat_limit: int | None,
    samples_per_repeat: int | None,
    validation_samples_per_repeat: int | None,
    test_samples_per_repeat: int | None,
    max_calls: int | None,
    api_replicates: int | None,
    run_id: str | None,
    memory_family_mode: str,
    openai_api_path: str,
    provider: str = "openai",
    model_override: str | None = None,
) -> SessionLLMRunConfig:
    profiles = dict(SESSION_CONFIG.get("llm_budget_profiles", {"full": {}}))
    profile_key = str(budget_profile or "full").strip().lower()
    if profile_key not in profiles:
        raise ValueError(f"Unknown Session LLM budget profile={budget_profile!r}")
    profile = dict(profiles.get(profile_key) or {})
    exact_mercury_profiles = {
        "paper_mercury": {"api_replicates": 5, "max_calls": 10000},
        "paper_mercury_3rep": {"api_replicates": 3, "max_calls": 6000},
    }
    if profile_key in exact_mercury_profiles:
        exact_controls = exact_mercury_profiles[profile_key]
        forbidden_overrides = {
            "feature_set": feature_set,
            "sample_unit": sample_unit,
            "window_seconds": window_seconds,
            "prefix_packets": prefix_packets,
            "prefix_observation_policy": prefix_observation_policy,
            "repeat_indices": repeat_indices,
            "repeat_limit": repeat_limit,
            "samples_per_repeat": samples_per_repeat,
            "validation_samples_per_repeat": validation_samples_per_repeat,
            "test_samples_per_repeat": test_samples_per_repeat,
            "max_calls": max_calls,
        }
        supplied = sorted(
            field for field, value in forbidden_overrides.items() if value is not None
        )
        if supplied:
            raise ValueError(
                f"{profile_key} is an exact publication profile and does not accept "
                f"dimension/budget overrides: {supplied}"
            )
        required_api_replicates = int(exact_controls["api_replicates"])
        if (
            api_replicates is not None
            and int(api_replicates) != required_api_replicates
        ):
            raise ValueError(
                f"{profile_key} requires exactly {required_api_replicates} "
                "API replicates"
            )

    feature_sets = _parse_csv_choice(
        feature_set,
        allowed={"minimal", "mercury", "combined"},
        field_name="feature set",
    )
    if feature_sets is None and profile.get("feature_sets"):
        feature_sets = [str(item).strip().lower() for item in profile["feature_sets"]]

    sample_units = _parse_csv_choice(
        sample_unit,
        allowed={"session_sequence", "behavior_window", "packet_ablation", "packet_prefix"},
        field_name="sample unit",
    )
    if sample_units is None and profile.get("sample_units"):
        sample_units = [str(item).strip().lower() for item in profile["sample_units"]]

    windows = _parse_window_seconds(window_seconds)
    if windows is None and profile.get("behavior_window_seconds") is not None:
        windows = [float(item) for item in profile["behavior_window_seconds"]]

    prefix_budgets = _parse_prefix_packets(prefix_packets)
    if prefix_budgets is None and profile.get("packet_prefix_budgets") is not None:
        prefix_budgets = sorted(
            {int(item) for item in profile["packet_prefix_budgets"]}
        )
    resolved_prefix_policy = str(
        prefix_observation_policy
        or profile.get("packet_prefix_observation_policy")
        or "up_to_n_or_extracted_record_end"
    ).strip().lower()
    if resolved_prefix_policy not in {
        "first_n_packets",
        "up_to_n_or_extracted_record_end",
    }:
        raise ValueError(
            "--session-prefix-observation-policy must be first_n_packets or "
            "up_to_n_or_extracted_record_end"
        )

    cli_repeat_indices = _parse_repeat_indices(repeat_indices)
    cli_repeat_limit = _positive_optional_int(repeat_limit, "--session-repeat-limit")
    if cli_repeat_indices is not None and cli_repeat_limit is not None:
        raise ValueError("Use either --session-repeat-indices or --session-repeat-limit, not both")

    resolved_repeat_indices = cli_repeat_indices
    resolved_repeat_limit = cli_repeat_limit
    if (
        resolved_repeat_indices is None
        and resolved_repeat_limit is None
        and profile.get("repeat_indices") is not None
    ):
        resolved_repeat_indices = sorted({int(item) for item in profile["repeat_indices"]})
    if (
        resolved_repeat_indices is None
        and resolved_repeat_limit is None
        and profile.get("repeat_limit") is not None
    ):
        resolved_repeat_limit = int(profile["repeat_limit"])

    balanced_samples = _positive_optional_int(samples_per_repeat, "--session-llm-samples-per-repeat")
    if balanced_samples is None:
        balanced_samples = int(
            profile.get(
                "balanced_eval_samples_per_repeat",
                SESSION_CONFIG.get("llm_balanced_eval_samples_per_repeat", 80),
            )
        )
    balanced_parent_samples = profile.get("balanced_parent_samples_per_repeat")
    if balanced_parent_samples is not None:
        balanced_parent_samples = int(balanced_parent_samples)
        if balanced_parent_samples < int(balanced_samples):
            raise ValueError(
                "balanced_parent_samples_per_repeat must be at least the final "
                "balanced evaluation sample count"
            )

    deployment_val = _positive_optional_int(
        validation_samples_per_repeat,
        "--session-llm-validation-samples-per-repeat",
    )
    if deployment_val is None:
        deployment_val = int(
            profile.get(
                "deployment_validation_samples_per_repeat",
                SESSION_CONFIG.get("llm_deployment_validation_samples_per_repeat", 80),
            )
        )

    deployment_test = _positive_optional_int(
        test_samples_per_repeat,
        "--session-llm-test-samples-per-repeat",
    )
    if deployment_test is None:
        deployment_test = int(
            profile.get(
                "deployment_test_samples_per_repeat",
                SESSION_CONFIG.get("llm_deployment_test_samples_per_repeat", 160),
            )
        )

    resolved_max_calls = _positive_optional_int(max_calls, "--session-llm-max-calls")
    if resolved_max_calls is None and profile.get("max_calls_per_run") is not None:
        resolved_max_calls = int(profile["max_calls_per_run"])

    resolved_api_replicates = _positive_optional_int(
        api_replicates, "--session-llm-api-replicates"
    )
    if resolved_api_replicates is None:
        resolved_api_replicates = int(profile.get("api_replicates", 1))
    resolved_family_mode = str(memory_family_mode).strip().lower()
    if resolved_family_mode not in {"neutral", "verified"}:
        raise ValueError("--session-llm-memory-family-mode must be neutral or verified")
    resolved_api_path = str(openai_api_path).strip().lower()
    if resolved_api_path != "responses":
        raise ValueError("Corrected Phase 7 requires --session-openai-api-path responses")
    resolved_provider = str(provider).strip().lower()
    provider_model_keys = {
        "openai": "openai_model",
        "anthropic": "anthropic_model",
        "openrouter": "openrouter_model",
    }
    if resolved_provider not in provider_model_keys:
        raise ValueError(f"Unknown LLM provider={provider!r}")
    normalized_model_override = str(model_override or "").strip()
    if normalized_model_override and resolved_provider != "openrouter":
        raise ValueError(
            "--session-llm-model is only supported with --provider openrouter; "
            "OpenAI and Anthropic remain pinned by the corrected protocol"
        )
    resolved_provider_model = normalized_model_override or str(
        LLM_CONFIG[provider_model_keys[resolved_provider]]
    ).strip()
    if (
        not resolved_provider_model
        or len(resolved_provider_model) > 256
        or any(character.isspace() for character in resolved_provider_model)
    ):
        raise ValueError("The selected provider model ID is empty or malformed")
    resolved_run_id = str(run_id or "").strip()
    if not resolved_run_id:
        resolved_run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
    if not all(ch.isalnum() or ch in {"-", "_"} for ch in resolved_run_id):
        raise ValueError("--session-run-id may contain only letters, digits, '-' and '_'")

    result_label = profile_key
    has_cli_override = any(
        value is not None
        for value in [
            feature_set,
            sample_unit,
            window_seconds,
            prefix_packets,
            prefix_observation_policy,
            repeat_indices,
            repeat_limit,
            samples_per_repeat,
            validation_samples_per_repeat,
            test_samples_per_repeat,
            max_calls,
            (
                api_replicates
                if api_replicates is not None
                and int(api_replicates) != int(profile.get("api_replicates", 1))
                else None
            ),
            memory_family_mode if resolved_family_mode != "neutral" else None,
            openai_api_path if resolved_api_path != "responses" else None,
            normalized_model_override or None,
        ]
    )
    if has_cli_override:
        label_payload = {
            "profile": profile_key,
            "feature_sets": feature_sets,
            "sample_units": sample_units,
            "windows": windows,
            "packet_prefix_budgets": prefix_budgets,
            "packet_prefix_observation_policy": resolved_prefix_policy,
            "repeat_indices": resolved_repeat_indices,
            "repeat_limit": resolved_repeat_limit,
            "balanced_samples": balanced_samples,
            "balanced_parent_samples": balanced_parent_samples,
            "deployment_validation": deployment_val,
            "deployment_test": deployment_test,
            "max_calls": resolved_max_calls,
            "api_replicates": resolved_api_replicates,
            "memory_family_mode": resolved_family_mode,
            "openai_api_path": resolved_api_path,
            "provider": resolved_provider,
            "provider_model": resolved_provider_model,
        }
        label_hash = hashlib.sha256(
            json.dumps(label_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:10]
        result_label = f"{profile_key}_custom_{label_hash}"

    if profile_key in exact_mercury_profiles:
        exact_controls = exact_mercury_profiles[profile_key]
        exact_profile = {
            "feature_sets": ["mercury"],
            "sample_units": ["session_sequence"],
            "behavior_window_seconds": [],
            "repeat_indices": [0, 1, 2, 3, 4],
            "balanced_samples_per_repeat": 200,
            "deployment_validation_samples_per_repeat": 0,
            "deployment_test_samples_per_repeat": 0,
            "max_calls": int(exact_controls["max_calls"]),
            "api_replicates": int(exact_controls["api_replicates"]),
            "family_stratified_balanced": True,
            "memory_family_mode": "neutral",
            "result_label": profile_key,
        }
        observed_profile = {
            "feature_sets": feature_sets,
            "sample_units": sample_units,
            "behavior_window_seconds": windows,
            "repeat_indices": resolved_repeat_indices,
            "balanced_samples_per_repeat": int(balanced_samples),
            "deployment_validation_samples_per_repeat": int(deployment_val),
            "deployment_test_samples_per_repeat": int(deployment_test),
            "max_calls": resolved_max_calls,
            "api_replicates": int(resolved_api_replicates),
            "family_stratified_balanced": bool(
                profile.get("family_stratified_balanced", False)
            ),
            "memory_family_mode": resolved_family_mode,
            "result_label": result_label,
        }
        if observed_profile != exact_profile:
            raise ValueError(
                f"{profile_key} profile definition drifted from the exact balanced "
                f"publication matrix: observed={observed_profile}"
            )

    return SessionLLMRunConfig(
        budget_profile=profile_key,
        result_label=result_label,
        feature_sets=feature_sets,
        sample_units=sample_units,
        behavior_window_seconds=windows,
        packet_prefix_budgets=prefix_budgets,
        packet_prefix_observation_policy=resolved_prefix_policy,
        repeat_indices=resolved_repeat_indices,
        repeat_limit=resolved_repeat_limit,
        balanced_samples_per_repeat=int(balanced_samples),
        balanced_parent_samples_per_repeat=(
            None
            if balanced_parent_samples is None
            else int(balanced_parent_samples)
        ),
        deployment_validation_samples_per_repeat=int(deployment_val),
        deployment_test_samples_per_repeat=int(deployment_test),
        max_calls=resolved_max_calls,
        family_stratified_balanced=bool(profile.get("family_stratified_balanced", False)),
        api_replicates=int(resolved_api_replicates),
        run_id=resolved_run_id,
        memory_family_mode=resolved_family_mode,
        openai_api_path=resolved_api_path,
        provider_model=resolved_provider_model,
    )


def _filter_llm_specs(specs: list[SessionDatasetSpec], config: SessionLLMRunConfig) -> list[SessionDatasetSpec]:
    filtered: list[SessionDatasetSpec] = []
    for spec in specs:
        if config.feature_sets is not None and spec.feature_set not in config.feature_sets:
            continue
        if config.sample_units is not None and spec.sample_unit not in config.sample_units:
            continue
        if (
            spec.sample_unit == "behavior_window"
            and config.behavior_window_seconds is not None
            and not any(math.isclose(float(spec.window_seconds or 0.0), target) for target in config.behavior_window_seconds)
        ):
            continue
        if (
            spec.sample_unit == "packet_prefix"
            and config.packet_prefix_budgets is not None
            and int(spec.prefix_packets or 0) not in config.packet_prefix_budgets
        ):
            continue
        if (
            spec.sample_unit == "packet_prefix"
            and spec.prefix_observation_policy
            != config.packet_prefix_observation_policy
        ):
            continue
        filtered.append(spec)
    if not filtered:
        raise ValueError("Session LLM filters selected zero experiment specs")
    return filtered


def _require_paper_mercury_protocol(
    config: SessionLLMRunConfig,
    *,
    evaluation_mode: str,
    split_mode: str,
    include_censored: bool,
    allow_capped_sensitivity: bool,
    context_modes: list[str],
    run_llm: bool,
    run_local: bool = False,
    prepare_finetune: bool = False,
    finetuned_model: str | None = None,
) -> None:
    """Reject any execution-scope drift from the exact Mercury companion."""
    if config.budget_profile not in {"paper_mercury", "paper_mercury_3rep"}:
        return
    profile_key = config.budget_profile
    if profile_key == "paper_mercury_3rep" and (
        not run_llm or run_local or prepare_finetune or finetuned_model
    ):
        raise ValueError(
            "paper_mercury_3rep requires LLM-only execution; use "
            "--session-mode llm"
        )
    if evaluation_mode != "balanced" or split_mode != SOURCE_BALANCED_5FOLD:
        raise ValueError(
            f"{profile_key} is a balanced source_balanced_5fold companion "
            "study; deployment mode is not part of this profile"
        )
    if include_censored or allow_capped_sensitivity:
        raise ValueError(
            f"{profile_key} requires the uncapped, uncensored primary corpus"
        )
    if run_llm and context_modes != ["blind", "memory"]:
        raise ValueError(
            f"{profile_key} requires --session-llm-context both"
        )


def _protocol_fold_count(split_mode: str) -> int:
    if split_mode in {SOURCE_BALANCED_5FOLD, CAPTURE_DISJOINT_5FOLD}:
        return 5
    if split_mode == WITHIN_CAPTURE_TEMPORAL:
        return 1
    raise ValueError(f"Unknown session split mode={split_mode!r}")


def _allowed_repeat_indices(
    config: SessionLLMRunConfig,
    split_mode: str,
) -> set[int] | None:
    if config.repeat_indices is not None:
        available = set(range(_protocol_fold_count(split_mode)))
        selected = set(config.repeat_indices) & available
        if not selected:
            raise ValueError(
                f"Requested fold indices {config.repeat_indices} do not exist for {split_mode}"
            )
        return selected
    if config.repeat_limit is None:
        return None
    limit = min(int(config.repeat_limit), _protocol_fold_count(split_mode))
    return set(range(limit))


def _llm_result_suffix(evaluation_mode: str, config: SessionLLMRunConfig) -> str:
    if config.result_label == "full":
        return str(evaluation_mode)
    return f"{evaluation_mode}_{config.result_label}"


def _requires_write_ahead_wire_journal(budget_profile: str) -> bool:
    """Return whether every paid wire attempt must be durably bracketed.

    The three-replicate Mercury amendment has not yet been executed, so it can
    adopt the same fail-closed crash recovery contract as corrected Phase 8.
    The completed historical five-replicate Mercury protocol remains unchanged.
    """
    return str(budget_profile).strip().lower() in {
        "corrected_4e",
        "paper_mercury_3rep",
    }


def _prepare_matrix(df: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = df[feature_cols].values.astype(float)
    y = df["is_malicious"].values.astype(int)
    return X, y


def _as_feature_frame(array: np.ndarray, feature_cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(array, columns=feature_cols)


def _metric_stats(values: list[float], *, bounded: bool = False) -> tuple[float, float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return mean, 0.0, mean, mean
    std = float(np.std(arr, ddof=1))
    ci95 = 1.96 * std / math.sqrt(len(arr))
    low = mean - ci95
    high = mean + ci95
    if bounded:
        low = max(low, 0.0)
        high = min(high, 1.0)
    return mean, std, low, high


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision_0": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_0": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_0": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "test_support_0": int(tn + fp),
        "test_support_1": int(tp + fn),
    }
    metrics["specificity"] = metrics["recall_0"]
    metrics["balanced_accuracy"] = float(
        (metrics["recall_0"] + metrics["recall_1"]) / 2.0
    )
    metrics["predicted_positive_rate"] = float(
        np.mean(np.asarray(y_pred, dtype=int) == 1)
    )
    if scores is None:
        metrics["pr_auc"] = None
        metrics["roc_auc"] = None
        metrics["ranking_metric_status"] = "scores_not_available"
    elif len(np.unique(y_true)) != 2:
        metrics["pr_auc"] = None
        metrics["roc_auc"] = None
        metrics["ranking_metric_status"] = "single_class_test_partition"
    else:
        scores = np.asarray(scores, dtype=float)
        if len(scores) != len(y_true) or not np.isfinite(scores).all():
            metrics["pr_auc"] = None
            metrics["roc_auc"] = None
            metrics["ranking_metric_status"] = "invalid_or_incomplete_scores"
        else:
            metrics["pr_auc"] = float(average_precision_score(y_true, scores))
            metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
            metrics["ranking_metric_status"] = "ok"
    return metrics


def _positive_scores_from_model(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if np.ndim(proba) == 2 and proba.shape[1] >= 2:
            return np.asarray(proba[:, 1], dtype=float)
        return np.asarray(proba, dtype=float).reshape(-1)
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X), dtype=float).reshape(-1)
        return 1.0 / (1.0 + np.exp(-raw))
    preds = np.asarray(model.predict(X), dtype=float).reshape(-1)
    return preds


def _threshold_metric_value(y_true: np.ndarray, scores: np.ndarray, threshold: float, metric: str) -> tuple[float, dict]:
    y_pred = (scores >= float(threshold)).astype(int)
    metrics = _compute_binary_metrics(y_true, y_pred)
    metric_key = str(metric).strip().lower()
    if metric_key == "f1":
        score = float(metrics["f1_1"])
    elif metric_key == "balanced_accuracy":
        score = float((metrics["recall_0"] + metrics["recall_1"]) / 2.0)
    elif metric_key == "youden_j":
        score = float(metrics["recall_1"] + metrics["recall_0"] - 1.0)
    else:
        raise ValueError(f"Unknown deployment_threshold_metric={metric!r}")
    metrics["threshold_metric_score"] = score
    return score, metrics


def _select_threshold_from_validation(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    if len(np.unique(y_true)) != 2:
        raise ValueError("Deployment threshold selection requires both validation classes")
    strategy = str(
        SESSION_CONFIG.get("deployment_threshold_strategy", "max_recall_at_fpr")
    ).strip().lower()
    metric = str(SESSION_CONFIG.get("deployment_threshold_metric", "f1"))
    max_fpr = float(SESSION_CONFIG.get("deployment_max_validation_fpr", 0.05))
    grid_size = int(SESSION_CONFIG.get("deployment_threshold_grid_size", 101))
    clipped = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    unique_scores = np.unique(clipped)
    if len(unique_scores) <= grid_size:
        candidates = np.unique(
            np.concatenate(([0.0, 0.5, 1.0, np.nextafter(1.0, 2.0)], unique_scores))
        )
    else:
        quantiles = np.linspace(0.0, 1.0, grid_size)
        candidates = np.unique(
            np.concatenate(
                ([0.0, 0.5, 1.0, np.nextafter(1.0, 2.0)], np.quantile(clipped, quantiles))
            )
        )

    best_threshold = 0.5
    best_key: tuple[float, ...] | None = None
    best_metrics: dict | None = None
    for threshold in candidates:
        metric_score, metrics = _threshold_metric_value(y_true, clipped, float(threshold), metric)
        fpr = 1.0 - float(metrics["recall_0"])
        if strategy == "max_recall_at_fpr":
            if fpr > max_fpr + 1e-12:
                continue
            metric_score = float(metrics["recall_1"])
            tie_key = (
                metric_score,
                float(metrics["precision_1"]),
                float(metrics["f1_1"]),
                -fpr,
                float(threshold),
            )
        elif strategy == "metric":
            tie_key = (metric_score, -fpr, float(metrics["precision_1"]), float(threshold))
        else:
            raise ValueError(f"Unknown deployment_threshold_strategy={strategy!r}")
        if best_key is None or tie_key > best_key:
            best_key = tie_key
            best_threshold = float(threshold)
            best_metrics = metrics

    if best_metrics is None:
        raise RuntimeError(
            f"No validation threshold satisfies max FPR={max_fpr:.4f}; this indicates "
            "a threshold-candidate construction bug"
        )
    best_metrics["selected_threshold"] = float(best_threshold)
    best_metrics["threshold_metric"] = (
        "validation_recall_at_fpr_constraint" if strategy == "max_recall_at_fpr" else metric
    )
    best_metrics["threshold_strategy"] = strategy
    best_metrics["validation_max_fpr_constraint"] = max_fpr
    best_metrics["threshold_metric_score"] = float(best_key[0])
    best_metrics["validation_fpr"] = 1.0 - float(best_metrics["recall_0"])
    return float(best_threshold), best_metrics


def _fit_booster_with_validation(
    algo_name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[int, dict]:
    early_rounds = int(ML_CONFIG.get("early_stopping_rounds", 30))
    if algo_name == "XGBClassifier":
        model = get_algorithm(algo_name, early_stopping_rounds=early_rounds)
        _fit_model_with_safe_n_jobs(
            model,
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        best_iteration = getattr(model, "best_iteration", None)
        best_n_estimators = int(best_iteration) + 1 if best_iteration is not None else int(model.get_params()["n_estimators"])
        return max(best_n_estimators, 1), {
            "validation_only_early_stopping": True,
            "best_iteration": None if best_iteration is None else int(best_iteration),
        }
    if algo_name == "LGBMClassifier":
        from lightgbm import early_stopping

        model = get_algorithm(algo_name)
        _fit_model_with_safe_n_jobs(
            model,
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="binary_logloss",
            callbacks=[early_stopping(early_rounds, verbose=False)],
        )
        best_iteration = getattr(model, "best_iteration_", None) or getattr(model, "n_estimators_", None)
        if best_iteration is None:
            best_iteration = model.get_params()["n_estimators"]
        return max(int(best_iteration), 1), {
            "validation_only_early_stopping": True,
            "best_iteration": int(best_iteration),
        }
    raise ValueError(f"Unexpected booster algorithm: {algo_name}")


def _fit_model_with_safe_n_jobs(model, X, y, **fit_kwargs):
    try:
        model.fit(X, y, **fit_kwargs)
        return model
    except PermissionError:
        params = model.get_params(deep=False) if hasattr(model, "get_params") else {}
        n_jobs = params.get("n_jobs")
        if n_jobs in (None, 1):
            raise
        model.set_params(n_jobs=1)
        model.fit(X, y, **fit_kwargs)
        return model


def _train_and_evaluate_repeat(
    algo_name: str,
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    evaluation_mode: str,
) -> dict:
    X_train, y_train = _prepare_matrix(train_df, feature_cols)
    X_val, y_val = _prepare_matrix(validation_df, feature_cols)
    X_test, y_test = _prepare_matrix(test_df, feature_cols)
    mode = str(evaluation_mode).strip().lower()

    early_info = {
        "validation_only_early_stopping": False,
        "best_iteration": None,
        "best_n_estimators": None,
        "selected_threshold": 0.5,
        "threshold_metric": None,
        "validation_metric_score": None,
        "validation_precision_1": None,
        "validation_recall_1": None,
        "validation_f1_1": None,
        "validation_fpr": None,
        "threshold_strategy": None,
        "validation_max_fpr_constraint": None,
    }

    train_start = time.time()
    if algo_name in BOOSTER_ALGORITHMS:
        validation_scaler = StandardScaler()
        X_train_s = _as_feature_frame(validation_scaler.fit_transform(X_train), feature_cols)
        X_val_s = _as_feature_frame(validation_scaler.transform(X_val), feature_cols)
        best_n_estimators, early_info = _fit_booster_with_validation(
            algo_name, X_train_s, y_train, X_val_s, y_val
        )
        early_info["best_n_estimators"] = int(best_n_estimators)
        if mode == "balanced":
            train_val_df = pd.concat([train_df, validation_df], ignore_index=True)
            X_train_val, y_train_val = _prepare_matrix(train_val_df, feature_cols)
            final_scaler = StandardScaler()
            X_train_val_s = _as_feature_frame(final_scaler.fit_transform(X_train_val), feature_cols)
            X_test_s = _as_feature_frame(final_scaler.transform(X_test), feature_cols)
            model = get_algorithm(algo_name, n_estimators=best_n_estimators)
            _fit_model_with_safe_n_jobs(model, X_train_val_s, y_train_val)
            train_time = time.time() - train_start
            predict_start = time.time()
            test_scores = _positive_scores_from_model(model, X_test_s)
            y_pred = (test_scores >= 0.5).astype(int)
            predict_time = time.time() - predict_start
        elif mode == "deployment":
            model = get_algorithm(algo_name, n_estimators=best_n_estimators)
            _fit_model_with_safe_n_jobs(model, X_train_s, y_train)
            val_scores = _positive_scores_from_model(model, X_val_s)
            threshold, threshold_metrics = _select_threshold_from_validation(y_val, val_scores)
            X_test_s = _as_feature_frame(validation_scaler.transform(X_test), feature_cols)
            train_time = time.time() - train_start
            predict_start = time.time()
            test_scores = _positive_scores_from_model(model, X_test_s)
            y_pred = (test_scores >= threshold).astype(int)
            predict_time = time.time() - predict_start
            early_info.update(
                {
                    "selected_threshold": float(threshold),
                    "threshold_metric": str(threshold_metrics["threshold_metric"]),
                    "validation_metric_score": float(threshold_metrics["threshold_metric_score"]),
                    "validation_precision_1": float(threshold_metrics["precision_1"]),
                    "validation_recall_1": float(threshold_metrics["recall_1"]),
                    "validation_f1_1": float(threshold_metrics["f1_1"]),
                    "validation_fpr": float(threshold_metrics["validation_fpr"]),
                    "threshold_strategy": threshold_metrics["threshold_strategy"],
                    "validation_max_fpr_constraint": float(
                        threshold_metrics["validation_max_fpr_constraint"]
                    ),
                }
            )
        else:
            raise ValueError(f"Unknown Session evaluation_mode={evaluation_mode!r}")
    else:
        base_scaler = StandardScaler()
        X_train_s = _as_feature_frame(base_scaler.fit_transform(X_train), feature_cols)
        X_val_s = _as_feature_frame(base_scaler.transform(X_val), feature_cols)
        X_test_s = _as_feature_frame(base_scaler.transform(X_test), feature_cols)
        model = get_algorithm(algo_name)
        if model is None:
            raise ValueError(f"Unknown algorithm: {algo_name}")
        if mode == "balanced":
            train_val_df = pd.concat([train_df, validation_df], ignore_index=True)
            X_train_val, y_train_val = _prepare_matrix(train_val_df, feature_cols)
            final_scaler = StandardScaler()
            X_train_val_s = _as_feature_frame(final_scaler.fit_transform(X_train_val), feature_cols)
            X_test_s = _as_feature_frame(final_scaler.transform(X_test), feature_cols)
            _fit_model_with_safe_n_jobs(model, X_train_val_s, y_train_val)
            train_time = time.time() - train_start
            predict_start = time.time()
            test_scores = _positive_scores_from_model(model, X_test_s)
            y_pred = (test_scores >= 0.5).astype(int)
            predict_time = time.time() - predict_start
        elif mode == "deployment":
            _fit_model_with_safe_n_jobs(model, X_train_s, y_train)
            val_scores = _positive_scores_from_model(model, X_val_s)
            threshold, threshold_metrics = _select_threshold_from_validation(y_val, val_scores)
            train_time = time.time() - train_start
            predict_start = time.time()
            test_scores = _positive_scores_from_model(model, X_test_s)
            y_pred = (test_scores >= threshold).astype(int)
            predict_time = time.time() - predict_start
            early_info.update(
                {
                    "selected_threshold": float(threshold),
                    "threshold_metric": str(threshold_metrics["threshold_metric"]),
                    "validation_metric_score": float(threshold_metrics["threshold_metric_score"]),
                    "validation_precision_1": float(threshold_metrics["precision_1"]),
                    "validation_recall_1": float(threshold_metrics["recall_1"]),
                    "validation_f1_1": float(threshold_metrics["f1_1"]),
                    "validation_fpr": float(threshold_metrics["validation_fpr"]),
                    "threshold_strategy": threshold_metrics["threshold_strategy"],
                    "validation_max_fpr_constraint": float(
                        threshold_metrics["validation_max_fpr_constraint"]
                    ),
                }
            )
        else:
            raise ValueError(f"Unknown Session evaluation_mode={evaluation_mode!r}")
    metrics = _compute_binary_metrics(y_test, y_pred, test_scores)
    metrics.update(
        {
            "train_time_s": float(train_time),
            "predict_time_s": float(predict_time),
            "samples_per_second": float(len(y_test) / max(predict_time, 1e-9)),
            "n_test_samples": int(len(y_test)),
            **early_info,
        }
    )
    metrics["_sample_predictions"] = [
        {
            "packet_id": int(getattr(row, "packet_id", sample_index)),
            "session_id": int(getattr(row, "session_id", sample_index)),
            "dataset_id": int(getattr(row, "dataset_id", -1)),
            "ground_truth": int(truth),
            "prediction": int(prediction),
            "positive_score": float(score),
            **_packet_prefix_metadata(row._asdict()),
        }
        for sample_index, (row, truth, prediction, score) in enumerate(zip(
            test_df.itertuples(index=False), y_test, y_pred, test_scores
        ))
    ]
    metrics["_validation_predictions"] = []
    if mode == "deployment":
        metrics["_validation_predictions"] = [
            {
                "packet_id": int(getattr(row, "packet_id", sample_index)),
                "session_id": int(getattr(row, "session_id", sample_index)),
                "dataset_id": int(getattr(row, "dataset_id", -1)),
                "ground_truth": int(truth),
                "prediction": int(float(score) >= float(threshold)),
                "positive_score": float(score),
            }
            for sample_index, (row, truth, score) in enumerate(
                zip(validation_df.itertuples(index=False), y_val, val_scores)
            )
        ]
    return metrics


LOCAL_NUMERIC_FIELDS = [
    "accuracy",
    "balanced_accuracy",
    "specificity",
    "predicted_positive_rate",
    "tp",
    "fp",
    "fn",
    "tn",
    "precision_0",
    "precision_1",
    "recall_0",
    "recall_1",
    "f1_0",
    "f1_1",
    "pr_auc",
    "roc_auc",
    "train_time_s",
    "predict_time_s",
    "samples_per_second",
    "n_test_samples",
    "test_support_0",
    "test_support_1",
    "best_iteration",
    "best_n_estimators",
    "selected_threshold",
    "validation_metric_score",
    "validation_precision_1",
    "validation_recall_1",
    "validation_f1_1",
    "validation_fpr",
    "validation_max_fpr_constraint",
]


def _complete_numeric_values(rows: list[dict], field: str, expected_repeats: int) -> list[float] | None:
    """Return numeric values only when every repeat has a real value for field."""
    values: list[float] = []
    for row in rows:
        if field not in row:
            return None
        value = row[field]
        if value is None or pd.isna(value):
            return None
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            return None
    if len(values) != expected_repeats:
        return None
    return values


def _summarise_local_rows(rows: list[dict], expected_repeats: int) -> dict | None:
    if len(rows) != expected_repeats:
        return None
    first = rows[0]
    fold_specific = {
        "repeat_index",
        "fold_index",
        "outer_seed",
        "inner_seed",
        "seed",
        "held_out_malware_capture_id",
        "held_out_malware_family",
        "train_capture_ids",
        "validation_capture_ids",
        "test_capture_ids",
        "train_support",
        "validation_support",
        "test_support",
        "test_positive_rate",
        "ranking_metric_status",
    }
    summary = {
        key: value
        for key, value in first.items()
        if key not in ({"record_type"} | fold_specific) and key not in LOCAL_NUMERIC_FIELDS
    }
    summary["record_type"] = "summary"
    summary["n_repeats"] = int(expected_repeats)
    summary["held_out_malware_families"] = [
        row.get("held_out_malware_family") for row in rows
    ]
    summary["fold_test_support"] = [row.get("test_support") for row in rows]
    for field in LOCAL_NUMERIC_FIELDS:
        values = _complete_numeric_values(rows, field, expected_repeats)
        if values is None:
            continue
        bounded = field in {
            "accuracy", "balanced_accuracy", "specificity",
            "predicted_positive_rate", "precision_0", "precision_1",
            "recall_0", "recall_1", "f1_0", "f1_1",
        }
        mean, std, _, _ = _metric_stats(values, bounded=bounded)
        summary[field] = mean
        summary[f"{field}_std"] = std
        summary[f"{field}_median"] = float(np.median(values))
        summary[f"{field}_q1"] = float(np.quantile(values, 0.25))
        summary[f"{field}_q3"] = float(np.quantile(values, 0.75))
        summary[f"{field}_min"] = float(np.min(values))
        summary[f"{field}_max"] = float(np.max(values))
    summary["aggregation_unit"] = "held-out capture/family fold"
    summary["inference_status"] = "not_estimated_five_fixed_held_out_captures"
    summary["descriptive_statistics_only"] = True
    summary["dispersion_interpretation"] = (
        "between-fold heterogeneity; no population-inferential interval is estimated"
    )
    pooled_tn = sum(int(row["tn"]) for row in rows)
    pooled_fp = sum(int(row["fp"]) for row in rows)
    pooled_fn = sum(int(row["fn"]) for row in rows)
    pooled_tp = sum(int(row["tp"]) for row in rows)
    pooled_total = pooled_tn + pooled_fp + pooled_fn + pooled_tp
    summary["pooled_accuracy"] = float((pooled_tp + pooled_tn) / pooled_total)
    summary["pooled_recall_1"] = float(pooled_tp / max(pooled_tp + pooled_fn, 1))
    summary["pooled_precision_1"] = float(pooled_tp / max(pooled_tp + pooled_fp, 1))
    summary["pooled_f1_1"] = float(
        2 * pooled_tp / max(2 * pooled_tp + pooled_fp + pooled_fn, 1)
    )
    return summary


def _ci_text(row: dict, key: str) -> str:
    low = row.get(f"{key}_ci95_low")
    high = row.get(f"{key}_ci95_high")
    if low is None or high is None:
        return "N/A"
    return f"[{low:.4f}, {high:.4f}]"


def run_local_session_experiment(
    dataset: pd.DataFrame,
    feature_cols: list[str],
    manifest: dict,
    manifest_path: Path,
    *,
    experiment_name: str,
    algorithms: list[str],
    evaluation_mode: str,
) -> list[dict]:
    database_extraction_fingerprint = _manifest_extraction_fingerprint(manifest)
    materialized = materialize_session_splits(dataset, manifest)
    split_type = manifest["split_type"]
    split_mode = manifest["split_mode"]
    expected_repeats = len(materialized)
    print("\n" + "=" * 70)
    print(f"Session Local Experiment: {experiment_name}")
    print(
        f"Protocol: {split_type} | folds={expected_repeats} | "
        f"features={dataset['feature_set'].iloc[0]} | sample_unit={dataset['sample_unit'].iloc[0]} | "
        f"evaluation_mode={evaluation_mode}"
    )
    print(f"Interpretation: {manifest['interpretation']}")
    print(f"Manifest: {manifest_path.name} | cohort_hash={manifest.get('cohort_hash', 'n/a')}")
    print("=" * 70)

    repeat_rows: list[dict] = []
    prediction_rows: list[dict] = []
    validation_prediction_rows: list[dict] = []
    summary_rows: list[dict] = []
    for algo_name in algorithms:
        short = SHORT_NAMES.get(algo_name, algo_name)
        print(f"\n  Training {short} across {expected_repeats} folds...", end=" ", flush=True)
        algo_rows: list[dict] = []
        for repeat_meta, train_df, validation_df, test_df in materialized:
            base_row = {
                "experiment": experiment_name,
                "algorithm": short,
                "split_type": split_type,
                "split_mode": split_mode,
                "record_type": "repeat",
                "repeat_index": int(repeat_meta["repeat_index"]),
                "fold_index": int(repeat_meta["fold_index"]),
                "seed": int(repeat_meta["seed"]),
                "held_out_malware_capture_id": repeat_meta.get(
                    "held_out_malware_capture_id"
                ),
                "held_out_malware_family": repeat_meta.get("held_out_malware_family"),
                "held_out_scenario_metadata_name": repeat_meta.get(
                    "held_out_scenario_metadata_name"
                ),
                "partition_identity_hash": repeat_meta.get(
                    "partition_identity_hash"
                ),
                "train_capture_ids": repeat_meta["train_capture_ids"],
                "validation_capture_ids": repeat_meta["validation_capture_ids"],
                "test_capture_ids": repeat_meta["test_capture_ids"],
                "train_support": repeat_meta["train"],
                "validation_support": repeat_meta["validation"],
                "test_support": repeat_meta["test"],
                "test_positive_rate": float(repeat_meta["test"]["positive_rate"]),
                "manifest_hash": manifest.get("manifest_hash"),
                "cohort_content_hash": manifest.get("cohort_content_hash"),
                "model_input_content_hash": manifest.get(
                    "model_input_content_hash"
                ),
                "database_extraction_fingerprint": database_extraction_fingerprint,
                "include_censored": bool(
                    (manifest.get("eligibility") or {}).get("include_censored", False)
                ),
                "manifest_path": str(manifest_path.resolve()),
                "cohort_hash": manifest.get("cohort_hash"),
                "feature_set": str(train_df["feature_set"].iloc[0]),
                "sample_unit": str(train_df["sample_unit"].iloc[0]),
                "window_seconds": _json_scalar(train_df["window_seconds"].iloc[0]),
                "study": (
                    "corrected_4e_bounded_packet_observation"
                    if str(train_df["sample_unit"].iloc[0]) == "packet_prefix"
                    else "corrected_phase7"
                ),
                "prefix_packets": _json_scalar(
                    train_df["prefix_packets"].iloc[0]
                    if "prefix_packets" in train_df.columns
                    else None
                ),
                "prefix_observation_policy": (
                    str(train_df["prefix_observation_policy"].iloc[0])
                    if "prefix_observation_policy" in train_df.columns
                    else None
                ),
                "evaluation_mode": evaluation_mode,
                "evaluation_sampling_protocol": "full_frozen_fold",
                "suite": "session_local",
                **_pipeline_phase_metadata(str(train_df["sample_unit"].iloc[0])),
            }
            result = _train_and_evaluate_repeat(
                algo_name,
                train_df,
                validation_df,
                test_df,
                feature_cols,
                evaluation_mode=evaluation_mode,
            )
            sample_predictions = result.pop("_sample_predictions")
            validation_predictions = result.pop("_validation_predictions")
            algo_rows.append({**base_row, **result})
            prediction_rows.extend(
                {
                    **{
                        key: value
                        for key, value in base_row.items()
                        if key not in {"train_support", "validation_support", "test_support"}
                    },
                    "record_type": "sample_prediction",
                    **prediction,
                }
                for prediction in sample_predictions
            )
            validation_prediction_rows.extend(
                {
                    **{
                        key: value
                        for key, value in base_row.items()
                        if key not in {"train_support", "validation_support", "test_support"}
                    },
                    "record_type": "validation_prediction",
                    **prediction,
                }
                for prediction in validation_predictions
            )

        repeat_rows.extend(algo_rows)
        summary = _summarise_local_rows(algo_rows, expected_repeats)
        if summary is not None:
            summary_rows.append(summary)
            print(
                f"Acc median={summary['accuracy_median']:.4f} "
                f"IQR=[{summary['accuracy_q1']:.4f}, {summary['accuracy_q3']:.4f}] "
                f"min/max=[{summary['accuracy_min']:.4f}, {summary['accuracy_max']:.4f}]  "
                f"F1 median={summary['f1_1_median']:.4f}"
            )
        else:
            print("[INCOMPLETE]")
    return repeat_rows + validation_prediction_rows + prediction_rows + summary_rows


def _print_session_local_table(results: list[dict], experiment_name: str) -> None:
    summaries = [
        row for row in results
        if row.get("experiment") == experiment_name and row.get("record_type") == "summary"
    ]
    if not summaries:
        return
    rows = []
    for row in summaries:
        rows.append(
            [
                row["algorithm"],
                f"{row['accuracy_median']:.4f} "
                f"[{row['accuracy_q1']:.4f}, {row['accuracy_q3']:.4f}]",
                f"[{row['accuracy_min']:.4f}, {row['accuracy_max']:.4f}]",
                f"{row['f1_1_median']:.4f} "
                f"[{row['f1_1_q1']:.4f}, {row['f1_1_q3']:.4f}]",
                f"[{row['f1_1_min']:.4f}, {row['f1_1_max']:.4f}]",
                f"{row.get('pooled_accuracy', 0):.4f}",
                f"{row.get('pooled_f1_1', 0):.4f}",
            ]
        )
    print(f"\nHeld-Out-Capture Summary - {experiment_name}")
    print(
        tabulate(
            rows,
            headers=[
                "Model",
                "Accuracy median [IQR]",
                "Accuracy min/max",
                "F1(positive) median [IQR]",
                "F1(positive) min/max",
                "Pooled accuracy",
                "Pooled F1(positive)",
            ],
            tablefmt="grid",
        )
    )


def _random_subset(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    if len(df) <= int(sample_size):
        return df.copy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=int(sample_size), replace=False)
    return df.iloc[idx].copy()


def _family_label(value) -> str:
    text = str(value or "").strip()
    return text if text else "Unknown"


def _expected_malware_families() -> list[str]:
    return [
        str(family).strip()
        for family in SESSION_CONFIG.get("expected_malware_families", [])
        if str(family).strip()
    ]


def _malicious_family_counts(df: pd.DataFrame) -> dict[str, int]:
    if "is_malicious" not in df.columns or "malware_family" not in df.columns:
        return {}
    malicious = df[df["is_malicious"].astype(int) == 1]
    counts = Counter(_family_label(value) for value in malicious["malware_family"])
    return {family: int(count) for family, count in sorted(counts.items())}


def _missing_expected_families(family_counts: dict[str, int]) -> list[str]:
    observed = {family for family, count in family_counts.items() if int(count) > 0}
    return [family for family in _expected_malware_families() if family not in observed]


def _stratified_subset_by_family(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    if len(df) <= int(sample_size):
        return df.copy()
    if "malware_family" not in df.columns:
        return _random_subset(df, int(sample_size), seed)

    work = df.copy()
    work["_family_label"] = work["malware_family"].map(_family_label)
    groups = [
        (family, group.reset_index(drop=True))
        for family, group in work.groupby("_family_label", sort=True)
    ]
    if not groups:
        return work.drop(columns=["_family_label"], errors="ignore")

    rng = np.random.default_rng(seed)
    quotas = {family: 0 for family, _group in groups}
    capacities = {family: len(group) for family, group in groups}
    remaining = int(sample_size)

    active = [family for family, _group in groups if capacities[family] > 0]
    while remaining > 0 and active:
        order = list(rng.permutation(active))
        allocated_this_round = 0
        for family in order:
            if remaining <= 0:
                break
            if quotas[family] >= capacities[family]:
                continue
            quotas[family] += 1
            remaining -= 1
            allocated_this_round += 1
        active = [family for family in active if quotas[family] < capacities[family]]
        if allocated_this_round == 0:
            break

    chosen_parts = []
    for family, group in groups:
        take = quotas[family]
        if take <= 0:
            continue
        idx = rng.choice(len(group), size=take, replace=False)
        chosen_parts.append(group.iloc[idx])
    if not chosen_parts:
        return work.iloc[[]].drop(columns=["_family_label"], errors="ignore")
    return pd.concat(chosen_parts, ignore_index=True).drop(columns=["_family_label"], errors="ignore")


def _balanced_subset(
    df: pd.DataFrame,
    sample_size: int,
    seed: int,
    *,
    family_stratified: bool = False,
) -> pd.DataFrame:
    if len(df) <= sample_size:
        return df.sort_values("packet_id").reset_index(drop=True)
    mal = df[df["is_malicious"] == 1]
    norm = df[df["is_malicious"] == 0]
    target_each = min(int(sample_size) // 2, len(mal), len(norm))
    if target_each <= 0:
        return df.iloc[[]].copy()
    mal_subset = (
        _stratified_subset_by_family(mal, target_each, seed + 13)
        if family_stratified
        else _random_subset(mal, target_each, seed + 13)
    )
    norm_subset = _random_subset(norm, target_each, seed + 29)
    chosen_parts = [mal_subset, norm_subset]
    subset = pd.concat(chosen_parts, ignore_index=True)
    return subset.sort_values("packet_id").reset_index(drop=True)


def _natural_subset(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    """Sample without replacement, conditioning on both classes when possible.

    This deliberately supports threshold fitting and binary metrics under a
    small API budget. It is not prevalence-faithful when the fallback inserts
    one row from each class.
    """
    if len(df) <= sample_size:
        return df.sort_values("packet_id").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    sample_size = int(sample_size)
    for _attempt in range(32):
        idx = rng.choice(len(df), size=sample_size, replace=False)
        subset = df.iloc[idx].copy()
        if subset["is_malicious"].nunique() >= 2:
            return subset.sort_values("packet_id").reset_index(drop=True)

    mal = df[df["is_malicious"] == 1]
    norm = df[df["is_malicious"] == 0]
    if mal.empty or norm.empty:
        return _random_subset(df, sample_size, seed + 101).sort_values("packet_id").reset_index(drop=True)

    forced_parts = [
        _random_subset(mal, 1, seed + 211),
        _random_subset(norm, 1, seed + 307),
    ]
    remaining = max(sample_size - 2, 0)
    already = set(pd.concat(forced_parts, ignore_index=True)["packet_id"].astype(int).tolist())
    pool = df[~df["packet_id"].astype(int).isin(already)]
    if remaining > 0 and not pool.empty:
        forced_parts.append(_random_subset(pool, min(remaining, len(pool)), seed + 401))
    subset = pd.concat(forced_parts, ignore_index=True)
    return subset.sort_values("packet_id").reset_index(drop=True)


def _sample_eval_subset(
    df: pd.DataFrame,
    sample_size: int | None,
    seed: int,
    evaluation_mode: str,
    *,
    family_stratified: bool = False,
) -> pd.DataFrame:
    if sample_size is None or sample_size <= 0:
        return df.sort_values("packet_id").reset_index(drop=True)
    mode = str(evaluation_mode).strip().lower()
    if mode == "balanced":
        return _balanced_subset(df, int(sample_size), seed, family_stratified=family_stratified)
    if mode == "deployment":
        return _natural_subset(df, int(sample_size), seed)
    raise ValueError(f"Unknown Session evaluation_mode={evaluation_mode!r}")


def _positive_score_from_llm_response(response: dict) -> float | None:
    prediction = int(response.get("prediction", -1))
    confidence = float(response.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, confidence))
    if prediction == 1:
        return confidence
    if prediction == 0:
        return 1.0 - confidence
    return None


def _label_text(value: int) -> str:
    return "policy_positive" if int(value) == 1 else "policy_negative"


def _truncate_text(value: str, limit: int) -> str:
    text = str(value)
    if len(text) <= int(limit):
        return text
    return text[: int(limit)] + "...[truncated]"


def _build_llm_memory_context(
    train_df: pd.DataFrame,
    *,
    feature_set: str,
    sample_unit: str,
    seed: int,
    family_mode: str = "neutral",
) -> tuple[str, dict]:
    examples_per_class = int(SESSION_CONFIG.get("llm_memory_examples_per_class", 4))
    chars_per_example = int(SESSION_CONFIG.get("llm_memory_chars_per_example", 900))
    rng = np.random.default_rng(seed)

    class_counts = train_df["is_malicious"].astype(int).value_counts().to_dict()
    resolved_family_mode = str(family_mode).strip().lower()
    if resolved_family_mode not in {"neutral", "verified"}:
        raise ValueError(f"Unknown LLM memory family mode={family_mode!r}")
    family_counts = {}
    if resolved_family_mode == "verified":
        family_counts = (
            train_df[train_df["is_malicious"].astype(int) == 1]["malware_family"]
            .fillna("")
            .replace("", "Unknown")
            .value_counts()
            .head(8)
            .to_dict()
        )

    examples: list[dict] = []
    for label in [0, 1]:
        label_df = train_df[train_df["is_malicious"].astype(int) == label]
        if label_df.empty:
            continue
        take = min(examples_per_class, len(label_df))
        chosen_idx = rng.choice(len(label_df), size=take, replace=False)
        for row in label_df.iloc[chosen_idx].sort_values("packet_id").to_dict("records"):
            example = {
                "label": _label_text(int(row["is_malicious"])),
                "sample": _truncate_text(str(row["sequence_json"]), chars_per_example),
            }
            if resolved_family_mode == "verified":
                example["scenario_metadata"] = str(
                    row.get("malware_family") or "policy_negative"
                )
            examples.append(example)

    context_payload = {
        "purpose": "training-split policy-labeled context for held-out classification",
        "feature_set": feature_set,
        "sample_unit": sample_unit,
        "class_counts": {
            "policy_negative": int(class_counts.get(0, 0)),
            "policy_positive": int(class_counts.get(1, 0)),
        },
        "family_mode": resolved_family_mode,
        "examples": examples,
    }
    if resolved_family_mode == "verified":
        context_payload["positive_scenario_counts"] = {
            str(k): int(v) for k, v in family_counts.items()
        }
    context = (
        "Policy-labeled context from the training split only. Use these labeled "
        "examples as calibration memory, but classify the held-out sample independently.\n"
        + json.dumps(context_payload, separators=(",", ":"))
    )
    metadata = {
        "llm_context_mode": "memory",
        "memory_n_examples": len(examples),
        "memory_context_hash": hashlib.sha256(context.encode("utf-8")).hexdigest()[:16],
        "memory_family_mode": resolved_family_mode,
    }
    return context, metadata


def _llm_metrics_from_samples(samples: list[dict]) -> dict:
    y_true = [int(row["ground_truth"]) for row in samples]
    invalid_count = sum(
        1 for row in samples if int(row.get("prediction", -1)) not in (0, 1)
    )
    # Invalid LLM outputs count as wrong; parse/API failures cannot improve metrics.
    y_pred = [
        int(row["prediction"])
        if int(row.get("prediction", -1)) in (0, 1)
        else 1 - int(row["ground_truth"])
        for row in samples
    ]
    raw_scores = [row.get("positive_score") for row in samples]
    score_array = None
    if all(value is not None and np.isfinite(float(value)) for value in raw_scores):
        score_array = np.asarray(raw_scores, dtype=float)
    metrics = _compute_binary_metrics(
        np.asarray(y_true), np.asarray(y_pred), score_array
    )
    metrics["invalid_count"] = int(invalid_count)
    metrics["valid_count"] = int(len(samples) - invalid_count)
    metrics["avg_latency_ms"] = float(
        np.mean([float(row.get("latency_ms", 0.0)) for row in samples])
    )
    metrics["avg_tokens"] = float(
        np.mean([float(row.get("tokens", 0.0)) for row in samples])
    )
    return metrics


def _summarise_llm_rows(rows: list[dict], experiment_name: str) -> list[dict]:
    sample_rows = [
        row for row in rows
        if row.get("record_type") in {None, "test_prediction"}
    ]
    requested_model_ids = sorted(
        {
            str(row.get("requested_model") or row.get("model") or "").strip()
            for row in sample_rows
            if str(row.get("requested_model") or row.get("model") or "").strip()
        }
    )
    if len(requested_model_ids) > 1:
        raise RuntimeError(
            f"LLM summary mixes requested model identities: {requested_model_ids}"
        )
    requested_model = requested_model_ids[0] if requested_model_ids else None

    def returned_model_ids(selected_rows: list[dict]) -> list[str]:
        return sorted(
            {
                str(row.get("model") or "").strip()
                for row in selected_rows
                if str(row.get("model") or "").strip()
            }
        )
    replicate_inputs: dict[int, dict[tuple, tuple]] = defaultdict(dict)
    for row in sample_rows:
        replicate = int(row.get("api_replicate_index", 0))
        identity = (
            int(row.get("repeat_index", -1)),
            int(row.get("fold_index", -1)),
            int(row["packet_id"]),
            int(row.get("session_id", -1)),
            int(row.get("dataset_id", -1)),
        )
        if identity in replicate_inputs[replicate]:
            raise RuntimeError(
                f"Duplicate LLM decision within API replicate={replicate}, key={identity}"
            )
        replicate_inputs[replicate][identity] = (
            int(row["ground_truth"]),
            row.get("system_prompt_hash"),
            row.get("user_prompt_hash"),
            row.get("memory_context_hash"),
            row.get("model_input_content_hash"),
        )
    if len(replicate_inputs) > 1:
        first_replicate = min(replicate_inputs)
        reference = replicate_inputs[first_replicate]
        for replicate, observed in sorted(replicate_inputs.items()):
            if set(observed) != set(reference):
                raise RuntimeError(
                    "Designed API replicates do not contain identical frozen inputs: "
                    f"reference={first_replicate}, observed={replicate}"
                )
            for identity in reference:
                left = reference[identity]
                right = observed[identity]
                if left[0] != right[0] or left[4] != right[4]:
                    raise RuntimeError(
                        f"API replicate label/input mismatch for key={identity}"
                    )
                # Synthetic/legacy rows may not retain prompt hashes. Corrected rows do.
                if all(value is not None for value in (*left[1:4], *right[1:4])):
                    if left[1:4] != right[1:4]:
                        raise RuntimeError(
                            f"API replicate prompt mismatch for key={identity}"
                        )
    by_repeat: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in sample_rows:
        by_repeat[
            (int(row.get("api_replicate_index", 0)), int(row["repeat_index"]))
        ].append(row)

    repeat_metric_rows: list[dict] = []
    for (api_replicate_index, repeat_index), samples in sorted(by_repeat.items()):
        metrics = _llm_metrics_from_samples(samples)
        metrics["repeat_index"] = repeat_index
        metrics["api_replicate_index"] = api_replicate_index
        metrics["run_id"] = samples[0].get("run_id")
        metrics["experiment"] = experiment_name
        metrics["record_type"] = "repeat_metrics"
        metrics["suite"] = rows[0]["suite"]
        metrics.update(_pipeline_phase_metadata(str(rows[0]["sample_unit"])))
        metrics["feature_set"] = rows[0]["feature_set"]
        metrics["sample_unit"] = rows[0]["sample_unit"]
        metrics["window_seconds"] = rows[0].get("window_seconds")
        metrics["study"] = rows[0].get("study", "corrected_phase7")
        metrics["prefix_packets"] = rows[0].get("prefix_packets")
        metrics["prefix_observation_policy"] = rows[0].get(
            "prefix_observation_policy"
        )
        metrics["prefix_execution_order"] = samples[0].get(
            "prefix_execution_order"
        )
        metrics["prefix_execution_position"] = samples[0].get(
            "prefix_execution_position"
        )
        metrics["decision_order_sha256"] = samples[0].get(
            "decision_order_sha256"
        )
        metrics["evaluation_mode"] = rows[0].get("evaluation_mode")
        metrics["llm_context_mode"] = samples[0].get("llm_context_mode", "blind")
        metrics["memory_n_examples"] = samples[0].get("memory_n_examples", 0)
        metrics["memory_context_hash"] = samples[0].get("memory_context_hash")
        metrics["memory_family_mode"] = samples[0].get("memory_family_mode", "neutral")
        metrics["model"] = requested_model
        metrics["requested_model"] = requested_model
        metrics["returned_model_ids"] = returned_model_ids(samples)
        metrics["split_mode"] = samples[0].get("split_mode")
        metrics["database_extraction_fingerprint"] = samples[0].get(
            "database_extraction_fingerprint"
        )
        metrics["model_input_content_hash"] = samples[0].get(
            "model_input_content_hash"
        )
        metrics["partition_identity_hash"] = samples[0].get(
            "partition_identity_hash"
        )
        metrics["fold_index"] = int(samples[0].get("fold_index", repeat_index))
        metrics["held_out_malware_capture_id"] = samples[0].get(
            "held_out_malware_capture_id"
        )
        metrics["held_out_malware_family"] = samples[0].get(
            "held_out_malware_family"
        )
        metrics["held_out_scenario_metadata_name"] = samples[0].get(
            "held_out_scenario_metadata_name"
        )
        metrics["test_support"] = samples[0].get("test_support")
        for field in (
            "selected_threshold",
            "threshold_metric",
            "threshold_metric_score",
            "threshold_strategy",
            "validation_fpr",
            "validation_max_fpr_constraint",
            "full_test_positive_rate",
            "budgeted_test_positive_rate",
        ):
            metrics[field] = samples[0].get(field)
        repeat_metric_rows.append(metrics)

    if not repeat_metric_rows:
        return []

    by_api_replicate: dict[int, list[dict]] = defaultdict(list)
    for row in sample_rows:
        by_api_replicate[int(row.get("api_replicate_index", 0))].append(row)
    api_replicate_metric_rows: list[dict] = []
    for api_replicate_index, samples in sorted(by_api_replicate.items()):
        metrics = _llm_metrics_from_samples(samples)
        metrics.update(
            {
                "experiment": experiment_name,
                "record_type": "api_replicate_metrics",
                "suite": rows[0]["suite"],
                **_pipeline_phase_metadata(str(rows[0]["sample_unit"])),
                "feature_set": rows[0]["feature_set"],
                "sample_unit": rows[0]["sample_unit"],
                "window_seconds": rows[0].get("window_seconds"),
                "study": rows[0].get("study", "corrected_phase7"),
                "prefix_packets": rows[0].get("prefix_packets"),
                "prefix_observation_policy": rows[0].get(
                    "prefix_observation_policy"
                ),
                "evaluation_mode": rows[0].get("evaluation_mode"),
                "split_mode": rows[0].get("split_mode"),
                "database_extraction_fingerprint": samples[0].get(
                    "database_extraction_fingerprint"
                ),
                "model_input_content_hash": samples[0].get(
                    "model_input_content_hash"
                ),
                "llm_context_mode": samples[0].get("llm_context_mode", "blind"),
                "memory_family_mode": samples[0].get("memory_family_mode", "neutral"),
                "model": requested_model,
                "requested_model": requested_model,
                "returned_model_ids": returned_model_ids(samples),
                "run_id": samples[0].get("run_id"),
                "api_replicate_index": int(api_replicate_index),
                "n_folds": len({int(row["fold_index"]) for row in samples}),
                "n_test_decisions": len(samples),
                "aggregation_unit": "all selected held-out decisions in one API replicate",
            }
        )
        api_replicate_metric_rows.append(metrics)

    family_summary_rows: list[dict] = []
    malicious_rows = [
        row for row in sample_rows
        if int(row.get("ground_truth", 0)) == 1
    ]
    by_family: dict[str, list[dict]] = defaultdict(list)
    for row in malicious_rows:
        by_family[_family_label(row.get("malware_family"))].append(row)
    positive_scenario_support = {
        family: int(len(family_rows))
        for family, family_rows in sorted(by_family.items())
    }
    positive_scenario_unique_sample_support = {
        family: len(
            {
                (int(row.get("fold_index", -1)), int(row["packet_id"]))
                for row in family_rows
            }
        )
        for family, family_rows in sorted(by_family.items())
    }
    for family, family_rows in sorted(by_family.items()):
        n_family = len(family_rows)
        invalid_count = sum(1 for row in family_rows if int(row.get("prediction", -1)) not in (0, 1))
        detected = sum(1 for row in family_rows if int(row.get("prediction", -1)) == 1)
        family_summary_rows.append(
            {
                "experiment": experiment_name,
                "record_type": "positive_scenario_summary",
                "suite": rows[0]["suite"],
                **_pipeline_phase_metadata(str(rows[0]["sample_unit"])),
                "feature_set": rows[0]["feature_set"],
                "sample_unit": rows[0]["sample_unit"],
                "window_seconds": rows[0].get("window_seconds"),
                "study": rows[0].get("study", "corrected_phase7"),
                "prefix_packets": rows[0].get("prefix_packets"),
                "prefix_observation_policy": rows[0].get(
                    "prefix_observation_policy"
                ),
                "evaluation_mode": rows[0].get("evaluation_mode"),
                "split_mode": rows[0].get("split_mode"),
                "llm_context_mode": rows[0].get("llm_context_mode", "blind"),
                "memory_n_examples": rows[0].get("memory_n_examples", 0),
                "memory_context_hash": rows[0].get("memory_context_hash"),
                "model": requested_model,
                "requested_model": requested_model,
                "returned_model_ids": returned_model_ids(family_rows),
                "scenario_metadata_name": family,
                "n_samples": int(n_family),
                "n_unique_samples": int(
                    positive_scenario_unique_sample_support[family]
                ),
                "policy_positive_prediction_count": int(detected),
                "policy_positive_miss_count": int(n_family - detected - invalid_count),
                "invalid_count": int(invalid_count),
                "policy_positive_recall": float(detected / n_family) if n_family else 0.0,
                "invalid_rate": float(invalid_count / n_family) if n_family else 0.0,
            }
        )

    summary = {
        "experiment": experiment_name,
        "record_type": "summary",
        "suite": rows[0]["suite"],
        **_pipeline_phase_metadata(str(rows[0]["sample_unit"])),
        "feature_set": rows[0]["feature_set"],
        "sample_unit": rows[0]["sample_unit"],
        "window_seconds": rows[0].get("window_seconds"),
        "study": rows[0].get("study", "corrected_phase7"),
        "prefix_packets": rows[0].get("prefix_packets"),
        "prefix_observation_policy": rows[0].get(
            "prefix_observation_policy"
        ),
        "evaluation_mode": rows[0].get("evaluation_mode"),
        "llm_context_mode": rows[0].get("llm_context_mode", "blind"),
        "memory_n_examples": rows[0].get("memory_n_examples", 0),
        "memory_context_hash": None,
        "memory_family_mode": rows[0].get("memory_family_mode", "neutral"),
        "memory_context_hashes": sorted(
            {
                str(row["memory_context_hash"])
                for row in repeat_metric_rows
                if row.get("memory_context_hash")
            }
        ),
        "n_fold_evaluations": len(repeat_metric_rows),
        "n_folds": len({int(row["fold_index"]) for row in repeat_metric_rows}),
        "n_api_replicates": len(
            {int(row.get("api_replicate_index", 0)) for row in repeat_metric_rows}
        ),
        "run_id": rows[0].get("run_id"),
        "model": requested_model,
        "requested_model": requested_model,
        "returned_model_ids": returned_model_ids(sample_rows),
        "n_positive_scenario_metadata_names": len(by_family),
        "positive_scenario_support": positive_scenario_support,
        "positive_scenario_unique_sample_support": positive_scenario_unique_sample_support,
        "expected_positive_scenario_metadata_names": _expected_malware_families(),
        "missing_positive_scenario_metadata_names": _missing_expected_families(
            positive_scenario_support
        ),
        "split_mode": rows[0].get("split_mode"),
        "database_extraction_fingerprint": rows[0].get(
            "database_extraction_fingerprint"
        ),
        "model_input_content_hash": rows[0].get("model_input_content_hash"),
        "held_out_malware_families": [
            row.get("held_out_malware_family") for row in repeat_metric_rows
        ],
        "fold_test_support": [row.get("test_support") for row in repeat_metric_rows],
        "aggregation_unit": "pooled held-out decisions within each designed API replicate",
        "dispersion_interpretation": (
            "descriptive repeated-call variation across complete API replicates; "
            "no independence-based confidence interval is reported"
        ),
    }
    fields = [
        "accuracy",
        "balanced_accuracy",
        "specificity",
        "predicted_positive_rate",
        "precision_1",
        "recall_1",
        "f1_1",
        "pr_auc",
        "roc_auc",
        "avg_latency_ms",
        "avg_tokens",
        "tp",
        "fp",
        "fn",
        "tn",
        "invalid_count",
        "valid_count",
    ]
    for field in fields:
        if any(r.get(field) is None for r in api_replicate_metric_rows):
            continue
        values = [float(r[field]) for r in api_replicate_metric_rows]
        summary[field] = float(np.mean(values))
        summary[f"{field}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary[f"{field}_median"] = float(np.median(values))
        summary[f"{field}_q1"] = float(np.quantile(values, 0.25))
        summary[f"{field}_q3"] = float(np.quantile(values, 0.75))
        summary[f"{field}_min"] = float(np.min(values))
        summary[f"{field}_max"] = float(np.max(values))
    for field in (
        "accuracy", "balanced_accuracy", "specificity",
        "predicted_positive_rate", "precision_1", "recall_1", "f1_1",
    ):
        fold_values = [
            float(row[field]) for row in repeat_metric_rows if row.get(field) is not None
        ]
        if fold_values:
            summary[f"fold_evaluation_{field}_median"] = float(np.median(fold_values))
            summary[f"fold_evaluation_{field}_min"] = float(np.min(fold_values))
            summary[f"fold_evaluation_{field}_max"] = float(np.max(fold_values))
    return (
        repeat_metric_rows
        + api_replicate_metric_rows
        + family_summary_rows
        + [summary]
    )


def run_llm_session_experiment(
    dataset: pd.DataFrame,
    manifest: dict,
    *,
    experiment_name: str,
    provider: str,
    dry_run: bool,
    evaluation_mode: str,
    llm_context_mode: str = "blind",
    model_override: str | None = None,
    provider_model_override: str | None = None,
    allowed_repeat_indices: set[int] | None = None,
    call_journal_path: Path | None = None,
    balanced_samples_per_repeat: int | None = None,
    balanced_parent_samples_per_repeat: int | None = None,
    deployment_validation_samples_per_repeat: int | None = None,
    deployment_test_samples_per_repeat: int | None = None,
    family_stratified_balanced: bool = False,
    api_replicate_index: int = 0,
    run_id: str = "",
    memory_family_mode: str = "neutral",
    openai_api_path: str = "responses",
    summarise_results: bool = True,
    recovery_events: dict[str, dict] | None = None,
    prefix_execution_order: list[int] | None = None,
    prefix_execution_position: int | None = None,
    write_ahead_wire_journal: bool = False,
) -> list[dict]:
    # Validate provenance before a client is created or any paid API call can occur.
    database_extraction_fingerprint = _manifest_extraction_fingerprint(manifest)
    if (
        str(provider).strip().lower() == "openai"
        and str(openai_api_path).strip().lower() != "responses"
    ):
        raise ValueError(
            "Corrected Session runs require the OpenAI Responses API so neutral "
            "policy labels are schema-constrained; Chat Completions is legacy-only"
        )
    materialized = materialize_session_splits(dataset, manifest)
    if allowed_repeat_indices is not None:
        materialized = [
            item for item in materialized
            if int(item[0]["repeat_index"]) in allowed_repeat_indices
        ]
    if not materialized:
        raise ValueError(
            f"No frozen folds selected; requested indices={sorted(allowed_repeat_indices or [])}, "
            f"available=0..{int(manifest['n_folds']) - 1}"
        )
    sample_unit = str(dataset["sample_unit"].iloc[0])
    feature_set = str(dataset["feature_set"].iloc[0])
    if write_ahead_wire_journal and call_journal_path is None and not dry_run:
        raise ValueError(
            "Write-ahead wire-attempt journaling requires a durable call journal"
        )
    condition_execution_metadata = _condition_execution_metadata(
        prefix_execution_order, prefix_execution_position
    )
    context_mode = str(llm_context_mode).strip().lower()
    if context_mode not in {"blind", "memory"}:
        raise ValueError(f"Unknown llm_context_mode={llm_context_mode!r}")
    llm_rows: list[dict] = []
    if dry_run:
        memory_context = ""
        memory_metadata = {
            "llm_context_mode": context_mode,
            "memory_n_examples": 0,
            "memory_context_hash": None,
            "memory_family_mode": str(memory_family_mode).strip().lower(),
        }
        if context_mode == "memory":
            memory_context, memory_metadata = _build_llm_memory_context(
                materialized[0][1],
                feature_set=feature_set,
                sample_unit=sample_unit,
                seed=int(ML_CONFIG["random_state"]),
                family_mode=memory_family_mode,
            )
        example = materialized[0][3].iloc[0].to_dict()
        print("\n" + "=" * 70)
        print(f"Session LLM dry-run: {experiment_name}")
        print(f"Evaluation mode: {evaluation_mode}")
        print(f"LLM context mode: {context_mode}")
        print(f"Memory metadata: {memory_metadata}")
        available_test_family_counts: Counter[str] = Counter()
        for _repeat_meta, _train_df, _validation_df, full_test_df in materialized:
            available_test_family_counts.update(_malicious_family_counts(full_test_df))
        available_test_families = {
            family: int(count)
            for family, count in sorted(available_test_family_counts.items())
        }
        missing_available_families = _missing_expected_families(available_test_families)
        print(
            "Available test positive scenario-metadata names: "
            f"{available_test_families or 'none'}"
        )
        if missing_available_families:
            print(
                "[COVERAGE WARNING] Frozen test folds are missing expected positive "
                f"scenario-metadata names: {missing_available_families}"
            )
        print("-" * 70)
        print(build_system_prompt(feature_set, sample_unit))
        print("-" * 70)
        user_prompt = build_user_prompt(example)
        if memory_context:
            user_prompt = memory_context + "\n\nHeld-out sample:\n" + user_prompt
        print(user_prompt)
        print("=" * 70)
        return []

    client = LLMClient(
        provider=provider,
        openai_api_path=openai_api_path,
        label_vocabulary="policy",
    )
    effective_model_override = model_override or provider_model_override
    if effective_model_override:
        client.model = str(effective_model_override)

    mode = str(evaluation_mode).strip().lower()
    balanced_limit = int(
        balanced_samples_per_repeat
        if balanced_samples_per_repeat is not None
        else SESSION_CONFIG.get("llm_balanced_eval_samples_per_repeat", 80)
    )
    deployment_val_limit = int(
        deployment_validation_samples_per_repeat
        if deployment_validation_samples_per_repeat is not None
        else SESSION_CONFIG.get("llm_deployment_validation_samples_per_repeat", 80)
    )
    deployment_test_limit = int(
        deployment_test_samples_per_repeat
        if deployment_test_samples_per_repeat is not None
        else SESSION_CONFIG.get("llm_deployment_test_samples_per_repeat", 160)
    )
    if mode == "balanced":
        estimated_calls = len(materialized) * balanced_limit
    elif mode == "deployment":
        estimated_calls = len(materialized) * (deployment_val_limit + deployment_test_limit)
    else:
        estimated_calls = 0
    progress_every = max(1, int(SESSION_CONFIG.get("llm_progress_every_calls", 20)))
    call_counter = 0
    recovered_call_counter = 0

    print("\n" + "=" * 70, flush=True)
    print(f"Session LLM Experiment: {experiment_name}", flush=True)
    print(
        f"Provider/model: {provider}/{client.model} | evaluation_mode={mode} | "
        f"context={context_mode} | repeats={len(materialized)} | "
        f"api_replicate={api_replicate_index} | estimated_calls={estimated_calls}",
        flush=True,
    )
    print(f"feature_set={feature_set} | sample_unit={sample_unit}", flush=True)
    available_test_family_counts: Counter[str] = Counter()
    for _repeat_meta, _train_df, _validation_df, full_test_df in materialized:
        available_test_family_counts.update(_malicious_family_counts(full_test_df))
    available_test_families = {family: int(count) for family, count in sorted(available_test_family_counts.items())}
    missing_available_families = _missing_expected_families(available_test_families)
    print(
        "available_test_positive_scenario_metadata="
        f"{available_test_families or 'none'}",
        flush=True,
    )
    if missing_available_families:
        print(
            "[COVERAGE WARNING] Frozen test folds are missing expected positive "
            f"scenario-metadata names: {missing_available_families}",
            flush=True,
        )
    if call_journal_path is not None:
        print(f"Append-only call journal: {call_journal_path}", flush=True)
    print("=" * 70, flush=True)

    def note_call(stage: str, *, recovered: bool = False) -> None:
        nonlocal call_counter, recovered_call_counter
        call_counter += 1
        recovered_call_counter += int(recovered)
        if call_counter % progress_every == 0 or call_counter == estimated_calls:
            avg_latency = client.total_tokens / max(client.total_calls, 1)
            print(
                f"    [LLM PROGRESS] {experiment_name} | {stage} | "
                f"calls={call_counter}/{estimated_calls} | "
                f"recovered={recovered_call_counter} | "
                f"successful_calls={client.total_calls} | "
                f"http_attempts={client.total_http_attempts} | tokens={client.total_tokens} | "
                f"avg_tokens_per_call={avg_latency:.1f}",
                flush=True,
            )

    def classify_with_interruption_journal(
        *,
        stage_record_type: str,
        recovery_expected: dict,
        system_prompt: str,
        user_prompt: str,
        prior_attempt_history: list[dict] | None = None,
    ) -> dict:
        """Persist a resumable limit attempt before propagating the interruption."""
        def journal_wire_attempt(event_type: str, wire_attempt: dict) -> None:
            logical_event = {
                **recovery_expected,
                "record_type": stage_record_type,
            }
            decision_key = _call_decision_key(logical_event)
            attempt_index = int(wire_attempt.get("attempt_index", -1))
            attempt_key = _wire_attempt_key(decision_key, attempt_index)
            _append_call_journal(
                call_journal_path,
                {
                    **recovery_expected,
                    "record_type": str(event_type),
                    "interrupted_record_type": stage_record_type,
                    "wire_attempt_schema_version": 1,
                    "decision_key": decision_key,
                    "attempt_index": attempt_index,
                    "attempt_key": attempt_key,
                    "provider_request_id": wire_attempt.get(
                        "provider_request_id"
                    ),
                    "repeat_index": repeat_index,
                    "split_mode": manifest["split_mode"],
                    "feature_set": feature_set,
                    "sample_unit": sample_unit,
                    "evaluation_mode": evaluation_mode,
                    **memory_metadata,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "wire_attempt": dict(wire_attempt),
                    "queried_at_utc": wire_attempt.get("queried_at_utc"),
                },
            )

        try:
            classify_kwargs = {"max_tokens": 256}
            if prior_attempt_history:
                classify_kwargs["prior_attempt_history"] = prior_attempt_history
            if write_ahead_wire_journal:
                classify_kwargs["wire_attempt_callback"] = journal_wire_attempt
            return client.classify(system_prompt, user_prompt, **classify_kwargs)
        except ProviderExecutionInterruption as exc:
            _append_call_journal(
                call_journal_path,
                {
                    **recovery_expected,
                    "record_type": "execution_interruption",
                    "interrupted_record_type": stage_record_type,
                    "repeat_index": repeat_index,
                    "split_mode": manifest["split_mode"],
                    "feature_set": feature_set,
                    "sample_unit": sample_unit,
                    "evaluation_mode": evaluation_mode,
                    **memory_metadata,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "attempt_history": exc.attempt_history,
                    "error": str(exc),
                    "queried_at_utc": (
                        exc.attempt_history[-1].get("queried_at_utc")
                        if exc.attempt_history
                        else None
                    ),
                },
            )
            raise

    for repeat_number, (repeat_meta, _train_df, _validation_df, test_df) in enumerate(materialized, start=1):
        repeat_index = int(repeat_meta["repeat_index"])
        repeat_seed = int(ML_CONFIG["random_state"]) + repeat_index * 1000
        memory_context = ""
        memory_metadata = {
            "llm_context_mode": context_mode,
            "memory_n_examples": 0,
            "memory_context_hash": None,
            "memory_family_mode": str(memory_family_mode).strip().lower(),
        }
        if context_mode == "memory":
            memory_context, memory_metadata = _build_llm_memory_context(
                _train_df,
                feature_set=feature_set,
                sample_unit=sample_unit,
                seed=repeat_seed + 7,
                family_mode=memory_family_mode,
            )
        if mode == "balanced":
            parent_limit = (
                None
                if balanced_parent_samples_per_repeat is None
                else int(balanced_parent_samples_per_repeat)
            )
            if parent_limit is not None:
                parent_df = _sample_eval_subset(
                    test_df,
                    parent_limit,
                    repeat_seed,
                    mode,
                    family_stratified=family_stratified_balanced,
                )
                eval_df = _sample_eval_subset(
                    parent_df,
                    balanced_limit,
                    repeat_seed + 4001,
                    mode,
                    family_stratified=family_stratified_balanced,
                )
                sampling_protocol = (
                    "balanced_without_replacement_nested_in_frozen_parent_subset"
                )
                balanced_parent_subset_hash = hashlib.sha256(
                    json.dumps(
                        sorted(parent_df["packet_id"].astype(int).tolist()),
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
            else:
                eval_df = _sample_eval_subset(
                    test_df,
                    balanced_limit,
                    repeat_seed,
                    mode,
                    family_stratified=family_stratified_balanced,
                )
                sampling_protocol = "balanced_without_replacement"
                balanced_parent_subset_hash = None
            selected_threshold = None
            threshold_metric = None
            threshold_metric_score = None
            threshold_strategy = "provider_categorical_decision_no_threshold"
            validation_fpr = None
            validation_max_fpr_constraint = None
            validation_negative_count = None
            validation_valid_count = None
            validation_invalid_count = None
            validation_invalid_rate = None
            validation_valid_support_0 = None
            validation_valid_support_1 = None
            calibration_status = "not_applicable_balanced_categorical_decision"
            minimum_resolvable_validation_fpr = None
        elif mode == "deployment":
            balanced_parent_subset_hash = None
            validation_df = _sample_eval_subset(_validation_df, deployment_val_limit, repeat_seed + 17, mode)
            sampling_protocol = "class_presence_conditioned_without_replacement"
            validation_negative_count = int(
                (validation_df["is_malicious"].astype(int) == 0).sum()
            )
            minimum_resolvable_validation_fpr = float(
                1.0 / max(validation_negative_count, 1)
            )
            validation_family_counts = _malicious_family_counts(validation_df)
            val_scores: list[float] = []
            val_labels: list[int] = []
            validation_records: list[tuple[dict, dict, float | None, str, str]] = []
            print(
                f"  Repeat {repeat_number}/{len(materialized)} "
                f"(index={repeat_index}) validation_samples={len(validation_df)} "
                f"validation_positive_metadata={validation_family_counts or 'none'}",
                flush=True,
            )
            for row in validation_df.to_dict("records"):
                sys_prompt = build_system_prompt(feature_set, sample_unit)
                user_prompt = build_user_prompt(row)
                if memory_context:
                    user_prompt = memory_context + "\n\nHeld-out validation sample:\n" + user_prompt
                recovery_expected = {
                    "record_type": "validation_api_attempt",
                    "run_id": run_id,
                    "experiment": experiment_name,
                    "llm_context_mode": context_mode,
                    "api_replicate_index": int(api_replicate_index),
                    "fold_index": int(repeat_meta["fold_index"]),
                    "packet_id": int(row["packet_id"]),
                    "session_id": int(row["session_id"]),
                    "dataset_id": int(row["dataset_id"]),
                    "ground_truth": int(row["is_malicious"]),
                    "manifest_hash": manifest.get("manifest_hash"),
                    "cohort_content_hash": manifest.get("cohort_content_hash"),
                    "model_input_content_hash": manifest.get(
                        "model_input_content_hash"
                    ),
                    "database_extraction_fingerprint": database_extraction_fingerprint,
                    "system_prompt_hash": hashlib.sha256(
                        sys_prompt.encode("utf-8")
                    ).hexdigest(),
                    "user_prompt_hash": hashlib.sha256(
                        user_prompt.encode("utf-8")
                    ).hexdigest(),
                    "requested_provider": str(provider).strip().lower(),
                    "requested_model": str(client.model),
                    **_packet_prefix_metadata(row),
                }
                response = _take_recovery_response(
                    recovery_events, recovery_expected
                )
                recovered = response is not None
                if response is None:
                    prior_attempt_history = _take_recovery_attempt_history(
                        recovery_events, recovery_expected
                    )
                    response = classify_with_interruption_journal(
                        stage_record_type="validation_api_attempt",
                        recovery_expected=recovery_expected,
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        prior_attempt_history=prior_attempt_history,
                    )
                pos_score = _positive_score_from_llm_response(response)
                if not recovered:
                    _append_call_journal(
                        call_journal_path,
                        {
                        "record_type": "validation_api_attempt",
                        "run_id": run_id,
                        "experiment": experiment_name,
                        "llm_context_mode": context_mode,
                        "api_replicate_index": int(api_replicate_index),
                        "repeat_index": repeat_index,
                        "fold_index": int(repeat_meta["fold_index"]),
                        "split_mode": manifest["split_mode"],
                        "manifest_hash": manifest.get("manifest_hash"),
                        "cohort_content_hash": manifest.get("cohort_content_hash"),
                        "model_input_content_hash": manifest.get(
                            "model_input_content_hash"
                        ),
                        "database_extraction_fingerprint": database_extraction_fingerprint,
                        "feature_set": feature_set,
                        "sample_unit": sample_unit,
                        "window_seconds": _json_scalar(row.get("window_seconds")),
                        **_packet_prefix_metadata(row),
                        "evaluation_mode": evaluation_mode,
                        **memory_metadata,
                        "packet_id": int(row["packet_id"]),
                        "session_id": int(row["session_id"]),
                        "dataset_id": int(row["dataset_id"]),
                        "ground_truth": int(row["is_malicious"]),
                        "raw_prediction": int(response.get("prediction", -1)),
                        "confidence": float(response.get("confidence", 0.0)),
                        "positive_score": pos_score,
                        "invalid_output_reason": response.get("invalid_output_reason"),
                        "attempt_history": response.get("attempt_history", []),
                        "requested_provider": str(provider).strip().lower(),
                        "requested_model": str(client.model),
                        "model": response.get("provider_model"),
                        "api_path": response.get("api_path"),
                        "provider_request_id": response.get("provider_request_id"),
                        "provider_stop_reason": response.get("provider_stop_reason"),
                        "http_attempts_for_decision": response.get(
                            "http_attempts_for_decision"
                        ),
                        "requested_reasoning_effort": response.get(
                            "requested_reasoning_effort"
                        ),
                        "requested_text_verbosity": response.get(
                            "requested_text_verbosity"
                        ),
                        "requested_anthropic_effort": response.get(
                            "requested_anthropic_effort"
                        ),
                        "requested_anthropic_thinking": response.get(
                            "requested_anthropic_thinking"
                        ),
                        **_openrouter_response_provenance(response),
                        "requested_response_format": response.get(
                            "requested_response_format"
                        ),
                        "classification_label_vocabulary": response.get(
                            "classification_label_vocabulary"
                        ),
                        "requested_max_output_tokens": response.get(
                            "requested_max_output_tokens"
                        ),
                        "requested_requests_per_minute": response.get(
                            "requested_requests_per_minute"
                        ),
                        "tokens": int(response.get("tokens", 0)),
                        "latency_ms": float(response.get("latency_ms", 0.0)),
                        **_llm_response_accounting(response),
                        "system_prompt": sys_prompt,
                        "user_prompt": user_prompt,
                        "system_prompt_hash": hashlib.sha256(
                            sys_prompt.encode("utf-8")
                        ).hexdigest(),
                        "user_prompt_hash": hashlib.sha256(
                            user_prompt.encode("utf-8")
                        ).hexdigest(),
                        "raw_response": str(response.get("raw_response", "")),
                        "reasoning": str(response.get("reasoning", "")),
                        "queried_at_utc": response.get("queried_at_utc"),
                        "calibration_status": "pending_until_fold_validation_complete",
                        },
                    )
                note_call("validation", recovered=recovered)
                validation_records.append(
                    (row, response, pos_score, sys_prompt, user_prompt)
                )
                if pos_score is None:
                    continue
                val_scores.append(float(pos_score))
                val_labels.append(int(row["is_malicious"]))
            validation_valid_count = int(len(val_scores))
            validation_invalid_count = int(len(validation_df) - len(val_scores))
            validation_invalid_rate = float(
                validation_invalid_count / max(len(validation_df), 1)
            )
            validation_valid_support_0 = int(sum(label == 0 for label in val_labels))
            validation_valid_support_1 = int(sum(label == 1 for label in val_labels))
            validation_negative_count = validation_valid_support_0
            minimum_resolvable_validation_fpr = float(
                1.0 / max(validation_negative_count, 1)
            )
            if len(set(val_labels)) < 2:
                selected_threshold = float(
                    SESSION_CONFIG.get("llm_calibration_fallback_threshold", 0.5)
                )
                threshold_metric = None
                threshold_metric_score = None
                threshold_strategy = "fixed_0.5_fallback_insufficient_valid_calibration"
                validation_fpr = None
                validation_max_fpr_constraint = float(
                    SESSION_CONFIG["deployment_max_validation_fpr"]
                )
                calibration_status = "fallback_insufficient_valid_calibration_classes"
                print(
                    "  [CALIBRATION FALLBACK] Terminal invalid validation outputs left "
                    f"valid class support 0/1={validation_valid_support_0}/"
                    f"{validation_valid_support_1}; using the predeclared "
                    f"threshold={selected_threshold:.3f} and retaining all failures.",
                    flush=True,
                )
            else:
                selected_threshold, threshold_metrics = _select_threshold_from_validation(
                    np.asarray(val_labels, dtype=int),
                    np.asarray(val_scores, dtype=float),
                )
                threshold_metric = str(threshold_metrics["threshold_metric"])
                threshold_metric_score = float(threshold_metrics["threshold_metric_score"])
                threshold_strategy = str(threshold_metrics["threshold_strategy"])
                validation_fpr = float(threshold_metrics["validation_fpr"])
                validation_max_fpr_constraint = float(
                    threshold_metrics["validation_max_fpr_constraint"]
                )
                calibration_status = (
                    "fit_on_all_validation_rows"
                    if validation_invalid_count == 0
                    else "fit_on_valid_validation_rows_terminal_invalids_excluded"
                )
            if minimum_resolvable_validation_fpr > validation_max_fpr_constraint:
                print(
                    "  [RESOLUTION WARNING] The budgeted validation subset has "
                    f"{validation_negative_count} negatives, so its smallest non-zero "
                    f"FPR={minimum_resolvable_validation_fpr:.4f} exceeds the configured "
                    f"ceiling={validation_max_fpr_constraint:.4f}.",
                    flush=True,
                )
            for row, response, pos_score, sys_prompt, user_prompt in validation_records:
                llm_rows.append(
                    {
                        "record_type": "validation_prediction",
                        "experiment": experiment_name,
                        "run_id": run_id,
                        "api_replicate_index": int(api_replicate_index),
                        "repeat_index": repeat_index,
                        "fold_index": int(repeat_meta["fold_index"]),
                        "partition_identity_hash": repeat_meta.get(
                            "partition_identity_hash"
                        ),
                        "split_mode": manifest["split_mode"],
                        "manifest_hash": manifest.get("manifest_hash"),
                        "cohort_content_hash": manifest.get("cohort_content_hash"),
                        "model_input_content_hash": manifest.get(
                            "model_input_content_hash"
                        ),
                        "database_extraction_fingerprint": database_extraction_fingerprint,
                        "include_censored": bool(
                            (manifest.get("eligibility") or {}).get(
                                "include_censored", False
                            )
                        ),
                        "suite": "session_llm" if model_override is None else "session_finetune_eval",
                        **_pipeline_phase_metadata(sample_unit),
                        "feature_set": feature_set,
                        "sample_unit": sample_unit,
                        "window_seconds": _json_scalar(row.get("window_seconds")),
                        **_packet_prefix_metadata(row),
                        "evaluation_mode": evaluation_mode,
                        "evaluation_sampling_protocol": sampling_protocol,
                        "full_validation_positive_rate": float(
                            _validation_df["is_malicious"].astype(int).mean()
                        ),
                        "budgeted_validation_positive_rate": float(
                            validation_df["is_malicious"].astype(int).mean()
                        ),
                        "validation_negative_count": validation_negative_count,
                        "validation_valid_count": validation_valid_count,
                        "validation_invalid_count": validation_invalid_count,
                        "validation_invalid_rate": validation_invalid_rate,
                        "validation_valid_support_0": validation_valid_support_0,
                        "validation_valid_support_1": validation_valid_support_1,
                        "calibration_included": pos_score is not None,
                        "calibration_status": calibration_status,
                        "minimum_resolvable_validation_fpr": (
                            minimum_resolvable_validation_fpr
                        ),
                        **memory_metadata,
                        "selected_threshold": float(selected_threshold),
                        "threshold_strategy": threshold_strategy,
                        "validation_fpr": validation_fpr,
                        "validation_max_fpr_constraint": validation_max_fpr_constraint,
                        "positive_score": None if pos_score is None else float(pos_score),
                        "raw_prediction": int(response.get("prediction", -1)),
                        "packet_id": int(row["packet_id"]),
                        "session_id": int(row["session_id"]),
                        "dataset_id": int(row["dataset_id"]),
                        "ground_truth": int(row["is_malicious"]),
                        "prediction": int(response.get("prediction", -1)),
                        "confidence": float(response.get("confidence", 0.0)),
                        "reasoning": str(response.get("reasoning", "")),
                        "invalid_output_reason": response.get("invalid_output_reason"),
                        "attempt_history": response.get("attempt_history", []),
                        "tokens": int(response.get("tokens", 0)),
                        "latency_ms": float(response.get("latency_ms", 0.0)),
                        **_llm_response_accounting(response),
                        "requested_provider": str(provider).strip().lower(),
                        "requested_model": str(client.model),
                        "model": response.get("provider_model"),
                        "api_path": response.get("api_path"),
                        "provider_request_id": response.get("provider_request_id"),
                        "provider_stop_reason": response.get("provider_stop_reason"),
                        "http_attempts_for_decision": response.get("http_attempts_for_decision"),
                        "throttle_wait_seconds_before_final_attempt": response.get(
                            "throttle_wait_seconds_before_final_attempt"
                        ),
                        "requested_requests_per_minute": response.get(
                            "requested_requests_per_minute"
                        ),
                        "requested_reasoning_effort": response.get("requested_reasoning_effort"),
                        "requested_text_verbosity": response.get("requested_text_verbosity"),
                        "requested_response_format": response.get("requested_response_format"),
                        "classification_label_vocabulary": response.get(
                            "classification_label_vocabulary"
                        ),
                        "requested_anthropic_effort": response.get("requested_anthropic_effort"),
                        "requested_anthropic_thinking": response.get("requested_anthropic_thinking"),
                        **_openrouter_response_provenance(response),
                        "requested_max_output_tokens": response.get("requested_max_output_tokens"),
                        "system_prompt": sys_prompt,
                        "user_prompt": user_prompt,
                        "system_prompt_hash": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
                        "user_prompt_hash": hashlib.sha256(user_prompt.encode("utf-8")).hexdigest(),
                        "raw_response": str(response.get("raw_response", "")),
                        "queried_at_utc": response.get("queried_at_utc"),
                    }
                )
            eval_df = _sample_eval_subset(test_df, deployment_test_limit, repeat_seed + 31, mode)
        else:
            raise ValueError(f"Unknown Session evaluation_mode={evaluation_mode!r}")

        if sample_unit == "packet_prefix":
            eval_df = _deterministic_llm_decision_order(
                eval_df,
                repeat_index=repeat_index,
                api_replicate_index=api_replicate_index,
            )

        print(
            f"  Repeat {repeat_number}/{len(materialized)} "
            f"(index={repeat_index}) test_samples={len(eval_df)} "
            f"test_positive_metadata={_malicious_family_counts(eval_df) or 'none'}",
            flush=True,
        )
        for row in eval_df.to_dict("records"):
            sys_prompt = build_system_prompt(feature_set, sample_unit)
            user_prompt = build_user_prompt(row)
            if memory_context:
                user_prompt = memory_context + "\n\nHeld-out test sample:\n" + user_prompt
            recovery_expected = {
                "record_type": "test_api_attempt",
                "run_id": run_id,
                "experiment": experiment_name,
                "llm_context_mode": context_mode,
                "api_replicate_index": int(api_replicate_index),
                "fold_index": int(repeat_meta["fold_index"]),
                "packet_id": int(row["packet_id"]),
                "session_id": int(row["session_id"]),
                "dataset_id": int(row["dataset_id"]),
                "ground_truth": int(row["is_malicious"]),
                "manifest_hash": manifest.get("manifest_hash"),
                "cohort_content_hash": manifest.get("cohort_content_hash"),
                "model_input_content_hash": manifest.get(
                    "model_input_content_hash"
                ),
                "database_extraction_fingerprint": database_extraction_fingerprint,
                "system_prompt_hash": hashlib.sha256(
                    sys_prompt.encode("utf-8")
                ).hexdigest(),
                "user_prompt_hash": hashlib.sha256(
                    user_prompt.encode("utf-8")
                ).hexdigest(),
                "requested_provider": str(provider).strip().lower(),
                "requested_model": str(client.model),
                **_packet_prefix_metadata(row),
                **_decision_execution_metadata(row),
                **condition_execution_metadata,
                "balanced_parent_subset_hash": balanced_parent_subset_hash,
            }
            response = _take_recovery_response(recovery_events, recovery_expected)
            recovered = response is not None
            if response is None:
                prior_attempt_history = _take_recovery_attempt_history(
                    recovery_events, recovery_expected
                )
                response = classify_with_interruption_journal(
                    stage_record_type="test_api_attempt",
                    recovery_expected=recovery_expected,
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    prior_attempt_history=prior_attempt_history,
                )
            final_prediction = int(response.get("prediction", -1))
            positive_score = _positive_score_from_llm_response(response)
            if mode == "deployment" and positive_score is not None:
                final_prediction = 1 if positive_score >= float(selected_threshold) else 0
            test_result_row = {
                    "record_type": "test_prediction",
                    "experiment": experiment_name,
                    "run_id": run_id,
                    "api_replicate_index": int(api_replicate_index),
                    "repeat_index": repeat_index,
                    "fold_index": int(repeat_meta["fold_index"]),
                    "split_mode": manifest["split_mode"],
                    "manifest_hash": manifest.get("manifest_hash"),
                    "cohort_content_hash": manifest.get("cohort_content_hash"),
                    "model_input_content_hash": manifest.get(
                        "model_input_content_hash"
                    ),
                    "database_extraction_fingerprint": database_extraction_fingerprint,
                    "include_censored": bool(
                        (manifest.get("eligibility") or {}).get(
                            "include_censored", False
                        )
                    ),
                    "held_out_malware_capture_id": repeat_meta.get(
                        "held_out_malware_capture_id"
                    ),
                    "held_out_malware_family": repeat_meta.get(
                        "held_out_malware_family"
                    ),
                    "held_out_scenario_metadata_name": repeat_meta.get(
                        "held_out_scenario_metadata_name"
                    ),
                    "partition_identity_hash": repeat_meta.get(
                        "partition_identity_hash"
                    ),
                    "test_capture_ids": repeat_meta["test_capture_ids"],
                    "test_support": repeat_meta["test"],
                    "suite": "session_llm" if model_override is None else "session_finetune_eval",
                    **_pipeline_phase_metadata(sample_unit),
                    "feature_set": feature_set,
                    "sample_unit": sample_unit,
                    "window_seconds": _json_scalar(row.get("window_seconds")),
                    **_packet_prefix_metadata(row),
                    **_decision_execution_metadata(row),
                    **condition_execution_metadata,
                    "evaluation_mode": evaluation_mode,
                    "evaluation_sampling_protocol": sampling_protocol,
                    "balanced_parent_subset_hash": balanced_parent_subset_hash,
                    **memory_metadata,
                    "selected_threshold": (
                        None
                        if selected_threshold is None
                        else float(selected_threshold)
                    ),
                    "threshold_metric": threshold_metric,
                    "threshold_metric_score": threshold_metric_score,
                    "threshold_strategy": threshold_strategy,
                    "validation_fpr": validation_fpr,
                    "validation_max_fpr_constraint": validation_max_fpr_constraint,
                    "validation_negative_count": validation_negative_count,
                    "validation_valid_count": validation_valid_count,
                    "validation_invalid_count": validation_invalid_count,
                    "validation_invalid_rate": validation_invalid_rate,
                    "validation_valid_support_0": validation_valid_support_0,
                    "validation_valid_support_1": validation_valid_support_1,
                    "calibration_status": calibration_status,
                    "minimum_resolvable_validation_fpr": (
                        minimum_resolvable_validation_fpr
                    ),
                    "full_test_positive_rate": float(repeat_meta["test"]["positive_rate"]),
                    "budgeted_test_positive_rate": float(
                        eval_df["is_malicious"].astype(int).mean()
                    ),
                    "positive_score": None if positive_score is None else float(positive_score),
                    "raw_prediction": int(response.get("prediction", -1)),
                    "packet_id": int(row["packet_id"]),
                    "session_id": int(row["session_id"]),
                    "dataset_id": int(row["dataset_id"]),
                    "malware_family": str(
                        row.get("malware_family") or "policy_negative"
                    ),
                    "ground_truth": int(row["is_malicious"]),
                    "prediction": final_prediction,
                    "confidence": float(response.get("confidence", 0.0)),
                    "reasoning": str(response.get("reasoning", "")),
                    "invalid_output_reason": response.get("invalid_output_reason"),
                    "attempt_history": response.get("attempt_history", []),
                    "tokens": int(response.get("tokens", 0)),
                    "latency_ms": float(response.get("latency_ms", 0.0)),
                    **_llm_response_accounting(response),
                    "requested_provider": str(provider).strip().lower(),
                    "requested_model": str(client.model),
                    "model": response.get("provider_model"),
                    "api_path": response.get("api_path"),
                    "provider_request_id": response.get("provider_request_id"),
                    "provider_stop_reason": response.get("provider_stop_reason"),
                    "http_attempts_for_decision": response.get("http_attempts_for_decision"),
                    "throttle_wait_seconds_before_final_attempt": response.get(
                        "throttle_wait_seconds_before_final_attempt"
                    ),
                    "requested_requests_per_minute": response.get(
                        "requested_requests_per_minute"
                    ),
                    "requested_reasoning_effort": response.get("requested_reasoning_effort"),
                    "requested_text_verbosity": response.get("requested_text_verbosity"),
                    "requested_response_format": response.get("requested_response_format"),
                    "classification_label_vocabulary": response.get(
                        "classification_label_vocabulary"
                    ),
                    "requested_anthropic_effort": response.get("requested_anthropic_effort"),
                    "requested_anthropic_thinking": response.get("requested_anthropic_thinking"),
                    **_openrouter_response_provenance(response),
                    "requested_max_output_tokens": response.get("requested_max_output_tokens"),
                    "system_prompt": sys_prompt,
                    "user_prompt": user_prompt,
                    "system_prompt_hash": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
                    "user_prompt_hash": hashlib.sha256(user_prompt.encode("utf-8")).hexdigest(),
                    "raw_response": str(response.get("raw_response", "")),
                    "queried_at_utc": response.get("queried_at_utc"),
                }
            if not recovered:
                _append_call_journal(
                    call_journal_path,
                    {**test_result_row, "record_type": "test_api_attempt"},
                )
            llm_rows.append(test_result_row)
            note_call("test", recovered=recovered)
    if summarise_results:
        llm_rows.extend(_summarise_llm_rows(llm_rows, experiment_name))
    print(
        f"Completed {experiment_name}: decisions={call_counter}, "
        f"recovered={recovered_call_counter}, new_http_attempts={client.total_http_attempts}, "
        f"tokens={client.total_tokens}, rows={len(llm_rows)}",
        flush=True,
    )
    return llm_rows


def _default_specs(
    evaluation_mode: str,
    split_mode: str,
    include_censored: bool = False,
    allow_capped_sensitivity: bool = False,
) -> tuple[list[SessionDatasetSpec], list[SessionDatasetSpec], SessionDatasetSpec]:
    group_by = "capture"
    session_size = int(SESSION_CONFIG.get("session_sample_size", 6000))
    packet_size = int(SESSION_CONFIG.get("packet_ablation_sample_size", 3000))
    llm_specs: list[SessionDatasetSpec] = []
    local_specs: list[SessionDatasetSpec] = []
    for feature_set in SESSION_CONFIG.get("feature_sets", ["minimal", "mercury", "combined"]):
        local_specs.append(
            SessionDatasetSpec(
                sample_unit="session_sequence",
                feature_set=feature_set,
                group_by=group_by,
                sample_size=session_size,
                evaluation_mode=evaluation_mode,
                split_mode=split_mode,
                include_censored=include_censored,
                allow_capped_sensitivity=allow_capped_sensitivity,
            )
        )
        llm_specs.append(
            SessionDatasetSpec(
                sample_unit="session_sequence",
                feature_set=feature_set,
                group_by=group_by,
                sample_size=session_size,
                evaluation_mode=evaluation_mode,
                split_mode=split_mode,
                include_censored=include_censored,
                allow_capped_sensitivity=allow_capped_sensitivity,
            )
        )
        for window_seconds in SESSION_CONFIG.get("behavior_window_seconds", [5.0]):
            spec = SessionDatasetSpec(
                sample_unit="behavior_window",
                feature_set=feature_set,
                group_by=group_by,
                sample_size=session_size,
                evaluation_mode=evaluation_mode,
                window_seconds=float(window_seconds),
                split_mode=split_mode,
                include_censored=include_censored,
                allow_capped_sensitivity=allow_capped_sensitivity,
            )
            local_specs.append(spec)
            llm_specs.append(spec)

        if SESSION_CONFIG.get("include_packet_ablation", True):
            packet_spec = SessionDatasetSpec(
                sample_unit="packet_ablation",
                feature_set=feature_set,
                group_by=group_by,
                sample_size=packet_size,
                evaluation_mode=evaluation_mode,
                split_mode=split_mode,
                include_censored=include_censored,
                allow_capped_sensitivity=allow_capped_sensitivity,
            )
            local_specs.append(packet_spec)
            llm_specs.append(packet_spec)

    finetune_sample_unit = str(
        SESSION_CONFIG.get("finetune_sample_unit", "behavior_window")
    )
    finetune_spec = SessionDatasetSpec(
        sample_unit=finetune_sample_unit,
        feature_set=str(SESSION_CONFIG.get("default_feature_set", "combined")),
        group_by=group_by,
        sample_size=session_size,
        evaluation_mode=evaluation_mode,
        window_seconds=(
            float(SESSION_CONFIG.get("finetune_window_seconds", 5.0))
            if finetune_sample_unit == "behavior_window"
            else None
        ),
        split_mode=split_mode,
        include_censored=include_censored,
        allow_capped_sensitivity=allow_capped_sensitivity,
    )
    return local_specs, llm_specs, finetune_spec


def _corrected_4e_specs(
    evaluation_mode: str,
    split_mode: str,
    config: SessionLLMRunConfig,
) -> list[SessionDatasetSpec]:
    """Return the isolated, corrected bounded record-prefix cells."""
    if str(evaluation_mode).strip().lower() != "balanced":
        raise ValueError("corrected_4e supports balanced evaluation only")
    if str(split_mode).strip().lower() != SOURCE_BALANCED_5FOLD:
        raise ValueError("corrected_4e requires source_balanced_5fold")
    budgets = config.packet_prefix_budgets or [5, 10, 20, 50]
    if not budgets:
        raise ValueError("corrected_4e requires at least one packet-prefix budget")
    policy = str(
        config.packet_prefix_observation_policy
        or "up_to_n_or_extracted_record_end"
    )
    session_size = int(SESSION_CONFIG.get("session_sample_size", 6000))
    return [
        SessionDatasetSpec(
            sample_unit="packet_prefix",
            feature_set="minimal",
            group_by="capture",
            sample_size=session_size,
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
            prefix_packets=int(prefix_packets),
            prefix_observation_policy=policy,
            include_censored=False,
            allow_capped_sensitivity=False,
        )
        for prefix_packets in budgets
    ]


def _validate_corrected_4e_inputs(
    prepared: list[tuple[SessionDatasetSpec, pd.DataFrame, dict, Path]],
    *,
    balanced_samples_per_fold: int,
    balanced_parent_samples_per_fold: int | None,
    family_stratified: bool,
) -> None:
    """Fail closed on cohort, fold, or nested-prefix drift before paid calls."""
    if not prepared:
        raise RuntimeError("corrected_4e prepared no prefix conditions")
    ordered = sorted(prepared, key=lambda item: int(item[0].prefix_packets or 0))
    expected_budgets = [int(item[0].prefix_packets or 0) for item in ordered]
    if expected_budgets != sorted(set(expected_budgets)):
        raise RuntimeError("corrected_4e packet-prefix budgets are not unique")

    reference_spec, reference_df, reference_manifest, _ = ordered[0]
    identity_columns = ["packet_id", "session_id", "dataset_id", "is_malicious"]
    reference_identity = reference_df[identity_columns].sort_values("packet_id").reset_index(
        drop=True
    )
    reference_fold_ids = [
        {
            partition: list(fold[f"{partition}_sample_ids"])
            for partition in ("train", "validation", "test")
        }
        for fold in reference_manifest["folds"]
    ]
    reference_fingerprint = _manifest_extraction_fingerprint(reference_manifest)
    by_budget = {
        int(reference_spec.prefix_packets or 0): reference_df.set_index("packet_id")
    }
    for spec, dataset, manifest, _manifest_path in ordered[1:]:
        observed_identity = dataset[identity_columns].sort_values("packet_id").reset_index(
            drop=True
        )
        if not observed_identity.equals(reference_identity):
            raise RuntimeError(
                "corrected_4e prefix conditions do not contain the same frozen cohort"
            )
        fold_ids = [
            {
                partition: list(fold[f"{partition}_sample_ids"])
                for partition in ("train", "validation", "test")
            }
            for fold in manifest["folds"]
        ]
        if fold_ids != reference_fold_ids:
            raise RuntimeError(
                "corrected_4e prefix conditions do not share identical frozen folds"
            )
        if _manifest_extraction_fingerprint(manifest) != reference_fingerprint:
            raise RuntimeError("corrected_4e manifests mix database extractions")
        by_budget[int(spec.prefix_packets or 0)] = dataset.set_index("packet_id")

    for budget, indexed in sorted(by_budget.items()):
        for packet_id, row in indexed.iterrows():
            source_count = int(row["source_session_packet_count"])
            observed_count = int(row["observed_packet_count"])
            if observed_count != min(int(budget), source_count):
                raise RuntimeError(
                    f"corrected_4e observed-count mismatch for sample={packet_id}, "
                    f"budget={budget}"
                )
            if bool(row.get("extracted_record_ended_before_budget")) != (
                source_count < int(budget)
            ):
                raise RuntimeError(
                    "corrected_4e extracted-record-end metadata is inconsistent "
                    f"for sample={packet_id}, budget={budget}"
                )
            payload = json.loads(str(row["sequence_json"]))
            expected_payload_keys = {
                "observation",
                "feature_set",
                "feature_names",
                "observed_packet_count",
                "packets",
            }
            if set(payload) != expected_payload_keys:
                raise RuntimeError(
                    "corrected_4e model input has an unexpected payload schema"
                )
            if (
                payload.get("observation") != "ordered_initial_packet_rows"
                or payload.get("feature_set") != "minimal"
                or payload.get("feature_names")
                != [
                    "packet_size",
                    "payload_size",
                    "payload_ratio",
                    "ratio_to_prev",
                    "time_diff",
                ]
            ):
                raise RuntimeError(
                    "corrected_4e model input has the wrong observation schema"
                )
            if int(payload.get("observed_packet_count", -1)) != observed_count:
                raise RuntimeError("corrected_4e serialized observed count is inconsistent")
            packets = payload.get("packets")
            if not isinstance(packets, list) or len(packets) != observed_count:
                raise RuntimeError("corrected_4e serialized packet-row count is inconsistent")
            if any(
                not isinstance(packet, list)
                or len(packet) != 5
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in packet
                )
                for packet in packets
            ):
                raise RuntimeError(
                    "corrected_4e model input contains an invalid packet row"
                )
            forbidden = {
                "dataset_id", "capture", "malware_family", "is_malicious",
                "label", "source_session_packet_count", "prefix_packets",
                "record_closed_before_budget",
                "extracted_record_ended_before_budget",
            }
            if forbidden & set(payload):
                raise RuntimeError(
                    "corrected_4e model input exposes forbidden provenance or future length"
                )

    sorted_budgets = sorted(by_budget)
    for lower, upper in zip(sorted_budgets, sorted_budgets[1:]):
        left = by_budget[lower]
        right = by_budget[upper]
        for packet_id in left.index:
            left_payload = json.loads(str(left.at[packet_id, "sequence_json"]))
            right_payload = json.loads(str(right.at[packet_id, "sequence_json"]))
            left_packets = left_payload["packets"]
            right_packets = right_payload["packets"]
            if right_packets[: len(left_packets)] != left_packets:
                raise RuntimeError(
                    f"corrected_4e prefixes are not nested for sample={packet_id}, "
                    f"{lower}->{upper}"
                )
            if len(left_packets) == len(right_packets) and str(
                left.at[packet_id, "sequence_json"]
            ) != str(right.at[packet_id, "sequence_json"]):
                raise RuntimeError(
                    "Saturated corrected_4e evidence changed across larger budgets"
                )

    reference_selected: dict[int, list[int]] | None = None
    for _spec, dataset, manifest, _manifest_path in ordered:
        selected_by_fold: dict[int, list[int]] = {}
        for repeat_meta, _train_df, _validation_df, test_df in materialize_session_splits(
            dataset, manifest
        ):
            repeat_index = int(repeat_meta["repeat_index"])
            repeat_seed = int(ML_CONFIG["random_state"]) + repeat_index * 1000
            parent_df = test_df
            if balanced_parent_samples_per_fold is not None:
                parent_df = _sample_eval_subset(
                    test_df,
                    int(balanced_parent_samples_per_fold),
                    repeat_seed,
                    "balanced",
                    family_stratified=family_stratified,
                )
            selected = _sample_eval_subset(
                parent_df,
                int(balanced_samples_per_fold),
                repeat_seed + (4001 if balanced_parent_samples_per_fold is not None else 0),
                "balanced",
                family_stratified=family_stratified,
            )
            support = selected["is_malicious"].astype(int).value_counts().to_dict()
            if len(selected) != int(balanced_samples_per_fold) or support != {
                0: int(balanced_samples_per_fold) // 2,
                1: int(balanced_samples_per_fold) // 2,
            }:
                raise RuntimeError(
                    "corrected_4e did not resolve an exact balanced per-fold subset"
                )
            selected_by_fold[repeat_index] = sorted(
                selected["packet_id"].astype(int).tolist()
            )
        if reference_selected is None:
            reference_selected = selected_by_fold
        elif selected_by_fold != reference_selected:
            raise RuntimeError(
                "corrected_4e budgeted test IDs differ across packet budgets"
            )


def _spec_name(spec: SessionDatasetSpec) -> str:
    bits = [spec.sample_unit, spec.feature_set, spec.split_mode, spec.evaluation_mode]
    if spec.window_seconds is not None:
        bits.append(f"{str(spec.window_seconds).replace('.', 'p')}s")
    if spec.prefix_packets is not None:
        bits.append(f"upto{int(spec.prefix_packets)}pkt")
    if spec.prefix_observation_policy is not None:
        bits.append(str(spec.prefix_observation_policy))
    return "Session_" + "_".join(bits)


def _requested_llm_context_modes(mode: str) -> list[str]:
    normalized = str(mode).strip().lower()
    if normalized == "both":
        return ["blind", "memory"]
    if normalized in {"blind", "memory"}:
        return [normalized]
    raise ValueError(f"Unknown llm_context_mode={mode!r}")


def _counterbalanced_context_order(
    context_modes: list[str], api_replicate_index: int
) -> list[str]:
    """Alternate block order across same-input API replicate indices."""
    configured = list(context_modes)
    return configured if int(api_replicate_index) % 2 == 0 else list(reversed(configured))


def _counterbalanced_prefix_order(
    specs: list[SessionDatasetSpec], api_replicate_index: int
) -> list[SessionDatasetSpec]:
    """Use rotated balanced-Latin rows so packet budget is not time-fixed."""
    ordered = sorted(specs, key=lambda spec: int(spec.prefix_packets or 0))
    if len(ordered) <= 1:
        return ordered
    count = len(ordered)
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
    return [ordered[(index + rotation) % count] for index in base_indices]


def _deterministic_llm_decision_order(
    frame: pd.DataFrame,
    *,
    repeat_index: int,
    api_replicate_index: int,
) -> pd.DataFrame:
    """Hash-rank fixed membership without using labels or capture metadata."""
    work = frame.copy()
    work["_decision_order_rank"] = [
        hashlib.sha256(
            (
                "corrected_llm_decision_order_v1|"
                f"{int(ML_CONFIG['random_state'])}|{int(repeat_index)}|"
                f"{int(api_replicate_index)}|{int(packet_id)}"
            ).encode("utf-8")
        ).hexdigest()
        for packet_id in work["packet_id"].astype(int).tolist()
    ]
    work = work.sort_values(
        ["_decision_order_rank", "packet_id"], kind="mergesort"
    ).reset_index(drop=True)
    ordered_ids = work["packet_id"].astype(int).tolist()
    order_hash = hashlib.sha256(
        json.dumps(ordered_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    work["decision_order_index"] = np.arange(len(work), dtype=int)
    work["decision_order_sha256"] = order_hash
    return work.drop(columns=["_decision_order_rank"])


def write_session_report(
    local_results: list[dict],
    llm_results: list[dict],
    finetune_metadata: dict | None,
    output_path: Path,
    *,
    evaluation_mode: str,
) -> None:
    title = (
        "Session Balanced Comparison Report"
        if evaluation_mode == "balanced"
        else "Session Deployment Report"
    )
    lines = [
        f"# {title}",
        "",
        "Local median [IQR] and min--max values describe the five held-out-capture "
        "folds. LLM summary dispersion describes complete same-input API replicates; "
        "the separate LLM fold table exposes capture heterogeneity within each "
        "replicate. These descriptive quantities are not population confidence intervals.",
        "",
    ]

    def dispersion(row: dict, metric: str) -> str:
        return (
            f"{row.get(f'{metric}_median', row.get(metric, 0)):.4f} "
            f"[{row.get(f'{metric}_q1', row.get(metric, 0)):.4f}, "
            f"{row.get(f'{metric}_q3', row.get(metric, 0)):.4f}]; "
            f"{row.get(f'{metric}_min', row.get(metric, 0)):.4f}--"
            f"{row.get(f'{metric}_max', row.get(metric, 0)):.4f}"
        )

    local_summary = [r for r in local_results if r.get("record_type") == "summary"]
    if local_summary:
        rows = []
        for row in local_summary:
            rows.append(
                [
                    row["experiment"],
                    row["algorithm"],
                    dispersion(row, "accuracy"),
                    dispersion(row, "f1_1"),
                    f"{row.get('samples_per_second', 0):.1f}",
                ]
            )
        lines.extend(
            [
                "## Local Baselines",
                "",
                tabulate(
                    rows,
                    headers=[
                        "Experiment", "Model", "Fold accuracy median [IQR]; min--max",
                        "Fold F1(positive) median [IQR]; min--max", "Samples/s"
                    ],
                    tablefmt="github",
                ),
                "",
            ]
        )

    local_folds = [r for r in local_results if r.get("record_type") == "repeat"]
    if local_folds:
        lines.extend(
            [
                "## Local Held-Out-Capture / Scenario-Metadata Folds",
                "",
                tabulate(
                    [
                        [
                            row["experiment"],
                            row["algorithm"],
                            row.get("fold_index"),
                            row.get("held_out_scenario_metadata_name")
                            or row.get("held_out_malware_family")
                            or "seen-capture temporal",
                            row.get("test_support", {}).get("support_0"),
                            row.get("test_support", {}).get("support_1"),
                            f"{row.get('test_positive_rate', 0):.4f}",
                            f"{row.get('accuracy', 0):.4f}",
                            f"{row.get('f1_1', 0):.4f}",
                        ]
                        for row in local_folds
                    ],
                    headers=[
                        "Experiment", "Model", "Fold", "Held-out metadata name", "Test N0",
                        "Test N1", "Test positive rate", "Accuracy", "F1(positive)"
                    ],
                    tablefmt="github",
                ),
                "",
            ]
        )

    llm_summary = [r for r in llm_results if r.get("record_type") == "summary"]
    if llm_summary:
        rows = []
        for row in llm_summary:
            rows.append(
                [
                    row["experiment"],
                    row.get("llm_context_mode", "blind"),
                    row["model"],
                    dispersion(row, "accuracy"),
                    dispersion(row, "f1_1"),
                    f"{row.get('invalid_count', 0):.1f}",
                    f"{row.get('avg_latency_ms', 0):.1f}",
                    f"{row.get('avg_tokens', 0):.1f}",
                ]
            )
        lines.extend(
            [
                "## LLM Baselines",
                "",
                "Dispersion in this table is across complete designed API replicates, "
                "not across held-out captures.",
                "",
                tabulate(
                    rows,
                    headers=[
                        "Experiment",
                        "Context",
                        "Model",
                        "Replicate accuracy median [IQR]; min--max",
                        "Replicate F1(positive) median [IQR]; min--max",
                        "Invalid",
                        "Latency ms",
                        "Tokens",
                    ],
                    tablefmt="github",
                ),
                "",
            ]
        )
        expected_families = _expected_malware_families()
        if expected_families:
            coverage_rows = []
            for row in llm_summary:
                support = row.get("positive_scenario_support") or {}
                support = {str(family): int(count) for family, count in support.items()}
                missing = row.get("missing_positive_scenario_metadata_names")
                if missing is None:
                    missing = _missing_expected_families(support)
                coverage_rows.append(
                    [
                        row["experiment"],
                        row.get("llm_context_mode", "blind"),
                        int(len([count for count in support.values() if count > 0])),
                        int(sum(support.values())),
                        ", ".join(missing) if missing else "none",
                    ]
                )
            lines.extend(
                [
                    "## LLM Positive Scenario-Metadata Coverage Audit",
                    "",
                    tabulate(
                        coverage_rows,
                        headers=[
                            "Experiment",
                            "Context",
                            "Metadata names observed",
                            "Positive samples",
                            "Missing expected metadata names",
                        ],
                        tablefmt="github",
                    ),
                    "",
                ]
            )

    llm_folds = [
        row for row in llm_results if row.get("record_type") == "repeat_metrics"
    ]
    if llm_folds:
        lines.extend(
            [
                "## LLM Held-Out-Capture / Scenario-Metadata Folds",
                "",
                tabulate(
                    [
                        [
                            row["experiment"],
                            row.get("llm_context_mode"),
                            row.get("api_replicate_index"),
                            row.get("fold_index"),
                            row.get("held_out_scenario_metadata_name")
                            or row.get("held_out_malware_family")
                            or "seen-capture temporal",
                            row.get("test_support", {}).get("support_0"),
                            row.get("test_support", {}).get("support_1"),
                            row.get("test_support_0"),
                            row.get("test_support_1"),
                            f"{row.get('full_test_positive_rate', 0):.4f}",
                            f"{row.get('budgeted_test_positive_rate', 0):.4f}",
                            f"{row.get('accuracy', 0):.4f}",
                            f"{row.get('f1_1', 0):.4f}",
                        ]
                        for row in llm_folds
                    ],
                    headers=[
                        "Experiment", "Context", "API replicate", "Fold", "Held-out metadata name", "Full N0",
                        "Full N1", "Evaluated N0", "Evaluated N1", "Full positive rate",
                        "Evaluated positive rate", "Accuracy", "F1(positive)"
                    ],
                    tablefmt="github",
                ),
                "",
            ]
        )

    family_summary = [
        r
        for r in llm_results
        if r.get("record_type") == "positive_scenario_summary"
    ]
    if family_summary:
        rows = []
        for row in family_summary:
            rows.append(
                [
                    row["experiment"],
                    row.get("llm_context_mode", "blind"),
                    row.get("scenario_metadata_name", "Unknown"),
                    int(row.get("n_samples", 0)),
                    f"{row.get('policy_positive_recall', 0.0):.4f}",
                    int(row.get("invalid_count", 0)),
                ]
            )
        lines.extend(
            [
                "## LLM Positive Scenario-Metadata Coverage",
                "",
                tabulate(
                    rows,
                    headers=[
                        "Experiment",
                        "Context",
                        "Scenario metadata name",
                        "Samples",
                        "Policy-positive recall",
                        "Invalid",
                    ],
                    tablefmt="github",
                ),
                "",
            ]
        )

    unsupported = [
        row for row in local_results + llm_results
        if row.get("record_type") == "unsupported"
    ]
    if unsupported:
        lines.extend(
            [
                "## Unsupported Protocol Cells",
                "",
                tabulate(
                    [
                        [row["experiment"], row.get("suite"), row.get("reason")]
                        for row in unsupported
                    ],
                    headers=["Experiment", "Suite", "Fail-closed reason"],
                    tablefmt="github",
                ),
                "",
            ]
        )

    paired = [
        row for row in local_results + llm_results
        if row.get("record_type") == "paired_difference_summary"
    ]
    if paired:
        pair_rows = []
        for row in paired:
            delta = row.get("delta_accuracy") or {}
            pair_rows.append(
                [
                    row.get("comparison_type"),
                    f"{row.get('candidate')} - {row.get('reference')}",
                    row.get("algorithm") or row.get("model"),
                    row.get("sample_unit"),
                    int(row.get("n_pairs", 0)),
                    f"{delta.get('median', 0):.4f} "
                    f"[{delta.get('q1', 0):.4f}, {delta.get('q3', 0):.4f}]",
                ]
            )
        lines.extend(
            [
                "## Paired Differences",
                "",
                tabulate(
                    pair_rows,
                    headers=[
                        "Comparison", "Candidate - reference", "Model", "Sample unit",
                        "Pairs", "Accuracy delta median [IQR]"
                    ],
                    tablefmt="github",
                ),
                "",
            ]
        )

    if finetune_metadata:
        lines.extend(
            [
                "## Fine-Tune Corpus",
                "",
                f"- Sample unit: `{finetune_metadata.get('sample_unit')}`",
                f"- Feature set: `{finetune_metadata.get('feature_set')}`",
                f"- Train / validation / test: `{finetune_metadata.get('n_train')}` / "
                f"`{finetune_metadata.get('n_validation')}` / `{finetune_metadata.get('n_test')}`",
                f"- Metadata file: `{finetune_metadata.get('metadata_path')}`",
                "",
            ]
        )

    temporary_report = output_path.with_suffix(
        output_path.suffix + f".{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    with open(temporary_report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    temporary_report.replace(output_path)


def _load_existing_result_rows(
    path: Path,
    *,
    expected_split_mode: str,
) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    incompatible = [
        row for row in rows
        if row.get("split_mode") != expected_split_mode
    ]
    if incompatible:
        raise RuntimeError(
            f"Result artifact {path} contains {len(incompatible)} rows without the requested "
            f"split_mode={expected_split_mode}; refusing to mix protocols"
        )
    return rows


def _write_result_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(
        path.suffix + f".{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    tmp_path.replace(path)


def _refuse_existing_outputs(paths: list[Path], *, run_kind: str) -> None:
    existing = [path for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite an existing {run_kind} run ID; choose a new "
            f"--session-run-id. Existing artifacts={existing}"
        )


def _call_journal_event_id(row: dict) -> str:
    """Recompute the durable identity attached to one journal event."""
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
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _append_call_journal(path: Path | None, row: dict) -> None:
    """Durably append one paid-call audit event without rewriting prior rows."""
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    event = dict(row)
    if str(row.get("record_type")) in {
        "validation_api_attempt",
        "test_api_attempt",
    }:
        decision_identity = {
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
        event["decision_key"] = hashlib.sha256(
            json.dumps(
                decision_identity, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
    event["journal_event_id"] = _call_journal_event_id(event)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, separators=(",", ":"), ensure_ascii=False))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _call_decision_key(row: dict) -> str:
    record_type = str(row.get("record_type"))
    if record_type not in {"validation_api_attempt", "test_api_attempt"}:
        raise ValueError(f"Not a paid-call decision event: {record_type!r}")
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
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _wire_attempt_key(decision_key: str, attempt_index: int) -> str:
    """Bind one write-ahead wire attempt to its frozen logical decision."""
    index = int(attempt_index)
    if index <= 0:
        raise ValueError("Wire-attempt index must be positive")
    return hashlib.sha256(
        json.dumps(
            {"decision_key": str(decision_key), "attempt_index": index},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


class _LLMRecoveryState(dict):
    """Completed decisions plus resumable, nonterminal attempt histories."""

    def __init__(self, decisions: dict[str, dict], interruptions: dict[str, dict]):
        super().__init__(decisions)
        self.interruptions = dict(interruptions)

    def __bool__(self) -> bool:
        return dict.__len__(self) > 0 or bool(self.interruptions)


def _load_llm_recovery_journal(
    path: Path,
    *,
    expected_run_id: str,
    expected_run_signature: str,
    expected_wire_attempt_journal_schema_version: int | None = None,
) -> dict[str, dict]:
    """Load one append-only journal and reject ambiguous/selective recovery."""
    if not path.is_file():
        raise FileNotFoundError(
            f"--session-resume requires an existing call journal: {path}"
        )
    raw_bytes = path.read_bytes()
    raw_line_chunks = raw_bytes.splitlines(keepends=True)
    raw_lines = [chunk.rstrip(b"\r\n") for chunk in raw_line_chunks]
    nonempty_indices = [
        index for index, line in enumerate(raw_lines) if line.strip()
    ]
    last_nonempty_index = nonempty_indices[-1] if nonempty_indices else -1
    events: list[dict] = []
    truncated_crash_tail = False
    for index, line_bytes in enumerate(raw_lines):
        if not line_bytes.strip():
            continue
        try:
            line = line_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            if index == last_nonempty_index:
                print(
                    f"[RESUME] Removing incomplete UTF-8 final journal line "
                    f"{index + 1}: {exc}",
                    flush=True,
                )
                valid_prefix_length = sum(
                    len(chunk) for chunk in raw_line_chunks[:index]
                )
                with path.open("r+b") as handle:
                    handle.truncate(valid_prefix_length)
                    handle.flush()
                    os.fsync(handle.fileno())
                truncated_crash_tail = True
                continue
            raise RuntimeError(
                f"Invalid UTF-8 in non-final LLM journal line {index + 1} in {path}"
            ) from exc
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == last_nonempty_index:
                # A process can die during the final fsync. The incomplete tail
                # never represents a completed decision and is ignored; future
                # appends start on a fresh line.
                print(
                    f"[RESUME] Removing incomplete final journal line {index + 1}: {exc}",
                    flush=True,
                )
                # A torn final write is not a completed decision. Remove only
                # that byte suffix before future append-only writes; otherwise
                # it would become a malformed non-final line on the next resume.
                valid_prefix_length = sum(
                    len(chunk) for chunk in raw_line_chunks[:index]
                )
                with path.open("r+b") as handle:
                    handle.truncate(valid_prefix_length)
                    handle.flush()
                    os.fsync(handle.fileno())
                truncated_crash_tail = True
                continue
            raise RuntimeError(
                f"Malformed non-final LLM journal line {index + 1} in {path}"
            ) from exc
        if not isinstance(event, dict):
            raise RuntimeError(f"Non-object LLM journal event at line {index + 1}")
        observed_event_id = str(event.get("journal_event_id") or "")
        expected_event_id = _call_journal_event_id(event)
        if observed_event_id != expected_event_id:
            raise RuntimeError(
                "LLM journal event identity digest is missing or corrupt at "
                f"line {index + 1} in {path}"
            )
        events.append(event)
    if raw_bytes and not raw_bytes.endswith(b"\n") and not truncated_crash_tail:
        # Keep a valid or ignored crash-tail event physically separated from
        # all future append-only records.
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

    starts = [event for event in events if event.get("record_type") == "run_start"]
    if len(starts) != 1:
        raise RuntimeError(
            "Safe LLM recovery requires exactly one run_start event; "
            f"observed={len(starts)}"
        )
    start = starts[0]
    if str(start.get("run_id")) != str(expected_run_id):
        raise RuntimeError(
            f"Recovery run_id mismatch: {start.get('run_id')} != {expected_run_id}"
        )
    if str(start.get("run_signature")) != str(expected_run_signature):
        raise RuntimeError(
            "Recovery configuration differs from the journaled paid run; refusing "
            "to mix prompts, models, budgets, folds, or providers"
        )
    signature_payload = start.get("run_signature_payload")
    declared_wire_schema = (
        signature_payload.get("wire_attempt_journal_schema_version")
        if isinstance(signature_payload, dict)
        else None
    )
    if declared_wire_schema not in {None, 1}:
        raise RuntimeError(
            "Recovery journal declares an unsupported wire-attempt schema"
        )
    if expected_wire_attempt_journal_schema_version not in {None, 1}:
        raise ValueError("Expected wire-attempt journal schema must be 1 or None")
    if (
        expected_wire_attempt_journal_schema_version is not None
        and declared_wire_schema
        != expected_wire_attempt_journal_schema_version
    ):
        raise RuntimeError(
            "Recovery journal does not declare the wire-attempt schema required "
            "by the current publication profile"
        )
    wire_journal_required = (
        declared_wire_schema == 1
        or expected_wire_attempt_journal_schema_version == 1
    )

    decisions: dict[str, dict] = {}
    interruptions: dict[str, dict] = {}
    wire_starts: dict[str, dict] = {}
    wire_completions: dict[str, dict] = {}
    wire_completion_positions: dict[str, int] = {}
    logical_event_occurrences: list[tuple[str, str, dict, int]] = []
    for event_position, event in enumerate(events):
        record_type = str(event.get("record_type") or "")
        if record_type in {"wire_attempt_started", "wire_attempt_completed"}:
            if str(event.get("run_id")) != str(expected_run_id):
                raise RuntimeError("Call journal contains a foreign wire-attempt run_id")
            stage = str(event.get("interrupted_record_type") or "")
            if stage not in {"validation_api_attempt", "test_api_attempt"}:
                raise RuntimeError(
                    "Wire-attempt event lacks its logical decision stage"
                )
            if int(event.get("wire_attempt_schema_version", -1)) != 1:
                raise RuntimeError("Wire-attempt event has an unknown schema version")
            decision_key = _call_decision_key({**event, "record_type": stage})
            if str(event.get("decision_key") or "") != decision_key:
                raise RuntimeError(
                    "Wire-attempt event has a missing or corrupt decision_key"
                )
            attempt_index = int(event.get("attempt_index", -1))
            try:
                expected_attempt_key = _wire_attempt_key(
                    decision_key, attempt_index
                )
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    "Wire-attempt event has an invalid attempt index"
                ) from exc
            attempt_key = str(event.get("attempt_key") or "")
            if attempt_key != expected_attempt_key:
                raise RuntimeError(
                    "Wire-attempt event has a missing or corrupt attempt_key"
                )
            wire_attempt = event.get("wire_attempt")
            if not isinstance(wire_attempt, dict):
                raise RuntimeError("Wire-attempt event lacks its wire payload")
            if int(wire_attempt.get("attempt_index", -1)) != attempt_index:
                raise RuntimeError(
                    "Wire-attempt event and payload disagree on attempt index"
                )
            if event.get("provider_request_id") != wire_attempt.get(
                "provider_request_id"
            ):
                raise RuntimeError(
                    "Wire-attempt event and payload disagree on provider request ID"
                )
            if event.get("queried_at_utc") != wire_attempt.get("queried_at_utc"):
                raise RuntimeError(
                    "Wire-attempt event and payload disagree on query timestamp"
                )
            if record_type == "wire_attempt_started":
                if attempt_key in wire_starts:
                    raise RuntimeError(
                        "Call journal duplicates a wire-attempt start event"
                    )
                if attempt_key in wire_completions:
                    raise RuntimeError(
                        "Call journal records a wire-attempt start after completion"
                    )
                wire_starts[attempt_key] = event
            else:
                if attempt_key not in wire_starts:
                    raise RuntimeError(
                        "Call journal records a wire-attempt completion without its start"
                    )
                if attempt_key in wire_completions:
                    raise RuntimeError(
                        "Call journal duplicates a wire-attempt completion event"
                    )
                wire_completions[attempt_key] = event
                wire_completion_positions[attempt_key] = event_position
            continue
        if event.get("record_type") == "execution_interruption":
            if str(event.get("run_id")) != str(expected_run_id):
                raise RuntimeError("Call journal contains a foreign interrupted run_id")
            interrupted_record_type = str(event.get("interrupted_record_type"))
            if interrupted_record_type not in {
                "validation_api_attempt",
                "test_api_attempt",
            }:
                raise RuntimeError(
                    "Execution-interruption event lacks its logical decision stage"
                )
            key = _call_decision_key(
                {**event, "record_type": interrupted_record_type}
            )
            history = event.get("attempt_history")
            if not isinstance(history, list) or not history:
                raise RuntimeError(
                    "Execution-interruption event lacks provider-attempt history"
                )
            if str(history[-1].get("status") or "") != "execution_interruption":
                raise RuntimeError(
                    "Execution-interruption history must end in an "
                    "execution_interruption attempt"
                )
            previous = interruptions.get(key)
            if previous is not None:
                previous_history = previous.get("attempt_history") or []
                if (
                    len(history) <= len(previous_history)
                    or history[: len(previous_history)] != previous_history
                ):
                    raise RuntimeError(
                        "Resumed interruption history does not strictly extend its "
                        "prior prefix"
                    )
            interruptions[key] = event
            logical_event_occurrences.append(
                ("execution interruption", key, event, event_position)
            )
            continue
        if event.get("record_type") not in {
            "validation_api_attempt",
            "test_api_attempt",
        }:
            continue
        if str(event.get("run_id")) != str(expected_run_id):
            raise RuntimeError("Call journal contains a foreign run_id")
        key = _call_decision_key(event)
        if str(event.get("decision_key") or "") != key:
            raise RuntimeError(
                "Call journal terminal decision_key is missing or corrupt; "
                "refusing recovery before any provider call"
            )
        if key in decisions:
            raise RuntimeError(
                "Call journal contains multiple terminal events for one logical "
                f"decision; refusing selective recovery key={key}"
            )
        decisions[key] = event
        logical_event_occurrences.append(
            ("terminal decision", key, event, event_position)
        )

    if set(wire_starts) != set(wire_completions):
        missing_completions = sorted(set(wire_starts) - set(wire_completions))
        missing_starts = sorted(set(wire_completions) - set(wire_starts))
        raise RuntimeError(
            "Recovery journal contains an ambiguous unmatched wire attempt; "
            f"missing_completions={missing_completions}, "
            f"missing_starts={missing_starts}. Refusing any provider call."
        )
    for attempt_key in sorted(wire_starts):
        started = wire_starts[attempt_key]
        completed = wire_completions[attempt_key]
        excluded_pair_fields = {
            "record_type",
            "journal_event_id",
            "provider_request_id",
            "wire_attempt",
        }
        for field in (set(started) | set(completed)) - excluded_pair_fields:
            if started.get(field) != completed.get(field):
                raise RuntimeError(
                    "Wire-attempt start/completion provenance changed for "
                    f"field={field}, attempt_key={attempt_key}"
                )
        started_wire = started["wire_attempt"]
        completed_wire = completed["wire_attempt"]
        for field in (
            "attempt_index",
            "api_path",
            "throttle_wait_seconds_before_attempt",
            "queried_at_utc",
        ):
            if started_wire.get(field) != completed_wire.get(field):
                raise RuntimeError(
                    "Wire-attempt start/completion payload changed for "
                    f"field={field}, attempt_key={attempt_key}"
                )
        if started_wire.get("requested_provider") != started.get(
            "requested_provider"
        ) or started_wire.get("requested_model") != started.get("requested_model"):
            raise RuntimeError(
                "Wire-attempt start disagrees with its frozen provider/model"
            )

    wire_by_decision: dict[str, list[dict]] = {}
    for completion in wire_completions.values():
        wire_by_decision.setdefault(str(completion["decision_key"]), []).append(
            completion
        )
    logical_events = dict(interruptions)
    logical_events.update(decisions)
    if wire_journal_required and logical_events and not wire_completions:
        raise RuntimeError(
            "Recovery journal is missing the signed write-ahead wire-attempt audit"
        )
    if wire_completions or wire_journal_required:
        if set(wire_by_decision) != set(logical_events):
            raise RuntimeError(
                "Wire-attempt events are not exactly covered by terminal decisions "
                "or explicit execution interruptions"
            )
        for decision_key, logical_event in logical_events.items():
            history = logical_event.get("attempt_history")
            if not isinstance(history, list) or not history:
                raise RuntimeError(
                    "Logical decision with wire events lacks provider-attempt history"
                )
            ordered = sorted(
                wire_by_decision[decision_key],
                key=lambda event: int(event["attempt_index"]),
            )
            indices = [int(event["attempt_index"]) for event in ordered]
            if indices != list(range(1, len(ordered) + 1)):
                raise RuntimeError(
                    "Wire-attempt indices are not contiguous within a decision"
                )
            completed_history = [event["wire_attempt"] for event in ordered]
            if completed_history != history:
                raise RuntimeError(
                    "Wire-attempt completions do not exactly match the logical "
                    "decision attempt_history"
                )
        for logical_type, decision_key, logical_event, logical_position in (
            logical_event_occurrences
        ):
            history = logical_event.get("attempt_history")
            if not isinstance(history, list) or not history:
                raise RuntimeError(
                    "Logical decision with wire events lacks provider-attempt history"
                )
            for attempt in history:
                try:
                    attempt_index = int(attempt.get("attempt_index", -1))
                    attempt_key = _wire_attempt_key(decision_key, attempt_index)
                except (AttributeError, TypeError, ValueError) as exc:
                    raise RuntimeError(
                        "Logical decision has an invalid provider-attempt history"
                    ) from exc
                completion = wire_completions.get(attempt_key)
                if completion is None:
                    raise RuntimeError(
                        f"{logical_type.title()} cites a wire attempt without its "
                        "completion"
                    )
                if completion["wire_attempt"] != attempt:
                    raise RuntimeError(
                        f"{logical_type.title()} history differs from its wire "
                        "completion"
                    )
                if wire_completion_positions[attempt_key] >= logical_position:
                    raise RuntimeError(
                        f"{logical_type.title()} precedes its wire completion"
                    )
    for key in set(decisions) & set(interruptions):
        interrupted_history = interruptions[key].get("attempt_history") or []
        terminal_history = decisions[key].get("attempt_history") or []
        if terminal_history[: len(interrupted_history)] != interrupted_history:
            raise RuntimeError(
                "Terminal decision history does not preserve its interrupted calls"
            )
        interruptions.pop(key)
    return _LLMRecoveryState(decisions, interruptions)


def _response_from_recovery_event(event: dict) -> dict:
    return {
        "prediction": int(event.get("raw_prediction", event.get("prediction", -1))),
        "confidence": float(event.get("confidence", 0.0)),
        "reasoning": str(event.get("reasoning", "")),
        "invalid_output_reason": event.get("invalid_output_reason"),
        "attempt_history": event.get("attempt_history", []),
        "tokens": int(event.get("tokens", 0)),
        "latency_ms": float(event.get("latency_ms", 0.0)),
        **_llm_response_accounting(event),
        "raw_response": str(event.get("raw_response", "")),
        "api_path": event.get("api_path"),
        "provider_request_id": event.get("provider_request_id"),
        "provider_model": event.get("model"),
        "provider_stop_reason": event.get("provider_stop_reason"),
        "provider_refusal": event.get("provider_refusal"),
        "http_attempts_for_decision": event.get("http_attempts_for_decision"),
        "throttle_wait_seconds_before_final_attempt": event.get(
            "throttle_wait_seconds_before_final_attempt"
        ),
        "requested_requests_per_minute": event.get("requested_requests_per_minute"),
        "requested_reasoning_effort": event.get("requested_reasoning_effort"),
        "requested_text_verbosity": event.get("requested_text_verbosity"),
        "requested_response_format": event.get("requested_response_format"),
        "classification_label_vocabulary": event.get(
            "classification_label_vocabulary"
        ),
        "requested_anthropic_effort": event.get("requested_anthropic_effort"),
        "requested_anthropic_thinking": event.get("requested_anthropic_thinking"),
        "provider_reasoning": event.get("provider_reasoning"),
        "provider_reasoning_details": event.get("provider_reasoning_details"),
        "openrouter_routed_provider": event.get("openrouter_routed_provider"),
        "openrouter_native_finish_reason": event.get(
            "openrouter_native_finish_reason"
        ),
        "openrouter_metadata": event.get("openrouter_metadata"),
        "openrouter_usage": event.get("openrouter_usage"),
        "provider_response_envelope": event.get("provider_response_envelope"),
        "requested_openrouter_reasoning": event.get(
            "requested_openrouter_reasoning"
        ),
        "requested_openrouter_provider_preferences": event.get(
            "requested_openrouter_provider_preferences"
        ),
        "requested_openrouter_base_url": event.get(
            "requested_openrouter_base_url"
        ),
        "requested_openrouter_router_metadata": event.get(
            "requested_openrouter_router_metadata"
        ),
        "requested_openrouter_response_cache": event.get(
            "requested_openrouter_response_cache"
        ),
        "requested_max_output_tokens": event.get("requested_max_output_tokens"),
        "queried_at_utc": event.get("queried_at_utc"),
    }


def _take_recovery_response(
    recovery_events: dict[str, dict] | None,
    expected: dict,
) -> dict | None:
    if recovery_events is None:
        return None
    key = _call_decision_key(expected)
    event = recovery_events.pop(key, None)
    if event is None:
        return None
    for field in (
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
    ):
        if event.get(field) != expected.get(field):
            raise RuntimeError(
                f"Recovery event mismatch for field={field}, key={key}: "
                f"journal={event.get(field)!r}, expected={expected.get(field)!r}"
            )
    return _response_from_recovery_event(event)


def _take_recovery_attempt_history(
    recovery_events: dict[str, dict] | None, expected: dict
) -> list[dict]:
    if recovery_events is None:
        return []
    interruptions = getattr(recovery_events, "interruptions", None)
    if not isinstance(interruptions, dict):
        return []
    key = _call_decision_key(expected)
    event = interruptions.pop(key, None)
    if event is None:
        return []
    for field in (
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
    ):
        if event.get(field) != expected.get(field):
            raise RuntimeError(
                f"Interrupted recovery event mismatch for field={field}, key={key}"
            )
    return [dict(record) for record in event.get("attempt_history") or []]


def _difference_statistics(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    mean, std, _, _ = _metric_stats(values, bounded=False)
    return {
        "mean": mean,
        "std": std,
        "median": float(np.median(arr)),
        "q1": float(np.quantile(arr, 0.25)),
        "q3": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(value) for value in values],
        "inference_status": "not_estimated_correlated_or_fixed_pairs",
        "descriptive_statistics_only": True,
    }


def _build_local_paired_differences(rows: list[dict]) -> list[dict]:
    repeats = [row for row in rows if row.get("record_type") == "repeat"]
    output: list[dict] = []
    group_fields = (
        "algorithm",
        "study",
        "sample_unit",
        "window_seconds",
        "prefix_packets",
        "prefix_observation_policy",
        "evaluation_mode",
        "split_mode",
    )
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in repeats:
        grouped[tuple(row.get(field) for field in group_fields)].append(row)
    for group_key, group_rows in grouped.items():
        by_feature_fold = {
            (row["feature_set"], int(row["fold_index"])): row for row in group_rows
        }
        for candidate, reference in (
            ("mercury", "minimal"),
            ("combined", "minimal"),
            ("combined", "mercury"),
        ):
            folds = sorted(
                set(fold for feature, fold in by_feature_fold if feature == candidate)
                & set(fold for feature, fold in by_feature_fold if feature == reference)
            )
            if not folds:
                continue
            candidate_rows = [by_feature_fold[(candidate, fold)] for fold in folds]
            reference_rows = [by_feature_fold[(reference, fold)] for fold in folds]
            if any(
                not left.get("partition_identity_hash")
                or left.get("partition_identity_hash")
                != right.get("partition_identity_hash")
                or left.get("cohort_content_hash")
                != right.get("cohort_content_hash")
                or left.get("database_extraction_fingerprint")
                != right.get("database_extraction_fingerprint")
                for left, right in zip(candidate_rows, reference_rows)
            ):
                raise RuntimeError(
                    f"Cannot pair {candidate} against {reference}: frozen sample "
                    "partitions or extraction provenance differ"
                )
            result = {
                "record_type": "paired_difference_summary",
                "comparison_type": "feature_set",
                "candidate": candidate,
                "reference": reference,
                "paired_on": "identical frozen fold and test sample IDs",
                "n_pairs": len(folds),
                "fold_indices": folds,
                "held_out_malware_families": [
                    row.get("held_out_malware_family") for row in candidate_rows
                ],
                "suite": "session_local",
                **_pipeline_phase_metadata(str(candidate_rows[0]["sample_unit"])),
                **dict(zip(group_fields, group_key)),
            }
            for metric in ("accuracy", "f1_1", "recall_1", "precision_1", "pr_auc", "roc_auc"):
                if any(row.get(metric) is None for row in candidate_rows + reference_rows):
                    continue
                deltas = [
                    float(left[metric]) - float(right[metric])
                    for left, right in zip(candidate_rows, reference_rows)
                ]
                result[f"delta_{metric}"] = _difference_statistics(deltas)
            output.append(result)

    algorithm_group_fields = (
        "feature_set",
        "study",
        "sample_unit",
        "window_seconds",
        "prefix_packets",
        "prefix_observation_policy",
        "evaluation_mode",
        "split_mode",
    )
    algorithm_groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in repeats:
        algorithm_groups[
            tuple(row.get(field) for field in algorithm_group_fields)
        ].append(row)
    for group_key, group_rows in algorithm_groups.items():
        by_algorithm_fold = {
            (row["algorithm"], int(row["fold_index"])): row for row in group_rows
        }
        algorithms = sorted({row["algorithm"] for row in group_rows} - {"RF"})
        for candidate in algorithms:
            folds = sorted(
                set(fold for algorithm, fold in by_algorithm_fold if algorithm == candidate)
                & set(fold for algorithm, fold in by_algorithm_fold if algorithm == "RF")
            )
            if not folds:
                continue
            candidate_rows = [by_algorithm_fold[(candidate, fold)] for fold in folds]
            reference_rows = [by_algorithm_fold[("RF", fold)] for fold in folds]
            if any(
                left.get("manifest_hash") != right.get("manifest_hash")
                for left, right in zip(candidate_rows, reference_rows)
            ):
                raise RuntimeError(
                    f"Cannot pair {candidate} against RF: frozen manifests differ"
                )
            result = {
                "record_type": "paired_difference_summary",
                "comparison_type": "algorithm",
                "candidate": candidate,
                "reference": "RF",
                "paired_on": "identical frozen fold and test sample IDs",
                "n_pairs": len(folds),
                "fold_indices": folds,
                "held_out_malware_families": [
                    row.get("held_out_malware_family") for row in candidate_rows
                ],
                "suite": "session_local",
                **_pipeline_phase_metadata(str(candidate_rows[0]["sample_unit"])),
                **dict(zip(algorithm_group_fields, group_key)),
            }
            for metric in (
                "accuracy", "f1_1", "recall_1", "precision_1", "pr_auc", "roc_auc"
            ):
                if any(row.get(metric) is None for row in candidate_rows + reference_rows):
                    continue
                result[f"delta_{metric}"] = _difference_statistics(
                    [
                        float(left[metric]) - float(right[metric])
                        for left, right in zip(candidate_rows, reference_rows)
                    ]
                )
            output.append(result)
    return output


def _build_llm_context_paired_differences(rows: list[dict]) -> list[dict]:
    samples = [
        row for row in rows
        if row.get("record_type") in {None, "test_prediction"}
    ]
    grouped: dict[tuple, dict[str, dict]] = defaultdict(dict)
    key_fields = (
        "study",
        "feature_set",
        "sample_unit",
        "window_seconds",
        "prefix_packets",
        "prefix_observation_policy",
        "evaluation_mode",
        "split_mode",
        "requested_provider",
        "requested_model",
        "run_id",
        "api_replicate_index",
        "fold_index",
        "packet_id",
    )
    for row in samples:
        key = tuple(row.get(field) for field in key_fields)
        context = str(row.get("llm_context_mode", "blind"))
        if context in grouped[key]:
            raise RuntimeError(
                f"Duplicate LLM context decision for key={key}, context={context}"
            )
        grouped[key][context] = row
    observed_contexts = {
        str(row.get("llm_context_mode", "blind")) for row in samples
    }
    if {"blind", "memory"} <= observed_contexts:
        incomplete = [
            key for key, contexts in grouped.items()
            if set(contexts) != {"blind", "memory"}
        ]
        if incomplete:
            raise RuntimeError(
                "Blind/memory paired summaries require an exact context counterpart "
                f"for every frozen decision; missing examples={incomplete[:3]}"
            )
        for key, contexts in grouped.items():
            blind = contexts["blind"]
            memory = contexts["memory"]
            for field in (
                "session_id",
                "dataset_id",
                "ground_truth",
                "manifest_hash",
                "cohort_content_hash",
                "model_input_content_hash",
                "database_extraction_fingerprint",
            ):
                if blind.get(field) != memory.get(field):
                    raise RuntimeError(
                        f"Blind/memory provenance mismatch for field={field}, key={key}"
                    )
    pairs = [contexts for contexts in grouped.values() if {"blind", "memory"} <= set(contexts)]
    if not pairs:
        return []

    by_variant: dict[tuple, list[dict[str, dict]]] = defaultdict(list)
    variant_fields = key_fields[:-2]
    for contexts in pairs:
        blind = contexts["blind"]
        key = tuple(blind.get(field) for field in variant_fields)
        by_variant[key].append(contexts)

    output: list[dict] = []
    for variant_key, variant_pairs in sorted(by_variant.items(), key=lambda item: str(item[0])):
        correctness_delta = []
        positive_recall_delta = []
        blind_only_correct = 0
        memory_only_correct = 0
        for contexts in variant_pairs:
            blind = contexts["blind"]
            memory = contexts["memory"]
            truth = int(blind["ground_truth"])
            blind_correct = int(int(blind.get("prediction", -1)) == truth)
            memory_correct = int(int(memory.get("prediction", -1)) == truth)
            correctness_delta.append(float(memory_correct - blind_correct))
            if truth == 1:
                positive_recall_delta.append(float(memory_correct - blind_correct))
            blind_only_correct += int(blind_correct == 1 and memory_correct == 0)
            memory_only_correct += int(blind_correct == 0 and memory_correct == 1)
        result = {
            "record_type": "paired_difference_summary",
            "comparison_type": "llm_context",
            "candidate": "memory",
            "reference": "blind",
            "paired_on": "identical frozen fold and held-out sample ID",
            "n_pairs": len(variant_pairs),
            "delta_accuracy": _difference_statistics(correctness_delta),
            "mcnemar_blind_only_correct": blind_only_correct,
            "mcnemar_memory_only_correct": memory_only_correct,
            "suite": "session_llm",
            **_pipeline_phase_metadata(str(blind["sample_unit"])),
            **dict(zip(variant_fields, variant_key)),
        }
        if positive_recall_delta:
            result["delta_policy_positive_recall"] = _difference_statistics(
                positive_recall_delta
            )
        output.append(result)
    return output


def _estimate_llm_workload(
    llm_specs: list[SessionDatasetSpec],
    context_modes: list[str],
    evaluation_mode: str,
    config: SessionLLMRunConfig,
    split_mode: str,
    provider: str = "openai",
) -> dict:
    if config.repeat_indices is not None:
        repeats = len(
            set(config.repeat_indices) & set(range(_protocol_fold_count(split_mode)))
        )
    elif config.repeat_limit is not None:
        repeats = min(int(config.repeat_limit), _protocol_fold_count(split_mode))
    else:
        repeats = _protocol_fold_count(split_mode)
    mode = str(evaluation_mode).strip().lower()
    per_repeat = (
        int(config.balanced_samples_per_repeat)
        if mode == "balanced"
        else int(config.deployment_validation_samples_per_repeat)
        + int(config.deployment_test_samples_per_repeat)
    )
    variants = 0
    skipped_memory_packet_variants = 0
    for spec in llm_specs:
        for context_mode in context_modes:
            if spec.sample_unit == "packet_ablation" and context_mode == "memory":
                skipped_memory_packet_variants += 1
                continue
            variants += 1
    estimated_decisions = variants * repeats * per_repeat * int(config.api_replicates)
    worst_case_http_attempts = estimated_decisions * int(
        LLM_CONFIG.get("retry_max", 3)
    )
    retry_max = int(LLM_CONFIG.get("retry_max", 3))
    retry_delay_seconds = float(LLM_CONFIG.get("retry_delay_seconds", 5.0))
    scheduled_backoff_per_exhausted_decision = sum(
        retry_delay_seconds * (attempt_index + 1)
        for attempt_index in range(max(retry_max - 1, 0))
    )
    requests_per_minute = float(
        LLM_CONFIG.get(
            "openrouter_requests_per_minute",
            LLM_CONFIG.get("requests_per_minute", 50),
        )
        if str(provider).strip().lower() == "openrouter"
        else LLM_CONFIG.get("requests_per_minute", 50)
    )
    minimum_single_attempt_hours = float(
        estimated_decisions / requests_per_minute / 60.0
    )
    max_attempts_throttle_only_hours = float(
        worst_case_http_attempts / requests_per_minute / 60.0
    )
    scheduled_retry_backoff_hours = float(
        estimated_decisions * scheduled_backoff_per_exhausted_decision / 3600.0
    )
    return {
        "variants": variants,
        "repeats": repeats,
        "calls_per_repeat": per_repeat,
        "api_replicates": int(config.api_replicates),
        "estimated_calls": estimated_decisions,
        "worst_case_http_attempts": worst_case_http_attempts,
        "requests_per_minute": requests_per_minute,
        "minimum_single_attempt_throttle_hours": minimum_single_attempt_hours,
        "max_attempts_throttle_only_hours": max_attempts_throttle_only_hours,
        "scheduled_retry_backoff_hours": scheduled_retry_backoff_hours,
        "max_attempt_schedule_lower_bound_hours": max(
            max_attempts_throttle_only_hours, scheduled_retry_backoff_hours
        ),
        "runtime_upper_bound_status": (
            "not_finite_without_provider_request_timeout_and_latency_bound"
        ),
        "skipped_memory_packet_variants": skipped_memory_packet_variants,
    }


def _enforce_openrouter_free_workload(
    *, provider: str, model: str, planned_decisions: int, dry_run: bool
) -> None:
    """Reserve OpenRouter free routes for tiny access/schema checks."""
    if str(provider).strip().lower() != "openrouter" or dry_run:
        return
    if not str(model).strip().lower().endswith(":free"):
        return
    maximum = int(LLM_CONFIG.get("openrouter_free_max_planned_decisions", 2))
    if int(planned_decisions) > maximum:
        raise RuntimeError(
            "Refusing a publication-scale OpenRouter :free run. The free route "
            f"is reserved for at most {maximum} planned smoke decisions because "
            "its daily quota cannot support the paper protocol. Use the paid "
            "exact model ID (for GLM 5.2: z-ai/glm-5.2) and a new run ID."
        )


def _llm_recovery_signature(
    *,
    provider: str,
    requested_model: str,
    evaluation_mode: str,
    split_mode: str,
    include_censored: bool,
    specs: list[SessionDatasetSpec],
    context_modes: list[str],
    allowed_repeats: set[int] | None,
    run_config: SessionLLMRunConfig,
    manifest_bindings: list[dict] | None = None,
) -> tuple[str, dict]:
    if str(run_config.provider_model) != str(requested_model):
        raise ValueError(
            "Recovery signature requested model differs from the resolved run model"
        )
    code_hashes = {}
    for name in (
        "session_experiments.py",
        "session_prompts.py",
        "session_dataset.py",
        "session_splits.py",
        "llm_experiments.py",
    ):
        path = Path(__file__).resolve().parent / name
        code_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    config_path = Path(__file__).resolve().parents[1] / "configs" / "config.py"
    code_hashes["configs/config.py"] = hashlib.sha256(
        config_path.read_bytes()
    ).hexdigest()

    # Freeze every control that can change the provider request or its recovery
    # semantics.  The full LLM_CONFIG digest is deliberately conservative: a
    # resumed paid run must fail closed even when a future request-affecting
    # option is added without also being named below.
    canonical_llm_config = json.dumps(
        LLM_CONFIG, sort_keys=True, separators=(",", ":"), default=str
    )
    llm_config_sha256 = hashlib.sha256(
        canonical_llm_config.encode("utf-8")
    ).hexdigest()
    session_requested_max_tokens = 256
    normalized_provider = str(provider).strip().lower()
    provider_requests_per_minute = float(
        LLM_CONFIG.get(
            "openrouter_requests_per_minute",
            LLM_CONFIG.get("requests_per_minute", 50),
        )
        if normalized_provider == "openrouter"
        else LLM_CONFIG.get("requests_per_minute", 50)
    )
    request_semantics = {
        "classification_label_vocabulary": "policy",
        "response_format": "json_schema",
        "session_requested_max_tokens": session_requested_max_tokens,
        "configured_default_max_tokens": int(LLM_CONFIG.get("max_tokens", 512)),
        "configured_legacy_temperature": LLM_CONFIG.get("temperature"),
        "openai_effective_temperature": None,
        "openai_sampling_parameters": "temperature_omitted",
        "openai_reasoning_effort": LLM_CONFIG.get("openai_reasoning_effort"),
        "openai_text_verbosity": LLM_CONFIG.get("openai_text_verbosity"),
        "openai_min_completion_tokens": int(
            LLM_CONFIG.get("openai_min_completion_tokens", session_requested_max_tokens)
        ),
        "openai_effective_max_output_tokens": max(
            session_requested_max_tokens,
            int(
                LLM_CONFIG.get(
                    "openai_min_completion_tokens", session_requested_max_tokens
                )
            ),
        ),
        "anthropic_effort": LLM_CONFIG.get("anthropic_effort"),
        "anthropic_thinking": LLM_CONFIG.get(
            "anthropic_thinking", {"type": "adaptive"}
        ),
        "anthropic_effective_temperature": None,
        "anthropic_sampling_parameters": "omitted",
        "anthropic_min_completion_tokens": int(
            LLM_CONFIG.get(
                "anthropic_min_completion_tokens", session_requested_max_tokens
            )
        ),
        "anthropic_effective_max_output_tokens": max(
            session_requested_max_tokens,
            int(
                LLM_CONFIG.get(
                    "anthropic_min_completion_tokens", session_requested_max_tokens
                )
            ),
        ),
        "openrouter_base_url": LLM_CONFIG.get("openrouter_base_url"),
        "openrouter_reasoning": LLM_CONFIG.get(
            "openrouter_reasoning", {"enabled": True}
        ),
        "openrouter_provider_preferences": LLM_CONFIG.get(
            "openrouter_provider_preferences", {"require_parameters": True}
        ),
        "openrouter_router_metadata": LLM_CONFIG.get(
            "openrouter_router_metadata", "enabled"
        ),
        "openrouter_response_cache": LLM_CONFIG.get(
            "openrouter_response_cache", "false"
        ),
        "openrouter_free_max_planned_decisions": int(
            LLM_CONFIG.get("openrouter_free_max_planned_decisions", 2)
        ),
        "openrouter_effective_temperature": None,
        "openrouter_sampling_parameters": "omitted",
        "openrouter_min_completion_tokens": int(
            LLM_CONFIG.get(
                "openrouter_min_completion_tokens", session_requested_max_tokens
            )
        ),
        "openrouter_effective_max_output_tokens": max(
            session_requested_max_tokens,
            int(
                LLM_CONFIG.get(
                    "openrouter_min_completion_tokens",
                    session_requested_max_tokens,
                )
            ),
        ),
        "retry_max": int(LLM_CONFIG.get("retry_max", 3)),
        "retry_delay_seconds": float(LLM_CONFIG.get("retry_delay_seconds", 5)),
        "requests_per_minute": provider_requests_per_minute,
        "sdk_automatic_retries": 0,
    }
    provider_sdk_versions = {
        distribution: importlib.metadata.version(distribution)
        for distribution in ("openai", "anthropic")
    }
    prefix_execution_order_schedule = None
    if specs and all(spec.sample_unit == "packet_prefix" for spec in specs):
        prefix_execution_order_schedule = [
            {
                "api_replicate_index": int(replicate),
                "prefix_packets": [
                    int(spec.prefix_packets or 0)
                    for spec in _counterbalanced_prefix_order(specs, replicate)
                ],
            }
            for replicate in range(int(run_config.api_replicates))
        ]
    normalized_manifest_bindings = None
    if manifest_bindings is not None:
        if len(manifest_bindings) != len(specs):
            raise ValueError(
                "Recovery manifest bindings must contain exactly one entry per spec"
            )
        required_binding_fields = {
            "sample_unit",
            "feature_set",
            "prefix_packets",
            "prefix_observation_policy",
            "manifest_hash",
            "cohort_content_hash",
            "model_input_content_hash",
            "database_extraction_fingerprint",
        }
        normalized_manifest_bindings = []
        for binding in manifest_bindings:
            missing = required_binding_fields - set(binding)
            if missing or any(
                not str(binding.get(field) or "").strip()
                for field in (
                    "sample_unit",
                    "feature_set",
                    "manifest_hash",
                    "cohort_content_hash",
                    "model_input_content_hash",
                    "database_extraction_fingerprint",
                )
            ):
                raise ValueError(
                    "Recovery manifest binding is incomplete; "
                    f"missing={sorted(missing)}"
                )
            normalized_manifest_bindings.append(dict(binding))
        normalized_manifest_bindings.sort(
            key=lambda value: json.dumps(
                value, sort_keys=True, separators=(",", ":"), default=str
            )
        )
    payload = {
        "recovery_schema_version": 2,
        "wire_attempt_journal_schema_version": (
            1
            if _requires_write_ahead_wire_journal(run_config.budget_profile)
            else None
        ),
        "provider": normalized_provider,
        "requested_model": str(requested_model),
        "evaluation_mode": str(evaluation_mode).strip().lower(),
        "split_mode": str(split_mode).strip().lower(),
        "include_censored": bool(include_censored),
        "specs": [
            {
                "sample_unit": spec.sample_unit,
                "feature_set": spec.feature_set,
                "sample_size": int(spec.sample_size),
                "evaluation_mode": spec.evaluation_mode,
                "split_mode": spec.split_mode,
                "window_seconds": spec.window_seconds,
                "prefix_packets": spec.prefix_packets,
                "prefix_observation_policy": spec.prefix_observation_policy,
                "encrypted_only": bool(spec.encrypted_only),
                "include_censored": bool(spec.include_censored),
                "allow_capped_sensitivity": bool(spec.allow_capped_sensitivity),
            }
            for spec in specs
        ],
        "manifest_bindings": normalized_manifest_bindings,
        "context_modes": list(context_modes),
        "allowed_repeat_indices": (
            None if allowed_repeats is None else sorted(int(v) for v in allowed_repeats)
        ),
        "budget_profile": run_config.budget_profile,
        "balanced_samples_per_repeat": int(run_config.balanced_samples_per_repeat),
        "balanced_parent_samples_per_repeat": (
            None
            if run_config.balanced_parent_samples_per_repeat is None
            else int(run_config.balanced_parent_samples_per_repeat)
        ),
        "packet_prefix_budgets": run_config.packet_prefix_budgets,
        "packet_prefix_observation_policy": (
            run_config.packet_prefix_observation_policy
        ),
        "deployment_validation_samples_per_repeat": int(
            run_config.deployment_validation_samples_per_repeat
        ),
        "deployment_test_samples_per_repeat": int(
            run_config.deployment_test_samples_per_repeat
        ),
        "api_replicates": int(run_config.api_replicates),
        "family_stratified_balanced": bool(
            run_config.family_stratified_balanced
        ),
        "memory_family_mode": run_config.memory_family_mode,
        "openai_api_path": run_config.openai_api_path,
        "provider_model": run_config.provider_model,
        "invalid_output_policy": {
            "test": SESSION_CONFIG.get("llm_terminal_invalid_test_policy"),
            "validation": SESSION_CONFIG.get(
                "llm_terminal_invalid_validation_policy"
            ),
            "insufficient_calibration": SESSION_CONFIG.get(
                "llm_insufficient_valid_calibration_policy"
            ),
            "fallback_threshold": SESSION_CONFIG.get(
                "llm_calibration_fallback_threshold"
            ),
        },
        "provider_retry_max": int(LLM_CONFIG.get("retry_max", 3)),
        "provider_requests_per_minute": float(
            provider_requests_per_minute
        ),
        "request_semantics": request_semantics,
        "provider_sdk_versions": provider_sdk_versions,
        "openrouter_transport_sdk": (
            "openai" if normalized_provider == "openrouter" else None
        ),
        "context_execution_order": (
            "counterbalanced_by_api_replicate: even=configured_order, "
            "odd=reversed_order"
        ),
        "prefix_execution_order_schedule": prefix_execution_order_schedule,
        "decision_execution_order": (
            "outcome_blind_sha256_rank_v1_by_fold_and_api_replicate"
            if prefix_execution_order_schedule is not None
            else "dataset_order"
        ),
        "llm_config_sha256": llm_config_sha256,
        "code_sha256": code_hashes,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest(), payload


def _manifest_recovery_binding(
    spec: SessionDatasetSpec,
    manifest: dict,
) -> dict:
    """Bind a prepared model input and frozen extraction to safe recovery."""
    return {
        "sample_unit": spec.sample_unit,
        "feature_set": spec.feature_set,
        "prefix_packets": spec.prefix_packets,
        "prefix_observation_policy": spec.prefix_observation_policy,
        "manifest_hash": manifest.get("manifest_hash"),
        "cohort_content_hash": manifest.get("cohort_content_hash"),
        "model_input_content_hash": manifest.get("model_input_content_hash"),
        "database_extraction_fingerprint": _manifest_extraction_fingerprint(
            manifest
        ),
    }


def main(
    *,
    provider: str = "openai",
    dry_run: bool = False,
    run_local: bool = True,
    run_llm: bool = True,
    prepare_finetune: bool = True,
    start_finetune_job: bool = False,
    finetuned_model: str | None = None,
    evaluation_mode: str = str(SESSION_CONFIG.get("default_evaluation_mode", "balanced")),
    llm_context_mode: str = str(SESSION_CONFIG.get("llm_context_mode", "both")),
    allow_large_llm_run: bool = False,
    llm_budget_profile: str = "full",
    llm_feature_set: str | None = None,
    llm_sample_unit: str | None = None,
    llm_window_seconds: str | None = None,
    llm_prefix_packets: str | None = None,
    llm_prefix_observation_policy: str | None = None,
    llm_repeat_indices: str | None = None,
    llm_repeat_limit: int | None = None,
    llm_samples_per_repeat: int | None = None,
    llm_validation_samples_per_repeat: int | None = None,
    llm_test_samples_per_repeat: int | None = None,
    llm_max_calls: int | None = None,
    llm_api_replicates: int | None = None,
    run_id: str | None = None,
    llm_model: str | None = None,
    llm_memory_family_mode: str = str(
        SESSION_CONFIG.get("llm_memory_family_mode", "neutral")
    ),
    openai_api_path: str = "responses",
    include_censored: bool = False,
    allow_capped_sensitivity: bool = False,
    split_mode: str = str(SESSION_SPLIT_CONFIG["default_mode"]),
    resume_llm_run: bool = False,
) -> None:
    if resume_llm_run and (dry_run or not run_llm):
        raise ValueError("--session-resume requires a non-dry-run Phase 7 LLM run")
    # Phase 7 is an evaluation-only consumer.  Opening read-only prevents a
    # model run from mutating the frozen SQLite evidence it is bound to.
    conn = get_db(read_only=True)
    eval_mode = str(evaluation_mode).strip().lower()
    if eval_mode not in set(SESSION_CONFIG.get("evaluation_modes", ["balanced", "deployment"])):
        raise ValueError(f"Unknown Session evaluation_mode={evaluation_mode!r}")
    split_mode = str(split_mode).strip().lower()
    if split_mode not in SESSION_SPLIT_MODES:
        raise ValueError(f"Unknown session split_mode={split_mode!r}")
    if allow_capped_sensitivity and split_mode != SOURCE_BALANCED_5FOLD:
        conn.close()
        raise ValueError(
            "--session-allow-capped-sensitivity is limited to the corrected "
            "source_balanced_5fold protocol"
        )
    context_modes = _requested_llm_context_modes(llm_context_mode)
    local_specs, llm_specs, finetune_spec = _default_specs(
        eval_mode,
        split_mode,
        include_censored=include_censored,
        allow_capped_sensitivity=allow_capped_sensitivity,
    )
    llm_run_config = _resolve_llm_run_config(
        budget_profile=llm_budget_profile,
        feature_set=llm_feature_set,
        sample_unit=llm_sample_unit,
        window_seconds=llm_window_seconds,
        prefix_packets=llm_prefix_packets,
        prefix_observation_policy=llm_prefix_observation_policy,
        repeat_indices=llm_repeat_indices,
        repeat_limit=llm_repeat_limit,
        samples_per_repeat=llm_samples_per_repeat,
        validation_samples_per_repeat=llm_validation_samples_per_repeat,
        test_samples_per_repeat=llm_test_samples_per_repeat,
        max_calls=llm_max_calls,
        api_replicates=llm_api_replicates,
        run_id=run_id,
        memory_family_mode=llm_memory_family_mode,
        openai_api_path=openai_api_path,
        provider=provider,
        model_override=llm_model,
    )
    if llm_run_config.budget_profile == "corrected_4e":
        if eval_mode != "balanced" or split_mode != SOURCE_BALANCED_5FOLD:
            conn.close()
            raise ValueError(
                "corrected_4e is an isolated balanced source_balanced_5fold study"
            )
        if include_censored or allow_capped_sensitivity:
            conn.close()
            raise ValueError(
                "corrected_4e requires the uncapped, uncensored primary corpus"
            )
        if run_llm and context_modes != ["blind"]:
            conn.close()
            raise ValueError(
                "corrected_4e is blind-only; use --session-llm-context blind"
            )
        if prepare_finetune or start_finetune_job or finetuned_model:
            conn.close()
            raise ValueError("corrected_4e does not run fine-tuning conditions")
        corrected_specs = _corrected_4e_specs(
            eval_mode, split_mode, llm_run_config
        )
        local_specs = list(corrected_specs)
        llm_specs = list(corrected_specs)
    try:
        _require_paper_mercury_protocol(
            llm_run_config,
            evaluation_mode=eval_mode,
            split_mode=split_mode,
            include_censored=include_censored,
            allow_capped_sensitivity=allow_capped_sensitivity,
            context_modes=context_modes,
            run_llm=run_llm,
            run_local=run_local,
            prepare_finetune=prepare_finetune or start_finetune_job,
            finetuned_model=finetuned_model,
        )
    except ValueError:
        conn.close()
        raise
    if run_llm:
        llm_specs = _filter_llm_specs(llm_specs, llm_run_config)
    allowed_repeats = _allowed_repeat_indices(llm_run_config, split_mode)
    local_results: list[dict] = []
    llm_results: list[dict] = []
    finetune_metadata: dict | None = None
    results_dir = Path(RESULTS_DIR)
    base_llm_suffix = _llm_result_suffix(eval_mode, llm_run_config)
    if run_llm:
        context_artifact_label = str(llm_context_mode).strip().lower()
    elif prepare_finetune or finetuned_model:
        context_artifact_label = "finetune"
    else:
        context_artifact_label = "local"
    llm_suffix = (
        f"{split_mode}_{base_llm_suffix}_{str(provider).strip().lower()}_"
        f"{context_artifact_label}_{llm_run_config.run_id}"
    )
    censor_label = "include_censored" if include_censored else "exclude_censored"
    local_path = results_dir / (
        f"session_local_results_{split_mode}_{eval_mode}_{censor_label}_"
        f"{llm_run_config.run_id}.json"
    )
    llm_path = results_dir / f"session_llm_results_{llm_suffix}.json"
    llm_partial_path = results_dir / f"session_llm_results_{llm_suffix}.partial.json"
    llm_journal_path = results_dir / f"session_llm_results_{llm_suffix}.journal.jsonl"
    report_path = results_dir / f"session_report_{llm_suffix}.md"
    recovery_events: dict[str, dict] | None = None
    prepared_corrected_4e: dict[
        SessionDatasetSpec, tuple[pd.DataFrame, list[str], dict, Path]
    ] = {}
    prepared_paper_mercury_3rep: dict[
        SessionDatasetSpec, tuple[pd.DataFrame, list[str], dict, Path]
    ] = {}

    if run_local:
        try:
            _refuse_existing_outputs(
                [local_path, report_path], run_kind="local"
            )
        except FileExistsError:
            conn.close()
            raise

    if llm_run_config.budget_profile == "corrected_4e":
        for spec in llm_specs:
            prepared_corrected_4e[spec] = load_or_create_session_manifest(conn, spec)
        _validate_corrected_4e_inputs(
            [
                (spec, prepared[0], prepared[2], prepared[3])
                for spec, prepared in prepared_corrected_4e.items()
            ],
            balanced_samples_per_fold=(
                llm_run_config.balanced_samples_per_repeat
            ),
            balanced_parent_samples_per_fold=(
                llm_run_config.balanced_parent_samples_per_repeat
            ),
            family_stratified=llm_run_config.family_stratified_balanced,
        )
        print(
            "[CORRECTED 4E] Prebuilt and cross-validated all packet-prefix "
            "manifests before any model/client execution.",
            flush=True,
        )
    elif llm_run_config.budget_profile == "paper_mercury_3rep":
        for spec in llm_specs:
            prepared_paper_mercury_3rep[spec] = load_or_create_session_manifest(
                conn, spec
            )
        if len(prepared_paper_mercury_3rep) != 1:
            conn.close()
            raise RuntimeError(
                "paper_mercury_3rep must prebuild exactly one Mercury "
                "session-sequence manifest"
            )
        print(
            "[MERCURY 3REP] Prebuilt and recovery-bound the frozen Mercury "
            "manifest before run_start.",
            flush=True,
        )

    if run_llm:
        # The corpus/support gate is read-only and must run before a run_start
        # journal is created.  A rejected four-capture or sparse-capture corpus
        # therefore cannot leave a resumable-looking paid-run artifact.
        if split_mode == SOURCE_BALANCED_5FOLD:
            require_source_balanced_support(
                conn,
                require_uncapped_complete_extraction=not allow_capped_sensitivity,
            )
        workload = _estimate_llm_workload(
            llm_specs,
            context_modes,
            eval_mode,
            llm_run_config,
            split_mode,
            provider=provider,
        )
        configured_max_calls = llm_run_config.max_calls
        threshold = int(SESSION_CONFIG.get("llm_large_run_call_threshold", 1000))
        print("\nSession LLM preflight:")
        print(
            f"  profile={llm_run_config.budget_profile} | result_label={llm_run_config.result_label} | "
            f"family_stratified_balanced={llm_run_config.family_stratified_balanced}"
        )
        print(
            f"  variants={workload['variants']} | repeats={workload['repeats']} | "
            f"calls_per_repeat={workload['calls_per_repeat']} | "
            f"planned_decisions={workload['estimated_calls']} | "
            f"worst_case_http_attempts={workload['worst_case_http_attempts']}"
        )
        print(
            f"  throttle={workload['requests_per_minute']:.1f} requests/minute | "
            f"single_attempt_throttle_hours="
            f"{workload['minimum_single_attempt_throttle_hours']:.2f} | "
            f"max_attempts_throttle_only_hours="
            f"{workload['max_attempts_throttle_only_hours']:.2f} | "
            f"scheduled_retry_backoff_hours="
            f"{workload['scheduled_retry_backoff_hours']:.2f} | "
            f"max_attempt_schedule_lower_bound_hours="
            f"{workload['max_attempt_schedule_lower_bound_hours']:.2f} | "
            f"runtime_upper_bound={workload['runtime_upper_bound_status']}"
        )
        print(
            f"  run_id={llm_run_config.run_id} | "
            f"provider={str(provider).strip().lower()} | "
            f"model={llm_run_config.provider_model} | "
            f"api_replicates={llm_run_config.api_replicates} | "
            f"provider_api_path="
            f"{('openrouter_chat_completions' if str(provider).strip().lower() == 'openrouter' else ('anthropic_messages' if str(provider).strip().lower() == 'anthropic' else 'openai_responses'))} | "
            f"memory_family_mode={llm_run_config.memory_family_mode}"
        )
        print(
            f"  feature_sets={llm_run_config.feature_sets or 'all'} | "
            f"sample_units={llm_run_config.sample_units or 'all'} | "
            f"behavior_windows={llm_run_config.behavior_window_seconds or 'all'}"
        )
        print(
            f"  repeat_indices={llm_run_config.repeat_indices or 'all'} | "
            f"repeat_limit={llm_run_config.repeat_limit or 'none'}"
        )
        print(f"  partial checkpoint path={llm_partial_path}")
        print(f"  append-only call journal={llm_journal_path}")
        requested_model = str(llm_run_config.provider_model)
        recovery_manifest_bindings = None
        if llm_run_config.budget_profile == "corrected_4e":
            recovery_manifest_bindings = [
                _manifest_recovery_binding(spec, prepared[2])
                for spec, prepared in sorted(
                    prepared_corrected_4e.items(),
                    key=lambda item: int(item[0].prefix_packets or 0),
                )
            ]
        elif llm_run_config.budget_profile == "paper_mercury_3rep":
            recovery_manifest_bindings = [
                _manifest_recovery_binding(spec, prepared[2])
                for spec, prepared in sorted(
                    prepared_paper_mercury_3rep.items(),
                    key=lambda item: _spec_name(item[0]),
                )
            ]
        run_signature, run_signature_payload = _llm_recovery_signature(
            provider=provider,
            requested_model=requested_model,
            evaluation_mode=eval_mode,
            split_mode=split_mode,
            include_censored=include_censored,
            specs=llm_specs,
            context_modes=context_modes,
            allowed_repeats=allowed_repeats,
            run_config=llm_run_config,
            manifest_bindings=recovery_manifest_bindings,
        )
        print(f"  recovery_run_signature={run_signature}")
        if (
            configured_max_calls is not None
            and workload["estimated_calls"] > int(configured_max_calls)
        ):
            conn.close()
            raise RuntimeError(
                f"Planned decisions={workload['estimated_calls']} exceed the explicit "
                f"decision budget={configured_max_calls}. Narrow the run or raise "
                "--session-llm-max-calls deliberately."
            )
        try:
            _enforce_openrouter_free_workload(
                provider=provider,
                model=llm_run_config.provider_model,
                planned_decisions=int(workload["estimated_calls"]),
                dry_run=bool(dry_run),
            )
        except RuntimeError:
            conn.close()
            raise
        if workload["estimated_calls"] > threshold and not dry_run and not allow_large_llm_run:
            conn.close()
            raise RuntimeError(
                "Refusing to start a large Session LLM run without explicit opt-in. "
                f"Estimated calls={workload['estimated_calls']} exceeds safety threshold={threshold}. "
                "Rerun with --allow-large-llm-run, reduce SESSION_CONFIG LLM sample sizes, "
                "or run a narrower context/mode first."
            )
        # Create or consume recovery state only after all no-cost workload
        # guards pass. A rejected preflight must not leave a resumable-looking
        # journal behind.
        if not dry_run:
            if resume_llm_run:
                if llm_path.exists():
                    conn.close()
                    raise FileExistsError(
                        f"Final LLM artifact already exists; run is complete: {llm_path}"
                    )
                recovery_events = _load_llm_recovery_journal(
                    llm_journal_path,
                    expected_run_id=llm_run_config.run_id,
                    expected_run_signature=run_signature,
                    expected_wire_attempt_journal_schema_version=(
                        1
                        if _requires_write_ahead_wire_journal(
                            llm_run_config.budget_profile
                        )
                        else None
                    ),
                )
                print(
                    f"  recovery_completed_decisions={len(recovery_events)} | "
                    "recovery_interrupted_decisions="
                    f"{len(getattr(recovery_events, 'interruptions', {}))}",
                    flush=True,
                )
            else:
                existing = [
                    path
                    for path in (llm_path, llm_partial_path, llm_journal_path)
                    if path.exists()
                ]
                if existing:
                    conn.close()
                    raise FileExistsError(
                        "Refusing to overwrite or append to an existing LLM run ID; "
                        f"choose a new --session-run-id or use --session-resume. "
                        f"Existing artifacts={existing}"
                    )
                _append_call_journal(
                    llm_journal_path,
                    {
                        "record_type": "run_start",
                        "run_id": llm_run_config.run_id,
                        "run_signature": run_signature,
                        "run_signature_payload": run_signature_payload,
                        "invalid_output_policy": (
                            "retry schema-invalid outputs within the decision budget; "
                            "terminal invalid test outputs count as wrong; terminal invalid "
                            "validation outputs are excluded from threshold fitting"
                        ),
                    },
                )

    if run_local:
        local_algorithms = list(SESSION_CONFIG.get("local_algorithms", []))
        if llm_run_config.budget_profile == "corrected_4e":
            local_algorithms = list(
                (SESSION_CONFIG.get("llm_budget_profiles", {})
                 .get("corrected_4e", {})
                 .get("local_algorithms", ["RandomForestClassifier"]))
            )
        ensure_algorithms_available(local_algorithms)
        for spec in local_specs:
            exp_name = _spec_name(spec)
            try:
                if spec in prepared_corrected_4e:
                    dataset, feature_cols, manifest, manifest_path = (
                        prepared_corrected_4e[spec]
                    )
                else:
                    dataset, feature_cols, manifest, manifest_path = (
                        load_or_create_session_manifest(conn, spec)
                    )
            except SessionSplitFeasibilityError as exc:
                print(f"\n[UNSUPPORTED] {exp_name}: {exc}")
                local_results.append(
                    {
                        "experiment": exp_name,
                        "record_type": "unsupported",
                        "status": "infeasible_protocol_cell",
                        "reason": str(exc),
                        "split_mode": split_mode,
                        "evaluation_mode": eval_mode,
                        "feature_set": spec.feature_set,
                        "sample_unit": spec.sample_unit,
                        "window_seconds": spec.window_seconds,
                        "suite": "session_local",
                        **_pipeline_phase_metadata(spec.sample_unit),
                    }
                )
                continue
            local_results.extend(
                run_local_session_experiment(
                    dataset,
                    feature_cols,
                    manifest,
                    manifest_path,
                    experiment_name=exp_name,
                    algorithms=local_algorithms,
                    evaluation_mode=eval_mode,
                )
            )
            _print_session_local_table(local_results, exp_name)
        local_results.extend(_build_local_paired_differences(local_results))

    if run_llm:
        prepared_llm: dict[
            SessionDatasetSpec, tuple[pd.DataFrame, dict]
        ] = {}
        eligible_contexts_by_spec: dict[SessionDatasetSpec, list[str]] = {}
        for spec in llm_specs:
            try:
                if spec in prepared_corrected_4e:
                    dataset, _feature_cols, manifest, _manifest_path = (
                        prepared_corrected_4e[spec]
                    )
                elif spec in prepared_paper_mercury_3rep:
                    dataset, _feature_cols, manifest, _manifest_path = (
                        prepared_paper_mercury_3rep[spec]
                    )
                else:
                    dataset, _feature_cols, manifest, _manifest_path = (
                        load_or_create_session_manifest(conn, spec)
                    )
            except SessionSplitFeasibilityError as exc:
                exp_name = _spec_name(spec)
                print(f"\n[UNSUPPORTED] {exp_name}: {exc}")
                llm_results.append(
                    {
                        "experiment": exp_name,
                        "record_type": "unsupported",
                        "status": "infeasible_protocol_cell",
                        "reason": str(exc),
                        "split_mode": split_mode,
                        "evaluation_mode": eval_mode,
                        "feature_set": spec.feature_set,
                        "sample_unit": spec.sample_unit,
                        "window_seconds": spec.window_seconds,
                        "suite": "session_llm",
                        **_pipeline_phase_metadata(spec.sample_unit),
                    }
                )
                continue
            prepared_llm[spec] = (dataset, manifest)
            eligible_contexts_by_spec[spec] = [
                context_mode
                for context_mode in context_modes
                if not (
                    spec.sample_unit == "packet_ablation"
                    and context_mode == "memory"
                )
            ]

        variant_rows: dict[tuple[SessionDatasetSpec, str], list[dict]] = {
            (spec, context_mode): []
            for spec, eligible_contexts in eligible_contexts_by_spec.items()
            for context_mode in eligible_contexts
        }
        replicate_count = 1 if dry_run else llm_run_config.api_replicates

        def execute_variant(
            spec: SessionDatasetSpec,
            api_replicate_index: int,
            *,
            prefix_order: list[int] | None = None,
            prefix_position: int | None = None,
        ) -> None:
            dataset, manifest = prepared_llm[spec]
            ordered_contexts = _counterbalanced_context_order(
                eligible_contexts_by_spec[spec], api_replicate_index
            )
            for context_mode in ordered_contexts:
                exp_name = _spec_name(spec) + f"_{context_mode}"
                new_rows = run_llm_session_experiment(
                    dataset,
                    manifest,
                    experiment_name=exp_name,
                    provider=provider,
                    dry_run=dry_run,
                    evaluation_mode=eval_mode,
                    llm_context_mode=context_mode,
                    allowed_repeat_indices=allowed_repeats,
                    call_journal_path=None if dry_run else llm_journal_path,
                    balanced_samples_per_repeat=llm_run_config.balanced_samples_per_repeat,
                    balanced_parent_samples_per_repeat=(
                        llm_run_config.balanced_parent_samples_per_repeat
                    ),
                    deployment_validation_samples_per_repeat=llm_run_config.deployment_validation_samples_per_repeat,
                    deployment_test_samples_per_repeat=llm_run_config.deployment_test_samples_per_repeat,
                    family_stratified_balanced=llm_run_config.family_stratified_balanced,
                    api_replicate_index=api_replicate_index,
                    run_id=llm_run_config.run_id,
                    memory_family_mode=llm_run_config.memory_family_mode,
                    openai_api_path=llm_run_config.openai_api_path,
                    provider_model_override=(
                        llm_run_config.provider_model
                        if str(provider).strip().lower() == "openrouter"
                        else None
                    ),
                    summarise_results=False,
                    recovery_events=recovery_events,
                    prefix_execution_order=prefix_order,
                    prefix_execution_position=prefix_position,
                    write_ahead_wire_journal=(
                        _requires_write_ahead_wire_journal(
                            llm_run_config.budget_profile
                        )
                    ),
                )
                variant_rows[(spec, context_mode)].extend(new_rows)
                llm_results.extend(new_rows)
                if not dry_run:
                    _write_result_rows(llm_partial_path, llm_results)
                    print(
                        f"[CHECKPOINT] Session LLM partial rows={len(llm_results)} "
                        f"written to {llm_partial_path}",
                        flush=True,
                    )

        if llm_run_config.budget_profile == "corrected_4e":
            active_specs = list(prepared_llm)
            for api_replicate_index in range(replicate_count):
                ordered_specs = _counterbalanced_prefix_order(
                    active_specs, api_replicate_index
                )
                prefix_order = [
                    int(spec.prefix_packets or 0) for spec in ordered_specs
                ]
                for prefix_position, spec in enumerate(ordered_specs):
                    execute_variant(
                        spec,
                        api_replicate_index,
                        prefix_order=prefix_order,
                        prefix_position=prefix_position,
                    )
        else:
            for spec in prepared_llm:
                for api_replicate_index in range(replicate_count):
                    execute_variant(spec, api_replicate_index)

        for (spec, context_mode), rows_for_variant in variant_rows.items():
            if rows_for_variant:
                exp_name = _spec_name(spec) + f"_{context_mode}"
                llm_results.extend(
                    _summarise_llm_rows(rows_for_variant, exp_name)
                )
        if not dry_run:
            _write_result_rows(llm_partial_path, llm_results)

        llm_results.extend(_build_llm_context_paired_differences(llm_results))
        if recovery_events:
            unconsumed_interruptions = len(
                getattr(recovery_events, "interruptions", {})
            )
            conn.close()
            raise RuntimeError(
                "Recovery journal contains completed/interrupted decisions outside "
                "the requested run matrix; "
                f"unconsumed_completed={len(recovery_events)}, "
                f"unconsumed_interrupted={unconsumed_interruptions}"
            )

    if prepare_finetune:
        dataset, _feature_cols, manifest, _manifest_path = load_or_create_session_manifest(conn, finetune_spec)
        finetune_metadata = export_finetune_corpus(
            dataset,
            manifest,
            output_stem=_spec_name(finetune_spec).lower(),
        )
        if start_finetune_job:
            job_info = create_openai_finetune_job(
                training_path=finetune_metadata["train_path"],
                validation_path=finetune_metadata["validation_path"],
            )
            finetune_metadata.update(job_info)
        if finetuned_model:
            eval_repeat_index = int(SESSION_CONFIG.get("finetune_eval_repeat_index", 0))
            finetune_experiment = _spec_name(finetune_spec) + "_finetuned_blind"
            llm_results.extend(
                run_llm_session_experiment(
                    dataset,
                    manifest,
                    experiment_name=finetune_experiment,
                    provider="openai",
                    dry_run=dry_run,
                    evaluation_mode=eval_mode,
                    llm_context_mode="blind",
                    model_override=finetuned_model,
                    allowed_repeat_indices={eval_repeat_index},
                    call_journal_path=None if dry_run else llm_journal_path,
                    balanced_samples_per_repeat=llm_run_config.balanced_samples_per_repeat,
                    deployment_validation_samples_per_repeat=llm_run_config.deployment_validation_samples_per_repeat,
                    deployment_test_samples_per_repeat=llm_run_config.deployment_test_samples_per_repeat,
                    family_stratified_balanced=llm_run_config.family_stratified_balanced,
                )
            )
            finetune_metadata["evaluation_repeat_index"] = eval_repeat_index
            finetune_metadata["evaluation_scope"] = (
                "held-out test split from the exported fine-tune fold"
            )

    if dry_run and run_llm and not run_local and not prepare_finetune and not finetuned_model:
        print("\nSession LLM dry-run complete; no result or report files were written.")
        conn.close()
        return

    if run_local:
        _write_result_rows(local_path, local_results)
    else:
        local_results = _load_existing_result_rows(
            local_path, expected_split_mode=split_mode
        )

    wrote_llm_results = (run_llm or bool(finetuned_model)) and not dry_run
    if wrote_llm_results:
        _write_result_rows(llm_path, llm_results)
    else:
        llm_results = _load_existing_result_rows(
            llm_path, expected_split_mode=split_mode
        )

    write_session_report(
        local_results,
        llm_results,
        finetune_metadata,
        report_path,
        evaluation_mode=eval_mode,
    )
    print(f"\nSession local results available at: {local_path}")
    print(f"Session LLM results available at:   {llm_path}")
    print(f"Session report saved to:            {report_path}")
    conn.close()
