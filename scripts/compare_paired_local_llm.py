#!/usr/bin/env python3
"""Score local and LLM detectors on the exact same frozen test decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import SESSION_CONFIG
from src.classical_ml_v2 import SHORT_NAMES
from src.session_experiments import _select_threshold_from_validation

RESULTS_DIR = PROJECT_ROOT / "results"


def _required_local_algorithms() -> set[str]:
    return {
        str(SHORT_NAMES.get(name, name))
        for name in SESSION_CONFIG.get("local_algorithms", [])
    }


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return payload


def _f1(truth: list[int], prediction: list[int]) -> float:
    tp = sum(t == 1 and p == 1 for t, p in zip(truth, prediction))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, prediction))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, prediction))
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def _metrics(truth: list[int], prediction: list[int]) -> dict:
    if not truth:
        raise ValueError("Cannot score an empty paired set")
    return {
        "n": len(truth),
        "accuracy": float(np.mean(np.asarray(truth) == np.asarray(prediction))),
        "f1_positive": _f1(truth, prediction),
    }


def _variant_key(row: dict) -> tuple:
    return (
        str(row.get("feature_set")),
        str(row.get("sample_unit")),
        row.get("window_seconds"),
        str(row.get("evaluation_mode")),
        str(row.get("split_mode")),
        int(row.get("fold_index", row.get("repeat_index", -1))),
        int(row["packet_id"]),
    )


def _fold_variant_key(row: dict) -> tuple:
    return _variant_key(row)[:-1]


def _llm_condition_key(row: dict) -> tuple:
    return (
        str(row.get("experiment")),
        str(row.get("llm_context_mode", "blind")),
        int(row.get("api_replicate_index", 0)),
        *_fold_variant_key(row),
    )


def _require_same_manifest(local: dict, llm: dict, key: tuple) -> str:
    local_hash = str(local.get("manifest_hash") or "").strip()
    llm_hash = str(llm.get("manifest_hash") or "").strip()
    if not local_hash or not llm_hash:
        raise RuntimeError(f"Missing manifest_hash for paired key={key}")
    if local_hash != llm_hash:
        raise RuntimeError(
            f"Manifest mismatch for paired key={key}: local={local_hash}, llm={llm_hash}"
        )
    local_content_hash = str(local.get("cohort_content_hash") or "").strip()
    llm_content_hash = str(llm.get("cohort_content_hash") or "").strip()
    if not local_content_hash or not llm_content_hash:
        raise RuntimeError(f"Missing cohort_content_hash for paired key={key}")
    if local_content_hash != llm_content_hash:
        raise RuntimeError(
            f"Cohort-content mismatch for paired key={key}: "
            f"local={local_content_hash}, llm={llm_content_hash}"
        )
    local_input_hash = str(local.get("model_input_content_hash") or "").strip()
    llm_input_hash = str(llm.get("model_input_content_hash") or "").strip()
    if not local_input_hash or not llm_input_hash:
        raise RuntimeError(f"Missing model-input content hash for paired key={key}")
    if local_input_hash != llm_input_hash:
        raise RuntimeError(
            f"Model-input mismatch for paired key={key}: "
            f"local={local_input_hash}, llm={llm_input_hash}"
        )
    local_extraction = str(
        local.get("database_extraction_fingerprint") or ""
    ).strip()
    llm_extraction = str(llm.get("database_extraction_fingerprint") or "").strip()
    if not local_extraction or not llm_extraction:
        raise RuntimeError(f"Missing database extraction fingerprint for paired key={key}")
    if local_extraction != llm_extraction:
        raise RuntimeError(
            f"Database extraction mismatch for paired key={key}: "
            f"local={local_extraction}, llm={llm_extraction}"
        )
    for identity_field in ("session_id", "dataset_id"):
        if int(local[identity_field]) != int(llm[identity_field]):
            raise RuntimeError(
                f"{identity_field} mismatch for paired key={key}: "
                f"local={local[identity_field]}, llm={llm[identity_field]}"
            )
    return local_hash


def _require_artifact_scope(
    rows: list[dict],
    *,
    artifact: str,
    split_mode: str,
    evaluation_mode: str,
    include_censored: bool,
) -> None:
    expected = {
        "split_mode": str(split_mode),
        "evaluation_mode": str(evaluation_mode),
        "include_censored": bool(include_censored),
    }
    for row in rows:
        observed = {
            "split_mode": str(row.get("split_mode")),
            "evaluation_mode": str(row.get("evaluation_mode")),
            "include_censored": row.get("include_censored"),
        }
        if observed != expected:
            raise RuntimeError(
                f"{artifact} row does not match requested comparison scope: "
                f"expected={expected}, observed={observed}"
            )


def _resolve_llm_path(explicit: str | None, run_id: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if not run_id:
        raise ValueError("Supply --llm or --llm-run-id")
    matches = sorted(RESULTS_DIR.glob(f"session_llm_results_*_{run_id}.json"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one LLM artifact for run_id={run_id!r}; found {matches}"
        )
    return matches[0]


def _resolve_local_path(
    explicit: str | None,
    run_id: str | None,
    split_mode: str,
    evaluation_mode: str,
    include_censored: bool,
) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if not run_id:
        raise ValueError("Supply --local or --local-run-id")
    censor_label = "include_censored" if include_censored else "exclude_censored"
    path = RESULTS_DIR / (
        f"session_local_results_{split_mode}_{evaluation_mode}_{censor_label}_{run_id}.json"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", default=None, help="Session local result JSON")
    parser.add_argument("--local-run-id", default=None, help="Resolve corrected local artifact")
    parser.add_argument("--llm", default=None, help="Session LLM result JSON")
    parser.add_argument("--llm-run-id", default=None, help="Resolve one LLM artifact by run ID")
    parser.add_argument("--split-mode", default="source_balanced_5fold")
    parser.add_argument("--evaluation-mode", default="balanced")
    parser.add_argument("--include-censored", action="store_true")
    parser.add_argument(
        "--primary-local-algorithm",
        default="RF",
        help="Predeclared primary local comparator; other algorithms are secondary",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    local_path = _resolve_local_path(
        args.local,
        args.local_run_id,
        args.split_mode,
        args.evaluation_mode,
        args.include_censored,
    )
    llm_path = _resolve_llm_path(args.llm, args.llm_run_id)
    all_local_rows = _load(local_path)
    local_rows = [
        row for row in all_local_rows
        if row.get("record_type") == "sample_prediction"
    ]
    local_validation_rows = [
        row for row in all_local_rows
        if row.get("record_type") == "validation_prediction"
    ]
    all_llm_rows = _load(llm_path)
    llm_rows = [
        row for row in all_llm_rows
        if row.get("record_type") in {None, "test_prediction"}
    ]
    llm_validation_rows = [
        row for row in all_llm_rows
        if row.get("record_type") == "validation_prediction"
    ]
    if not local_rows:
        raise RuntimeError(
            "Local artifact has no sample_prediction rows; rerun Phase 7 local with corrected code"
        )
    if not llm_rows:
        raise RuntimeError("LLM artifact has no test_prediction rows")
    _require_artifact_scope(
        local_rows + local_validation_rows,
        artifact="local",
        split_mode=args.split_mode,
        evaluation_mode=args.evaluation_mode,
        include_censored=args.include_censored,
    )
    _require_artifact_scope(
        llm_rows + llm_validation_rows,
        artifact="LLM",
        split_mode=args.split_mode,
        evaluation_mode=args.evaluation_mode,
        include_censored=args.include_censored,
    )

    local_index: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in local_rows:
        key = _variant_key(row)
        algorithm = str(row["algorithm"])
        if algorithm in local_index[key]:
            raise RuntimeError(
                f"Duplicate local test row for algorithm={algorithm}, key={key}"
            )
        local_index[key][algorithm] = row
    expected_algorithms = _required_local_algorithms()
    observed_artifact_algorithms = {str(row["algorithm"]) for row in local_rows}
    if not expected_algorithms:
        raise RuntimeError("Corrected protocol declares no required local algorithms")
    if observed_artifact_algorithms != expected_algorithms:
        raise RuntimeError(
            "Local artifact does not contain the complete predeclared algorithm set; "
            f"missing={sorted(expected_algorithms - observed_artifact_algorithms)}, "
            f"unexpected={sorted(observed_artifact_algorithms - expected_algorithms)}"
        )
    primary_local_algorithm = str(args.primary_local_algorithm).strip()
    if primary_local_algorithm not in expected_algorithms:
        raise RuntimeError(
            f"Primary local comparator {primary_local_algorithm!r} is absent; "
            f"available={sorted(expected_algorithms)}"
        )
    local_validation_index: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in local_validation_rows:
        key = _variant_key(row)
        algorithm = str(row["algorithm"])
        if algorithm in local_validation_index[key]:
            raise RuntimeError(
                f"Duplicate local validation row for algorithm={algorithm}, key={key}"
            )
        local_validation_index[key][algorithm] = row

    for llm in llm_rows:
        key = _variant_key(llm)
        observed = set(local_index.get(key, {}))
        if observed != expected_algorithms:
            raise RuntimeError(
                "Every exact LLM test decision must have the same complete local "
                f"algorithm set; key={key}, missing={sorted(expected_algorithms - observed)}, "
                f"unexpected={sorted(observed - expected_algorithms)}"
            )
    if str(args.evaluation_mode).strip().lower() == "deployment":
        for llm in llm_validation_rows:
            key = _variant_key(llm)
            observed = set(local_validation_index.get(key, {}))
            if observed != expected_algorithms:
                raise RuntimeError(
                    "Every exact LLM validation decision must have the same complete "
                    f"local algorithm set; key={key}, "
                    f"missing={sorted(expected_algorithms - observed)}, "
                    f"unexpected={sorted(observed - expected_algorithms)}"
                )

    for rows, stage in ((llm_rows, "test"), (llm_validation_rows, "validation")):
        seen: set[tuple] = set()
        for row in rows:
            key = (*_llm_condition_key(row), int(row["packet_id"]))
            if key in seen:
                raise RuntimeError(f"Duplicate LLM {stage} decision for key={key}")
            seen.add(key)

    paired_local_thresholds: dict[tuple, float] = {}
    paired_local_common_valid_thresholds: dict[tuple, float] = {}
    paired_local_calibration_counts: dict[tuple, dict] = {}
    if str(args.evaluation_mode).strip().lower() == "deployment":
        if not local_validation_rows:
            raise RuntimeError(
                "Deployment pairing requires corrected local validation_prediction rows; "
                "rerun Phase 7 local with the corrected code"
            )
        if not llm_validation_rows:
            raise RuntimeError(
                "Deployment pairing requires LLM validation_prediction rows"
            )
        llm_validation_groups: dict[tuple, list[dict]] = defaultdict(list)
        for row in llm_validation_rows:
            llm_validation_groups[_llm_condition_key(row)].append(row)
        for condition_key, rows in llm_validation_groups.items():
            # Primary local calibration is independent of whether the LLM
            # returned parseable JSON. It uses every prespecified LLM
            # validation ID. Otherwise an LLM failure would silently alter a
            # deterministic local detector's threshold.
            calibration_rows = list(rows)
            common_valid_rows = [
                row for row in rows if bool(row.get("calibration_included", True))
            ]
            paired_local_calibration_counts[condition_key] = {
                "planned_validation_count": int(len(calibration_rows)),
                "llm_valid_validation_count": int(len(common_valid_rows)),
                "llm_invalid_validation_count": int(
                    len(calibration_rows) - len(common_valid_rows)
                ),
            }
            for algorithm in sorted(expected_algorithms):
                def threshold_for(selected_rows: list[dict]) -> float:
                    truths: list[int] = []
                    scores: list[float] = []
                    for llm in selected_rows:
                        key = _variant_key(llm)
                        local = local_validation_index.get(key, {}).get(algorithm)
                        if local is None:
                            raise RuntimeError(
                                "Missing local validation score for "
                                f"algorithm={algorithm}, key={key}"
                            )
                        _require_same_manifest(local, llm, key)
                        if int(local["ground_truth"]) != int(llm["ground_truth"]):
                            raise RuntimeError(
                                "Validation ground-truth mismatch for "
                                f"paired key={key}"
                            )
                        truths.append(int(local["ground_truth"]))
                        scores.append(float(local["positive_score"]))
                    if len(set(truths)) < 2:
                        return 0.5
                    threshold, _details = _select_threshold_from_validation(
                        np.asarray(truths, dtype=int), np.asarray(scores, dtype=float)
                    )
                    return float(threshold)

                threshold_key = (algorithm, *condition_key)
                paired_local_thresholds[threshold_key] = threshold_for(
                    calibration_rows
                )
                paired_local_common_valid_thresholds[threshold_key] = threshold_for(
                    common_valid_rows
                )
    paired: list[dict] = []
    for llm in llm_rows:
        key = _variant_key(llm)
        algorithms = local_index[key]
        for algorithm, local in sorted(algorithms.items()):
            manifest_hash = _require_same_manifest(local, llm, key)
            if int(local["ground_truth"]) != int(llm["ground_truth"]):
                raise RuntimeError(f"Ground-truth mismatch for paired key={key}")
            if str(args.evaluation_mode).strip().lower() == "deployment":
                threshold_key = (algorithm, *_llm_condition_key(llm))
                if threshold_key not in paired_local_thresholds:
                    raise RuntimeError(
                        f"Missing exact-subset local threshold for key={threshold_key}"
                    )
                local_threshold = paired_local_thresholds[threshold_key]
                local_prediction = int(float(local["positive_score"]) >= local_threshold)
                common_valid_local_threshold = (
                    paired_local_common_valid_thresholds[threshold_key]
                )
                common_valid_local_prediction = int(
                    float(local["positive_score"]) >= common_valid_local_threshold
                )
                calibration_counts = paired_local_calibration_counts[
                    _llm_condition_key(llm)
                ]
            else:
                local_threshold = 0.5
                local_prediction = int(float(local["positive_score"]) >= local_threshold)
                common_valid_local_threshold = None
                common_valid_local_prediction = None
                calibration_counts = None
                if local_prediction != int(local["prediction"]):
                    raise RuntimeError(
                        f"Stored balanced local prediction is inconsistent for paired key={key}"
                    )
            llm_raw_prediction = int(llm.get("prediction", -1))
            llm_output_valid = llm_raw_prediction in {0, 1}
            llm_prediction_for_scoring = (
                llm_raw_prediction
                if llm_output_valid
                else 1 - int(llm["ground_truth"])
            )
            paired.append(
                {
                    "algorithm": algorithm,
                    "llm_experiment": llm["experiment"],
                    "llm_context_mode": llm.get("llm_context_mode", "blind"),
                    "requested_provider": llm.get("requested_provider"),
                    "requested_model": llm.get("requested_model"),
                    "returned_model": llm.get("model"),
                    "run_id": llm.get("run_id"),
                    "api_replicate_index": int(llm.get("api_replicate_index", 0)),
                    "fold_index": int(llm["fold_index"]),
                    "packet_id": int(llm["packet_id"]),
                    "session_id": int(llm["session_id"]),
                    "dataset_id": int(llm["dataset_id"]),
                    "feature_set": llm.get("feature_set"),
                    "sample_unit": llm.get("sample_unit"),
                    "window_seconds": llm.get("window_seconds"),
                    "evaluation_mode": llm.get("evaluation_mode"),
                    "split_mode": llm.get("split_mode"),
                    "held_out_scenario_metadata_name": llm.get(
                        "held_out_scenario_metadata_name"
                    ),
                    "manifest_hash": manifest_hash,
                    "database_extraction_fingerprint": str(
                        llm["database_extraction_fingerprint"]
                    ),
                    "model_input_content_hash": str(
                        llm["model_input_content_hash"]
                    ),
                    "ground_truth": int(llm["ground_truth"]),
                    "local_prediction": local_prediction,
                    "local_positive_score": float(local["positive_score"]),
                    "local_selected_threshold_on_exact_llm_validation_subset": float(
                        local_threshold
                    ),
                    "local_threshold_protocol": (
                        "all_planned_exact_llm_validation_ids_independent_of_llm_validity"
                        if calibration_counts is not None
                        else "fixed_0.5_balanced"
                    ),
                    "local_common_valid_validation_sensitivity_threshold": (
                        None
                        if common_valid_local_threshold is None
                        else float(common_valid_local_threshold)
                    ),
                    "local_common_valid_validation_sensitivity_prediction": (
                        common_valid_local_prediction
                    ),
                    "local_calibration_counts": calibration_counts,
                    "llm_prediction": llm_raw_prediction,
                    "llm_prediction_for_scoring": llm_prediction_for_scoring,
                    "llm_output_valid": llm_output_valid,
                    "llm_invalid_reason": (
                        None
                        if llm_output_valid
                        else str(
                            llm.get("invalid_output_reason")
                            or llm.get("reasoning")
                            or llm.get("provider_stop_reason")
                            or "unspecified_terminal_invalid_output"
                        )
                    ),
                    "llm_positive_score": llm.get("positive_score"),
                }
            )
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in paired:
        grouped[
            (
                row["algorithm"],
                row["llm_experiment"],
                row["llm_context_mode"],
                row["api_replicate_index"],
            )
        ].append(row)
    comparisons: list[dict] = []
    for key, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        truth = [row["ground_truth"] for row in rows]
        local_prediction = [row["local_prediction"] for row in rows]
        common_valid_local_prediction = [
            row["local_common_valid_validation_sensitivity_prediction"]
            for row in rows
        ]
        llm_raw_prediction = [row["llm_prediction"] for row in rows]
        llm_prediction = [row["llm_prediction_for_scoring"] for row in rows]
        invalid_count = sum(value not in {0, 1} for value in llm_raw_prediction)
        local_metrics = _metrics(truth, local_prediction)
        llm_metrics = _metrics(truth, llm_prediction)
        common_valid_sensitivity = None
        if all(value is not None for value in common_valid_local_prediction):
            common_valid_metrics = _metrics(
                truth, [int(value) for value in common_valid_local_prediction]
            )
            common_valid_sensitivity = {
                "local": common_valid_metrics,
                "delta_accuracy_llm_minus_local": (
                    llm_metrics["accuracy"] - common_valid_metrics["accuracy"]
                ),
                "delta_f1_positive_llm_minus_local": (
                    llm_metrics["f1_positive"]
                    - common_valid_metrics["f1_positive"]
                ),
            }
        local_only = sum(
            lp == t and gp != t
            for t, lp, gp in zip(truth, local_prediction, llm_prediction)
        )
        llm_only = sum(
            gp == t and lp != t
            for t, lp, gp in zip(truth, local_prediction, llm_prediction)
        )
        sample_hash = hashlib.sha256(
            json.dumps(
                sorted((row["fold_index"], row["packet_id"]) for row in rows),
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
        comparisons.append(
            {
                "algorithm": key[0],
                "analysis_role": (
                    "primary"
                    if key[0] == primary_local_algorithm
                    else "prespecified_secondary"
                ),
                "llm_experiment": key[1],
                "llm_context_mode": key[2],
                "api_replicate_index": key[3],
                "paired_sample_hash": sample_hash,
                "invalid_output_policy": "terminal invalid LLM outputs count as wrong",
                "llm_invalid_count": int(invalid_count),
                "llm_valid_count": int(len(rows) - invalid_count),
                "llm_invalid_rate": float(invalid_count / len(rows)),
                "local": local_metrics,
                "llm": llm_metrics,
                "delta_accuracy_llm_minus_local": llm_metrics["accuracy"]
                - local_metrics["accuracy"],
                "delta_f1_positive_llm_minus_local": llm_metrics["f1_positive"]
                - local_metrics["f1_positive"],
                "mcnemar_local_only_correct": int(local_only),
                "mcnemar_llm_only_correct": int(llm_only),
                "common_valid_validation_calibration_sensitivity": (
                    common_valid_sensitivity
                ),
            }
        )

    run_id = str(llm_rows[0].get("run_id") or args.llm_run_id or "paired")
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else RESULTS_DIR / f"session_paired_local_llm_{run_id}.json"
    )
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite paired comparison: {output_path}")
    payload = {
        "schema_version": 4,
        "paired_on": (
            "feature set, sample unit, window, evaluation mode, split mode, "
            "fold index, manifest hash, and exact frozen sample ID"
        ),
        "threshold_pairing": (
            "balanced: local threshold 0.5 versus the LLM provider's categorical "
            "decision (no LLM threshold); deployment: each local algorithm's "
            "primary threshold is recomputed on every prespecified exact LLM "
            "validation ID separately for each LLM condition and API replicate, "
            "independent of LLM output validity. An explicitly labeled sensitivity "
            "recomputes the local threshold on only LLM-valid validation IDs; if a "
            "threshold subset has fewer than two classes it uses the predeclared "
            "0.5 fallback. The LLM's own validation policy excludes terminal-invalid "
            "outputs and uses its independently predeclared 0.5 fallback when needed"
        ),
        "invalid_output_policy": (
            "A terminal API/schema-invalid LLM decision remains in the exact paired "
            "cohort and is scored as incorrect (1-ground_truth). Invalid counts, rates, "
            "raw decisions, and reasons are retained; runs are never selected for being clean."
        ),
        "local_artifact": str(local_path),
        "llm_artifact": str(llm_path),
        "run_id": run_id,
        "primary_local_algorithm": primary_local_algorithm,
        "n_paired_decisions": len(paired),
        "comparisons": comparisons,
        "paired_decisions": paired,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    temporary.replace(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
