#!/usr/bin/env python3
"""Fail closed on same-decision pairing across corrected LLM feature families."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


_IDENTITY_FIELDS = (
    "session_id",
    "dataset_id",
    "ground_truth",
    "held_out_scenario_metadata_name",
    "partition_identity_hash",
    "cohort_content_hash",
    "database_extraction_fingerprint",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise ValueError(f"Expected a JSON list of row objects: {path}")
    rows = [row for row in payload if row.get("record_type") == "test_prediction"]
    if not rows:
        raise RuntimeError(f"Artifact has no test_prediction rows: {path}")
    return rows


def _decision_key(row: dict) -> tuple:
    return (
        str(row.get("llm_context_mode") or ""),
        int(row.get("api_replicate_index", -1)),
        int(row.get("fold_index", -1)),
        int(row.get("packet_id", -1)),
    )


def _scored_prediction(row: dict) -> int:
    truth = int(row["ground_truth"])
    prediction = int(row.get("prediction", -1))
    return prediction if prediction in {0, 1} else 1 - truth


def _metrics(rows: list[dict]) -> dict:
    tn = fp = fn = tp = invalid = 0
    for row in rows:
        truth = int(row["ground_truth"])
        raw_prediction = int(row.get("prediction", -1))
        prediction = _scored_prediction(row)
        invalid += int(raw_prediction not in {0, 1})
        if truth == 1 and prediction == 1:
            tp += 1
        elif truth == 0 and prediction == 0:
            tn += 1
        elif truth == 0:
            fp += 1
        else:
            fn += 1
    return {
        "n": int(len(rows)),
        "accuracy": float((tp + tn) / max(len(rows), 1)),
        "f1_positive": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "terminal_invalid_count": int(invalid),
        "terminal_invalid_rate": float(invalid / max(len(rows), 1)),
    }


def _index_artifact(
    rows: list[dict],
    *,
    expected_feature_set: str,
    expected_provider: str,
    expected_model: str,
    contexts: set[str],
    api_replicates: int,
    folds: int,
    test_per_fold: int,
) -> tuple[dict[tuple, dict], dict]:
    expected_scope = {
        "feature_set": expected_feature_set,
        "sample_unit": "session_sequence",
        "window_seconds": None,
        "evaluation_mode": "balanced",
        "split_mode": "source_balanced_5fold",
    }
    expected_replicates = set(range(api_replicates))
    expected_folds = set(range(folds))
    index: dict[tuple, dict] = {}
    by_cell: defaultdict[tuple, list[dict]] = defaultdict(list)
    identity_by_fold_session: dict[tuple[int, int], tuple] = {}
    membership_by_context_replicate: defaultdict[tuple[str, int], set[tuple[int, int]]] = (
        defaultdict(set)
    )
    partition_hashes_by_fold: defaultdict[int, set[str]] = defaultdict(set)
    for row in rows:
        observed_scope = {field: row.get(field) for field in expected_scope}
        if observed_scope != expected_scope:
            raise RuntimeError(
                f"{expected_feature_set} artifact scope mismatch: "
                f"{observed_scope} != {expected_scope}"
            )
        if str(row.get("requested_provider") or "") != expected_provider:
            raise RuntimeError(f"{expected_feature_set} artifact provider mismatch")
        if str(row.get("requested_model") or "") != expected_model:
            raise RuntimeError(f"{expected_feature_set} artifact model mismatch")
        if str(row.get("llm_context_mode") or "") not in contexts:
            raise RuntimeError(f"{expected_feature_set} artifact has a foreign context")
        if int(row.get("api_replicate_index", -1)) not in expected_replicates:
            raise RuntimeError(f"{expected_feature_set} artifact has a foreign replicate")
        if int(row.get("fold_index", -1)) not in expected_folds:
            raise RuntimeError(f"{expected_feature_set} artifact has a foreign fold")
        if int(row.get("packet_id", -1)) != int(row.get("session_id", -2)):
            raise RuntimeError(
                f"{expected_feature_set} session-sequence row has packet/session mismatch"
            )
        for field in (
            "manifest_hash",
            "model_input_content_hash",
            *_IDENTITY_FIELDS,
        ):
            if row.get(field) is None or str(row.get(field)) == "":
                raise RuntimeError(f"{expected_feature_set} artifact lacks {field}")
        truth = int(row["ground_truth"])
        if truth not in {0, 1}:
            raise RuntimeError(f"{expected_feature_set} artifact has a non-binary label")
        key = _decision_key(row)
        if key in index:
            raise RuntimeError(
                f"Duplicate {expected_feature_set} decision key={key}"
            )
        index[key] = row
        by_cell[key[:3]].append(row)
        fold_session = (int(row["fold_index"]), int(row["packet_id"]))
        frozen_identity = tuple(row.get(field) for field in _IDENTITY_FIELDS)
        prior_identity = identity_by_fold_session.setdefault(
            fold_session, frozen_identity
        )
        if prior_identity != frozen_identity:
            raise RuntimeError(
                f"{expected_feature_set} artifact changes frozen identity across "
                f"contexts/replicates for fold/session={fold_session}"
            )
        membership_by_context_replicate[
            (str(row["llm_context_mode"]), int(row["api_replicate_index"]))
        ].add(fold_session)
        partition_hashes_by_fold[int(row["fold_index"])].add(
            str(row["partition_identity_hash"])
        )

    expected_count = len(contexts) * api_replicates * folds * test_per_fold
    if len(index) != expected_count:
        raise RuntimeError(
            f"{expected_feature_set} decision count mismatch: "
            f"{len(index)} != {expected_count}"
        )
    expected_cells = {
        (context, replicate, fold)
        for context in contexts
        for replicate in expected_replicates
        for fold in expected_folds
    }
    if set(by_cell) != expected_cells:
        raise RuntimeError(f"{expected_feature_set} artifact has an incomplete cell set")
    for cell, cell_rows in by_cell.items():
        if len(cell_rows) != test_per_fold:
            raise RuntimeError(
                f"{expected_feature_set} cell={cell} count mismatch: "
                f"{len(cell_rows)} != {test_per_fold}"
            )
        support = Counter(int(row["ground_truth"]) for row in cell_rows)
        if support != Counter({0: test_per_fold // 2, 1: test_per_fold // 2}):
            raise RuntimeError(
                f"{expected_feature_set} cell={cell} is not exactly balanced: {support}"
            )
    membership_sets = list(membership_by_context_replicate.values())
    if not membership_sets or any(
        membership != membership_sets[0] for membership in membership_sets[1:]
    ):
        raise RuntimeError(
            f"{expected_feature_set} artifact does not reuse the exact same "
            "fold/session membership across contexts and API replicates"
        )
    expected_per_condition = int(folds) * int(test_per_fold)
    if len(membership_sets[0]) != expected_per_condition:
        raise RuntimeError(
            f"{expected_feature_set} frozen condition membership mismatch: "
            f"{len(membership_sets[0])} != {expected_per_condition}"
        )
    if set(partition_hashes_by_fold) != expected_folds or any(
        len(values) != 1 for values in partition_hashes_by_fold.values()
    ):
        raise RuntimeError(
            f"{expected_feature_set} artifact does not bind exactly one partition "
            "identity to each fold"
        )

    audit = {
        "feature_set": expected_feature_set,
        "n_decisions": int(len(index)),
        "n_unique_fold_sessions": int(len(identity_by_fold_session)),
        "decision_count_interpretation": (
            "unique held-out sessions are repeated across prompt contexts and "
            "same-input API replicates"
        ),
        "manifest_hashes": sorted({str(row["manifest_hash"]) for row in rows}),
        "model_input_content_hashes": sorted(
            {str(row["model_input_content_hash"]) for row in rows}
        ),
        "cohort_content_hashes": sorted(
            {str(row["cohort_content_hash"]) for row in rows}
        ),
        "database_extraction_fingerprints": sorted(
            {str(row["database_extraction_fingerprint"]) for row in rows}
        ),
        "partition_identity_hashes": sorted(
            {str(row["partition_identity_hash"]) for row in rows}
        ),
        "run_ids": sorted({str(row.get("run_id") or "") for row in rows}),
    }
    for field in (
        "manifest_hashes",
        "model_input_content_hashes",
        "cohort_content_hashes",
        "database_extraction_fingerprints",
        "run_ids",
    ):
        if len(audit[field]) != 1 or not audit[field][0]:
            raise RuntimeError(
                f"{expected_feature_set} artifact mixes or omits {field}: "
                f"{audit[field]}"
            )
    if len(audit["partition_identity_hashes"]) != folds:
        raise RuntimeError(
            f"{expected_feature_set} artifact does not bind one partition per fold"
        )
    return index, audit


def _validate_cross_feature_pair(
    reference: dict[tuple, dict],
    candidate: dict[tuple, dict],
    *,
    common_api_replicate_indices: set[int] | None = None,
) -> tuple[str, list[dict]]:
    if common_api_replicate_indices is None:
        reference_scope = reference
        candidate_scope = candidate
    else:
        common_replicates = {
            int(value) for value in common_api_replicate_indices
        }
        if not common_replicates:
            raise ValueError("Cross-feature comparison requires a common API replicate")
        reference_scope = {
            key: row for key, row in reference.items() if int(key[1]) in common_replicates
        }
        candidate_scope = {
            key: row for key, row in candidate.items() if int(key[1]) in common_replicates
        }
        observed_reference_replicates = {
            int(key[1]) for key in reference_scope
        }
        observed_candidate_replicates = {
            int(key[1]) for key in candidate_scope
        }
        if (
            observed_reference_replicates != common_replicates
            or observed_candidate_replicates != common_replicates
        ):
            raise RuntimeError(
                "Cross-feature artifact is missing a declared common API replicate: "
                f"expected={sorted(common_replicates)}, "
                f"reference={sorted(observed_reference_replicates)}, "
                f"candidate={sorted(observed_candidate_replicates)}"
            )
    if set(reference_scope) != set(candidate_scope):
        raise RuntimeError(
            "Cross-feature decision sets differ: "
            f"reference-only={list(set(reference_scope) - set(candidate_scope))[:3]}, "
            f"candidate-only={list(set(candidate_scope) - set(reference_scope))[:3]}"
        )
    identity_payload = []
    grouped: defaultdict[tuple, list[tuple[dict, dict]]] = defaultdict(list)
    for key in sorted(reference_scope):
        left = reference_scope[key]
        right = candidate_scope[key]
        for field in _IDENTITY_FIELDS:
            if left.get(field) != right.get(field):
                raise RuntimeError(
                    f"Cross-feature identity mismatch for field={field}, key={key}"
                )
        identity_payload.append(
            [*key, *[left.get(field) for field in _IDENTITY_FIELDS]]
        )
        grouped[key[:2]].append((left, right))

    comparisons = []
    for (context, replicate), pairs in sorted(grouped.items()):
        reference_rows = [pair[0] for pair in pairs]
        candidate_rows = [pair[1] for pair in pairs]
        reference_metrics = _metrics(reference_rows)
        candidate_metrics = _metrics(candidate_rows)
        comparisons.append(
            {
                "llm_context_mode": context,
                "api_replicate_index": int(replicate),
                "reference": reference_metrics,
                "candidate": candidate_metrics,
                "delta_accuracy_candidate_minus_reference": float(
                    candidate_metrics["accuracy"] - reference_metrics["accuracy"]
                ),
                "delta_f1_positive_candidate_minus_reference": float(
                    candidate_metrics["f1_positive"]
                    - reference_metrics["f1_positive"]
                ),
                "reference_only_correct": int(
                    sum(
                        _scored_prediction(left) == int(left["ground_truth"])
                        and _scored_prediction(right) != int(right["ground_truth"])
                        for left, right in pairs
                    )
                ),
                "candidate_only_correct": int(
                    sum(
                        _scored_prediction(right) == int(right["ground_truth"])
                        and _scored_prediction(left) != int(left["ground_truth"])
                        for left, right in pairs
                    )
                ),
            }
        )
    digest = hashlib.sha256(
        json.dumps(identity_payload, separators=(",", ":"), sort_keys=False).encode(
            "utf-8"
        )
    ).hexdigest()
    return digest, comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference-feature-set", default="minimal")
    parser.add_argument("--candidate-feature-set", default="mercury")
    parser.add_argument(
        "--expected-provider",
        choices=["openai", "anthropic", "openrouter"],
        required=True,
    )
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--expected-contexts", default="blind,memory")
    parser.add_argument(
        "--expected-api-replicates",
        type=int,
        default=5,
        help=(
            "Backward-compatible replicate count applied to both artifacts unless "
            "a side-specific value is supplied"
        ),
    )
    parser.add_argument(
        "--expected-reference-api-replicates",
        type=int,
        default=None,
        help="Complete API-replicate count required in the reference artifact",
    )
    parser.add_argument(
        "--expected-candidate-api-replicates",
        type=int,
        default=None,
        help="Complete API-replicate count required in the candidate artifact",
    )
    parser.add_argument("--expected-folds", type=int, default=5)
    parser.add_argument("--expected-test-per-fold", type=int, default=200)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    reference_feature = str(args.reference_feature_set).strip().lower()
    candidate_feature = str(args.candidate_feature_set).strip().lower()
    if reference_feature == candidate_feature:
        raise ValueError("Reference and candidate feature sets must differ")
    if {reference_feature, candidate_feature} != {"minimal", "mercury"}:
        raise ValueError("Corrected cross-feature audit supports minimal and mercury")
    contexts = {
        item.strip()
        for item in str(args.expected_contexts).split(",")
        if item.strip()
    }
    if not contexts or not contexts <= {"blind", "memory"}:
        raise ValueError("Expected contexts must contain blind and/or memory")
    reference_api_replicates = int(
        args.expected_reference_api_replicates
        if args.expected_reference_api_replicates is not None
        else args.expected_api_replicates
    )
    candidate_api_replicates = int(
        args.expected_candidate_api_replicates
        if args.expected_candidate_api_replicates is not None
        else args.expected_api_replicates
    )
    for value, label in (
        (reference_api_replicates, "reference API replicates"),
        (candidate_api_replicates, "candidate API replicates"),
        (args.expected_folds, "folds"),
        (args.expected_test_per_fold, "test rows per fold"),
    ):
        if int(value) <= 0:
            raise ValueError(f"Expected {label} must be positive")
    if int(args.expected_test_per_fold) % 2:
        raise ValueError("Balanced test rows per fold must be even")

    reference_path = Path(args.reference).expanduser().resolve()
    candidate_path = Path(args.candidate).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if reference_path == candidate_path:
        raise ValueError("Reference and candidate artifacts must differ")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite cross-feature audit: {output_path}")

    reference_index, reference_audit = _index_artifact(
        _load_rows(reference_path),
        expected_feature_set=reference_feature,
        expected_provider=args.expected_provider,
        expected_model=args.expected_model,
        contexts=contexts,
        api_replicates=reference_api_replicates,
        folds=int(args.expected_folds),
        test_per_fold=int(args.expected_test_per_fold),
    )
    candidate_index, candidate_audit = _index_artifact(
        _load_rows(candidate_path),
        expected_feature_set=candidate_feature,
        expected_provider=args.expected_provider,
        expected_model=args.expected_model,
        contexts=contexts,
        api_replicates=candidate_api_replicates,
        folds=int(args.expected_folds),
        test_per_fold=int(args.expected_test_per_fold),
    )
    if reference_audit["manifest_hashes"] == candidate_audit["manifest_hashes"]:
        raise RuntimeError("Cross-feature artifacts unexpectedly reuse one manifest hash")
    if (
        reference_audit["model_input_content_hashes"]
        == candidate_audit["model_input_content_hashes"]
    ):
        raise RuntimeError(
            "Cross-feature artifacts unexpectedly reuse one model-input hash"
        )
    common_api_replicate_indices = set(
        range(min(reference_api_replicates, candidate_api_replicates))
    )
    identity_hash, comparisons = _validate_cross_feature_pair(
        reference_index,
        candidate_index,
        common_api_replicate_indices=common_api_replicate_indices,
    )
    payload = {
        "schema_version": 2,
        "scope": (
            "exact same-decision corrected feature-family comparison; fixed sessions, "
            "labels, folds, database extraction, and cohort"
        ),
        "inference_status": "descriptive_correlated_same_session_comparison",
        "provider": str(args.expected_provider),
        "requested_model": str(args.expected_model),
        "expected_contexts": sorted(contexts),
        "expected_api_replicates": (
            reference_api_replicates
            if reference_api_replicates == candidate_api_replicates
            else None
        ),
        "expected_reference_api_replicates": reference_api_replicates,
        "expected_candidate_api_replicates": candidate_api_replicates,
        "reference_api_replicate_indices": list(range(reference_api_replicates)),
        "candidate_api_replicate_indices": list(range(candidate_api_replicates)),
        "common_api_replicate_indices": sorted(common_api_replicate_indices),
        "reference_only_api_replicate_indices": sorted(
            set(range(reference_api_replicates)) - common_api_replicate_indices
        ),
        "candidate_only_api_replicate_indices": sorted(
            set(range(candidate_api_replicates)) - common_api_replicate_indices
        ),
        "cross_feature_comparison_scope": (
            "only API replicate indices present in both complete artifacts"
        ),
        "n_cross_feature_paired_decisions": int(
            len(contexts)
            * len(common_api_replicate_indices)
            * int(args.expected_folds)
            * int(args.expected_test_per_fold)
        ),
        "expected_folds": int(args.expected_folds),
        "expected_test_per_fold": int(args.expected_test_per_fold),
        "paired_identity_sha256": identity_hash,
        "reference_artifact": {
            "path": str(reference_path),
            "sha256": _sha256(reference_path),
            **reference_audit,
        },
        "candidate_artifact": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            **candidate_audit,
        },
        "comparisons": comparisons,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
