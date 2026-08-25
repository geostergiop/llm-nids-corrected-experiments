#!/usr/bin/env python3
"""Tuple-balanced and common-support sensitivity for exact local/LLM pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import FLOW_TIMEOUTS
from src.session_dataset import (
    SessionDatasetSpec,
    _database_extraction_provenance,
    get_feature_columns,
)
from src.session_splits import SOURCE_BALANCED_5FOLD


def _load_paired(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(
        payload.get("paired_decisions"), list
    ):
        raise ValueError(f"Not a paired local/LLM artifact: {path}")
    if not payload["paired_decisions"]:
        raise RuntimeError(f"Paired artifact has no decisions: {path}")
    return payload


def _readonly_connection(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _session_network_inventory(
    conn: sqlite3.Connection, session_ids: set[int]
) -> dict[int, dict]:
    inventory: dict[int, dict] = {}
    ordered = sorted(session_ids)
    for offset in range(0, len(ordered), 800):
        batch = ordered[offset : offset + 800]
        placeholders = ",".join("?" for _ in batch)
        rows = conn.execute(
            f"""
            SELECT s.id AS session_id, s.dataset_id, s.src_ip, s.dst_ip,
                   s.src_port, s.dst_port, LOWER(s.protocol) AS protocol,
                   COALESCE(s.is_encrypted, 0) AS session_is_encrypted,
                   s.last_packet_ts, d.cutoff_timestamp
            FROM sessions s
            JOIN datasets d ON d.id=s.dataset_id
            WHERE s.id IN ({placeholders})
            """,
            batch,
        ).fetchall()
        for row in rows:
            payload = dict(row)
            session_id = int(payload["session_id"])
            if session_id in inventory:
                raise RuntimeError(f"Duplicate session identity in database: {session_id}")
            endpoints = sorted(
                (
                    (str(payload.get("src_ip") or ""), int(payload.get("src_port") or 0)),
                    (str(payload.get("dst_ip") or ""), int(payload.get("dst_port") or 0)),
                )
            )
            tuple_payload = [str(payload.get("protocol") or ""), *endpoints]
            tuple_key = hashlib.sha256(
                json.dumps(tuple_payload, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            protocol = str(payload.get("protocol") or "")
            last_packet_ts = payload.get("last_packet_ts")
            cutoff_timestamp = payload.get("cutoff_timestamp")
            timeout = float(FLOW_TIMEOUTS.get(protocol, FLOW_TIMEOUTS["tcp"]))
            remaining = (
                None
                if last_packet_ts is None or cutoff_timestamp is None
                else float(cutoff_timestamp) - float(last_packet_ts)
            )
            inventory[session_id] = {
                "dataset_id": int(payload["dataset_id"]),
                "network_tuple_sha256": tuple_key,
                "protocol": protocol,
                "src_port": int(payload.get("src_port") or 0),
                "dst_port": int(payload.get("dst_port") or 0),
                # The existing support audit is directional and uses dst_port.
                # Keep that diagnostic under its exact name.  The Mercury model
                # input named service_port is separately derived as min(src,dst)
                # in derive_practical_packet_features; audit that exact field too.
                "mercury_service_port": min(
                    int(payload.get("src_port") or 0),
                    int(payload.get("dst_port") or 0),
                ),
                "session_is_encrypted": int(
                    bool(payload.get("session_is_encrypted"))
                ),
                "natural_pcap_eof_edge": bool(
                    remaining is not None
                    and -1e-9 <= remaining <= timeout + 1e-9
                ),
                "seconds_before_natural_pcap_cutoff": remaining,
                "protocol_idle_timeout_seconds": timeout,
            }
    missing = sorted(session_ids - set(inventory))
    if missing:
        raise RuntimeError(f"Paired decisions reference missing sessions: {missing[:10]}")
    sequence_digests = {session_id: hashlib.sha256() for session_id in session_ids}
    sequence_counts: Counter = Counter()
    for offset in range(0, len(ordered), 800):
        batch = ordered[offset : offset + 800]
        placeholders = ",".join("?" for _ in batch)
        packets = conn.execute(
            f"""
            SELECT session_id, packet_idx, packet_size, payload_size,
                   COALESCE(direction, '') AS direction
            FROM packets
            WHERE session_id IN ({placeholders})
            ORDER BY session_id, packet_idx
            """,
            batch,
        ).fetchall()
        for packet in packets:
            session_id = int(packet["session_id"])
            sequence_digests[session_id].update(
                (
                    f"{int(packet['packet_idx'])}|{int(packet['packet_size'])}|"
                    f"{int(packet['payload_size'])}|{str(packet['direction'])}\n"
                ).encode("utf-8")
            )
            sequence_counts[session_id] += 1
    missing_sequences = sorted(session_ids - set(sequence_counts))
    if missing_sequences:
        raise RuntimeError(
            "Paired decisions reference sessions without packet sequences: "
            f"{missing_sequences[:10]}"
        )
    for session_id, digest in sequence_digests.items():
        inventory[session_id]["network_sequence_sha256"] = digest.hexdigest()
    return inventory


def _metrics(rows: list[dict], prediction_field: str, weights: list[float]) -> dict:
    if not rows or len(rows) != len(weights):
        raise ValueError("Weighted metrics require equal nonempty rows and weights")
    tn = fp = fn = tp = 0.0
    for row, weight in zip(rows, weights):
        truth = int(row["ground_truth"])
        prediction = int(row[prediction_field])
        if truth not in {0, 1} or prediction not in {0, 1}:
            raise RuntimeError("Sensitivity input contains a non-binary scored decision")
        if truth == 1 and prediction == 1:
            tp += weight
        elif truth == 0 and prediction == 0:
            tn += weight
        elif truth == 0:
            fp += weight
        else:
            fn += weight
    total = tn + fp + fn + tp
    recall_0 = tn / max(tn + fp, 1e-300)
    recall_1 = tp / max(tp + fn, 1e-300)
    return {
        "effective_weight": float(total),
        "accuracy": float((tp + tn) / max(total, 1e-300)),
        "balanced_accuracy": float((recall_0 + recall_1) / 2.0),
        "f1_positive": float(2 * tp / max(2 * tp + fp + fn, 1e-300)),
        "weighted_tn": float(tn),
        "weighted_fp": float(fp),
        "weighted_fn": float(fn),
        "weighted_tp": float(tp),
    }


def _tuple_label_key(row: dict) -> tuple:
    return (str(row["network_tuple_sha256"]), int(row["ground_truth"]))


def _tuple_sequence_label_key(row: dict) -> tuple:
    return (
        str(row["network_tuple_sha256"]),
        str(row["network_sequence_sha256"]),
        int(row["ground_truth"]),
    )


def _sequence_label_key(row: dict) -> tuple:
    return (str(row["network_sequence_sha256"]), int(row["ground_truth"]))


def _condition_analysis(
    rows: list[dict],
    *,
    global_tuple_counts: Counter | None = None,
    global_sequence_counts: Counter | None = None,
    global_sequence_only_counts: Counter | None = None,
) -> dict:
    cluster_keys = [_tuple_label_key(row) for row in rows]
    sequence_cluster_keys = [_tuple_sequence_label_key(row) for row in rows]
    local_counts = Counter(cluster_keys)
    local_sequence_counts = Counter(sequence_cluster_keys)
    sequence_only_keys = [_sequence_label_key(row) for row in rows]
    local_sequence_only_counts = Counter(sequence_only_keys)
    weighting_counts = global_tuple_counts or local_counts
    sequence_weighting_counts = global_sequence_counts or local_sequence_counts
    sequence_only_weighting_counts = (
        global_sequence_only_counts or local_sequence_only_counts
    )
    if any(key not in weighting_counts for key in cluster_keys):
        raise RuntimeError("Global tuple counts do not cover the analyzed fold")
    if any(key not in sequence_weighting_counts for key in sequence_cluster_keys):
        raise RuntimeError("Global sequence counts do not cover the analyzed fold")
    if any(key not in sequence_only_weighting_counts for key in sequence_only_keys):
        raise RuntimeError(
            "Global sequence-only counts do not cover the analyzed fold"
        )
    tuple_weights = [1.0 / weighting_counts[key] for key in cluster_keys]
    sequence_weights = [
        1.0 / sequence_weighting_counts[key] for key in sequence_cluster_keys
    ]
    sequence_only_weights = [
        1.0 / sequence_only_weighting_counts[key] for key in sequence_only_keys
    ]
    unit_weights = [1.0 for _ in rows]

    def paired_metrics(selected: list[dict], weights: list[float]) -> dict:
        local = _metrics(selected, "local_prediction", weights)
        llm = _metrics(selected, "llm_prediction_for_scoring", weights)
        return {
            "local": local,
            "llm": llm,
            "delta_accuracy_llm_minus_local": float(
                llm["accuracy"] - local["accuracy"]
            ),
            "delta_balanced_accuracy_llm_minus_local": float(
                llm["balanced_accuracy"] - local["balanced_accuracy"]
            ),
            "delta_f1_positive_llm_minus_local": float(
                llm["f1_positive"] - local["f1_positive"]
            ),
        }

    common_support_keys = [
        ("protocol", lambda row: str(row["protocol"])),
        (
            "protocol_directional_dst_port",
            lambda row: (str(row["protocol"]), int(row["dst_port"])),
        ),
    ]
    if {str(row["feature_set"]) for row in rows} == {"mercury"}:
        common_support_keys.extend(
            [
                (
                    "protocol_mercury_service_port",
                    lambda row: (
                        str(row["protocol"]),
                        int(row["mercury_service_port"]),
                    ),
                ),
                (
                    "protocol_directional_src_dst_ports",
                    lambda row: (
                        str(row["protocol"]),
                        int(row["src_port"]),
                        int(row["dst_port"]),
                    ),
                ),
                (
                    "protocol_mercury_service_port_encryption",
                    lambda row: (
                        str(row["protocol"]),
                        int(row["mercury_service_port"]),
                        int(row["session_is_encrypted"]),
                    ),
                ),
            ]
        )
    common_support: dict[str, dict] = {}
    for name, key_fn in common_support_keys:
        by_label = {
            label: {key_fn(row) for row in rows if int(row["ground_truth"]) == label}
            for label in (0, 1)
        }
        common_values = by_label[0] & by_label[1]
        selected = [row for row in rows if key_fn(row) in common_values]
        common_support[name] = {
            "common_value_count": int(len(common_values)),
            "n_rows": int(len(selected)),
            "support_0": int(sum(int(row["ground_truth"]) == 0 for row in selected)),
            "support_1": int(sum(int(row["ground_truth"]) == 1 for row in selected)),
            "paired_metrics": (
                paired_metrics(selected, [1.0 for _ in selected])
                if selected and {int(row["ground_truth"]) for row in selected} == {0, 1}
                else None
            ),
        }

    largest = max(local_counts.values())
    largest_sequence_only = max(local_sequence_only_counts.values())
    non_eof_edge = [row for row in rows if not bool(row["natural_pcap_eof_edge"])]
    eof_edge = [row for row in rows if bool(row["natural_pcap_eof_edge"])]
    return {
        "n_rows": int(len(rows)),
        "n_tuple_label_clusters_in_scope": int(len(local_counts)),
        "n_tuple_sequence_label_clusters_in_scope": int(
            len(local_sequence_counts)
        ),
        "n_sequence_only_label_clusters_in_scope": int(
            len(local_sequence_only_counts)
        ),
        "global_tuple_label_cluster_count": int(len(weighting_counts)),
        "global_tuple_sequence_label_cluster_count": int(
            len(sequence_weighting_counts)
        ),
        "global_sequence_only_label_cluster_count": int(
            len(sequence_only_weighting_counts)
        ),
        "largest_tuple_label_cluster_rows": int(largest),
        "largest_tuple_label_cluster_share": float(largest / len(rows)),
        "largest_sequence_only_label_cluster_rows": int(largest_sequence_only),
        "largest_sequence_only_label_cluster_share": float(
            largest_sequence_only / len(rows)
        ),
        "row_weighted": paired_metrics(rows, unit_weights),
        "global_tuple_label_cluster_equal_weight": paired_metrics(
            rows, tuple_weights
        ),
        "global_tuple_sequence_label_cluster_equal_weight": paired_metrics(
            rows, sequence_weights
        ),
        "global_sequence_only_label_cluster_equal_weight": paired_metrics(
            rows, sequence_only_weights
        ),
        "common_support": common_support,
        "natural_pcap_eof_edge_sensitivity": {
            "flagged_count": int(len(eof_edge)),
            "flagged_support_0": int(
                sum(int(row["ground_truth"]) == 0 for row in eof_edge)
            ),
            "flagged_support_1": int(
                sum(int(row["ground_truth"]) == 1 for row in eof_edge)
            ),
            "retained_count": int(len(non_eof_edge)),
            "paired_metrics_after_exclusion": (
                paired_metrics(non_eof_edge, [1.0 for _ in non_eof_edge])
                if non_eof_edge
                and {int(row["ground_truth"]) for row in non_eof_edge} == {0, 1}
                else None
            ),
            "interpretation": (
                "post-hoc outcome sensitivity only; excludes conservatively flagged "
                "test records without retraining either pipeline"
            ),
        },
        "inference_status": "descriptive_sensitivity_not_population_inference",
    }


def _analyse_rows(
    rows: list[dict], *, expected_feature_set: str = "minimal"
) -> dict:
    expected_feature_set = str(expected_feature_set).strip().lower()
    if expected_feature_set not in {"minimal", "mercury"}:
        raise ValueError("Expected feature set must be minimal or mercury")
    required = {
        "algorithm",
        "requested_provider",
        "requested_model",
        "llm_experiment",
        "llm_context_mode",
        "api_replicate_index",
        "fold_index",
        "session_id",
        "dataset_id",
        "feature_set",
        "sample_unit",
        "window_seconds",
        "evaluation_mode",
        "split_mode",
        "ground_truth",
        "local_prediction",
        "llm_prediction_for_scoring",
        "network_tuple_sha256",
        "protocol",
        "src_port",
        "dst_port",
        "mercury_service_port",
        "session_is_encrypted",
        "natural_pcap_eof_edge",
        "network_sequence_sha256",
    }
    for row in rows:
        missing = sorted(required - set(row))
        if missing:
            raise RuntimeError(f"Sensitivity row lacks fields={missing}")
        if str(row["requested_provider"]) not in {"openai", "anthropic"}:
            raise RuntimeError("Sensitivity row has an unsupported provider")
        if not str(row["requested_model"] or "").strip():
            raise RuntimeError("Sensitivity row lacks the requested model identity")
        observed_scope = {
            "feature_set": row["feature_set"],
            "sample_unit": row["sample_unit"],
            "window_seconds": row["window_seconds"],
            "split_mode": row["split_mode"],
        }
        expected_scope = {
            "feature_set": expected_feature_set,
            "sample_unit": "session_sequence",
            "window_seconds": None,
            "split_mode": SOURCE_BALANCED_5FOLD,
        }
        if observed_scope != expected_scope:
            raise RuntimeError(
                "Tuple/common-support sensitivity accepts only the explicitly "
                "declared paper_primary representation or paper_mercury "
                f"representation; expected={expected_scope}, "
                f"observed={observed_scope}"
            )
    condition_fields = (
        "algorithm",
        "requested_provider",
        "requested_model",
        "llm_experiment",
        "llm_context_mode",
        "api_replicate_index",
    )
    per_fold_groups: defaultdict[tuple, list[dict]] = defaultdict(list)
    pooled_groups: defaultdict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        condition = tuple(row.get(field) for field in condition_fields)
        per_fold_groups[(*condition, int(row["fold_index"]))].append(row)
        pooled_groups[condition].append(row)
    global_counts = {
        condition: Counter(_tuple_label_key(row) for row in group)
        for condition, group in pooled_groups.items()
    }
    global_sequence_counts = {
        condition: Counter(_tuple_sequence_label_key(row) for row in group)
        for condition, group in pooled_groups.items()
    }
    global_sequence_only_counts = {
        condition: Counter(_sequence_label_key(row) for row in group)
        for condition, group in pooled_groups.items()
    }
    per_fold = [
        {
            **dict(zip((*condition_fields, "fold_index"), key)),
            **_condition_analysis(
                group,
                global_tuple_counts=global_counts[key[:-1]],
                global_sequence_counts=global_sequence_counts[key[:-1]],
                global_sequence_only_counts=global_sequence_only_counts[key[:-1]],
            ),
        }
        for key, group in sorted(per_fold_groups.items(), key=lambda item: str(item[0]))
    ]
    pooled = [
        {
            **dict(zip(condition_fields, key)),
            **_condition_analysis(
                group,
                global_tuple_counts=global_counts[key],
                global_sequence_counts=global_sequence_counts[key],
                global_sequence_only_counts=global_sequence_only_counts[key],
            ),
            "scope": "pooled_descriptive_secondary",
        }
        for key, group in sorted(pooled_groups.items(), key=lambda item: str(item[0]))
    ]
    return {"per_fold_primary": per_fold, "pooled_secondary": pooled}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument(
        "--expected-feature-set",
        choices=["minimal", "mercury"],
        default="minimal",
        help="Exact corrected feature family represented by the paired artifact",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    paired_path = Path(args.paired).expanduser().resolve()
    database_path = Path(args.database).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite sensitivity output: {output_path}")
    paired_payload = _load_paired(paired_path)
    decisions = [dict(row) for row in paired_payload["paired_decisions"]]
    conn = _readonly_connection(database_path)
    try:
        evaluation_mode = str(decisions[0].get("evaluation_mode") or "")
        if evaluation_mode not in {"balanced", "deployment"}:
            raise RuntimeError("Paired decisions lack a corrected evaluation mode")
        spec = SessionDatasetSpec(
            sample_unit="session_sequence",
            feature_set=args.expected_feature_set,
            group_by="capture",
            sample_size=6000,
            evaluation_mode=evaluation_mode,
            split_mode=SOURCE_BALANCED_5FOLD,
        )
        database_fingerprint = _database_extraction_provenance(conn, spec)["fingerprint"]
        observed_fingerprints = {
            str(row.get("database_extraction_fingerprint") or "")
            for row in decisions
        }
        if observed_fingerprints != {database_fingerprint}:
            raise RuntimeError(
                "Paired artifact is not bound to the supplied frozen database: "
                f"artifact={sorted(observed_fingerprints)}, database={database_fingerprint}"
            )
        inventory = _session_network_inventory(
            conn, {int(row["session_id"]) for row in decisions}
        )
    finally:
        conn.close()
    for row in decisions:
        network = inventory[int(row["session_id"])]
        if int(row["dataset_id"]) != int(network["dataset_id"]):
            raise RuntimeError("Paired decision dataset/session identity mismatch")
        row.update(network)
    analysis = _analyse_rows(
        decisions, expected_feature_set=args.expected_feature_set
    )
    payload = {
        "schema_version": 3,
        "feature_set": str(args.expected_feature_set),
        "feature_names": get_feature_columns(args.expected_feature_set),
        "feature_shortcut_exposure": {
            "protocol_and_port_fields_are_model_inputs": bool(
                args.expected_feature_set == "mercury"
            ),
            "interpretation": (
                "Mercury-style inputs expose protocol, directional ports, the "
                "derived min(src_port,dst_port) service_port, and encryption/service "
                "hints directly. Exact model-input common-support results are "
                "therefore primary shortcut diagnostics; directional dst_port is "
                "retained as a separately named legacy support-audit diagnostic."
                if args.expected_feature_set == "mercury"
                else "Minimal inputs omit protocol and port identity fields."
            ),
        },
        "analysis": (
            "post-hoc descriptive outcome sensitivity; equal total weight per "
            "global canonical-bidirectional-five-tuple/proxy-label cluster and "
            "per global tuple/ordered-size-payload-direction-sequence/proxy-label "
            "cluster, plus sequence-only/proxy-label clusters that collapse rotating ports"
        ),
        "limitations": (
            "This does not retrain either pipeline on deduplicated data and does not "
            "convert the host/time proxy into connection-level malware ground truth "
            "or remove training exposure. Sequence-only clusters are weighted "
            "separately by proxy label, so weighting also does not resolve cross-label "
            "sequence ambiguity."
        ),
        "paired_artifact": str(paired_path),
        "paired_artifact_sha256": hashlib.sha256(paired_path.read_bytes()).hexdigest(),
        "database": str(database_path),
        "database_extraction_fingerprint": database_fingerprint,
        "n_paired_decisions": int(len(decisions)),
        **analysis,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    temporary.replace(output_path)
    print(output_path)


if __name__ == "__main__":
    main()
