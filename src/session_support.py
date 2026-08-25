#!/usr/bin/env python3
"""Fail-closed support audit for the corrected MCFP proxy-label corpus."""

from __future__ import annotations

import math
import hashlib
import ipaddress
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from configs.config import (
    FLOW_TIMEOUTS,
    MNT_ATTACK_METADATA,
    MNT_ATTACK_DIR,
    MNT_PRIMARY_ATTACK_METADATA,
    SESSION_SPLIT_CONFIG,
)


CORRECTED_LABEL_POLICY = "mcfp_infected_host_and_time_boundary_v2"


def _natural_pcap_eof_edge(row: dict, cutoff_timestamp: float | None) -> bool:
    """Flag records whose observed end is too close to PCAP EOF to prove closure."""
    if cutoff_timestamp is None or row.get("last_packet_ts") is None:
        return False
    protocol = str(row.get("protocol") or "").lower()
    timeout = float(FLOW_TIMEOUTS.get(protocol, FLOW_TIMEOUTS["tcp"]))
    remaining = float(cutoff_timestamp) - float(row["last_packet_ts"])
    return -1e-9 <= remaining <= timeout + 1e-9


@lru_cache(maxsize=None)
def _cached_file_sha256(path_text: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns
    digest = hashlib.sha256()
    with Path(path_text).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_dict(row: Any) -> dict:
    if hasattr(row, "keys"):
        return {str(key): row[key] for key in row.keys()}
    raise TypeError("Support audit requires a SQLite connection with named rows")


def _configured_identity_rejection_reasons(
    configured_metadata: dict[str, dict],
) -> list[str]:
    """Reject aliases of the same PCAP or upstream scenario before modeling."""
    reasons: list[str] = []
    for field in ("pcap_sha256", "scenario_id"):
        members: dict[str, list[str]] = {}
        for stem, metadata in configured_metadata.items():
            value = str(metadata.get(field) or "").strip()
            if not value:
                reasons.append(f"configured_capture_missing_{field}={stem}")
                continue
            members.setdefault(value, []).append(str(stem))
        for value, stems in sorted(members.items()):
            if len(stems) > 1:
                reasons.append(
                    f"duplicate_configured_{field}={value}:" + ",".join(sorted(stems))
                )
    return reasons


def _distribution(values: list[int]) -> dict:
    if not values:
        return {
            "n": 0,
            "min": None,
            "q1": None,
            "median": None,
            "q3": None,
            "max": None,
            "mean": None,
        }
    array = np.asarray(values, dtype=float)
    return {
        "n": int(array.size),
        "min": int(np.min(array)),
        "q1": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q3": float(np.quantile(array, 0.75)),
        "max": int(np.max(array)),
        "mean": float(np.mean(array)),
    }


def _expected_host_time_fields(row: dict, metadata: dict) -> dict:
    """Recompute the proxy label from persisted endpoints and packet times."""
    infected_ip = str(metadata["infected_ip"])
    first_ts = float(row["first_packet_ts"])
    last_ts = float(row["last_packet_ts"])
    boundary = float(metadata["infection_offset_seconds"])
    boundary_type = str(metadata["infection_boundary_type"])
    involves_infected_host = infected_ip in {
        str(row.get("src_ip") or ""),
        str(row.get("dst_ip") or ""),
    }
    common = {
        "label_source": "documented_host_time_policy",
        "label_policy": CORRECTED_LABEL_POLICY,
    }
    if not involves_infected_host:
        return {
            **common,
            "is_malicious": 0,
            "label": "policy-negative-noninfected-host",
            "malware_family": "",
            "label_status": "included",
            "label_is_eligible": 1,
        }
    if boundary_type == "infection_start":
        crosses = first_ts < boundary <= last_ts
        entirely_pre = last_ts < boundary
    elif boundary_type == "last_preinfection_packet":
        crosses = first_ts <= boundary < last_ts
        entirely_pre = last_ts <= boundary
    else:
        raise ValueError(f"Unsupported infection boundary type: {boundary_type!r}")
    if crosses:
        return {
            **common,
            "is_malicious": 0,
            "label": "excluded-crosses-infection-boundary",
            "malware_family": "",
            "label_status": "excluded_ambiguous",
            "label_is_eligible": 0,
        }
    if entirely_pre:
        return {
            **common,
            "is_malicious": 0,
            "label": "policy-negative-preinfection",
            "malware_family": "",
            "label_status": "included",
            "label_is_eligible": 1,
        }
    return {
        **common,
        "is_malicious": 1,
        "label": "policy-positive-infected-host-postinfection",
        "malware_family": str(metadata["family"]),
        "label_status": "included",
        "label_is_eligible": 1,
    }


def _is_multicast_or_broadcast(address: str) -> bool:
    text = str(address or "").strip()
    try:
        parsed = ipaddress.ip_address(text)
    except ValueError:
        return False
    if parsed.is_multicast or text == "255.255.255.255":
        return True
    return parsed.version == 4 and text.endswith(".255")


def _binary_metrics(truth: list[int], predictions: list[int]) -> dict:
    if not truth or len(truth) != len(predictions):
        raise ValueError("Binary shortcut metrics require equal nonempty vectors")
    tp = sum(t == 1 and p == 1 for t, p in zip(truth, predictions))
    tn = sum(t == 0 and p == 0 for t, p in zip(truth, predictions))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, predictions))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, predictions))
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    return {
        "n": int(len(truth)),
        "support_0": int(tn + fp),
        "support_1": int(tp + fn),
        "accuracy": float((tp + tn) / len(truth)),
        "balanced_accuracy": float((tpr + tnr) / 2.0),
        "f1_positive": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _shortcut_key(row: dict, feature: str):
    if feature == "protocol":
        return str(row["protocol"])
    if feature == "service_port":
        return int(row["dst_port"])
    if feature == "session_length_log2":
        return int(math.floor(math.log2(max(int(row["n_packets"]), 1))))
    if feature == "protocol_service_port":
        return (str(row["protocol"]), int(row["dst_port"]))
    if feature == "multicast_or_broadcast":
        return bool(
            _is_multicast_or_broadcast(str(row["src_ip"]))
            or _is_multicast_or_broadcast(str(row["dst_ip"]))
        )
    raise ValueError(feature)


def _capture_shortcut_inventory(rows: list[dict]) -> dict:
    """Describe shortcut structure for one explicitly scoped row collection."""
    protocol_counts = {
        str(label): dict(
            sorted(
                Counter(
                    str(row["protocol"])
                    for row in rows
                    if int(row["is_malicious"]) == label
                ).items()
            )
        )
        for label in (0, 1)
    }

    def top_values(label: int, key_fn, limit: int = 10) -> list[dict]:
        selected = [row for row in rows if int(row["is_malicious"]) == label]
        counts = Counter(key_fn(row) for row in selected)
        return [
            {
                "value": str(value),
                "count": int(count),
                "class_share": float(count / max(len(selected), 1)),
            }
            for value, count in counts.most_common(limit)
        ]

    def common_support(feature: str) -> dict:
        keys = {
            label: {
                _shortcut_key(row, feature)
                for row in rows
                if int(row["is_malicious"]) == label
            }
            for label in (0, 1)
        }
        common = keys[0] & keys[1]
        return {
            "common_value_count": int(len(common)),
            "retained_support_0": int(
                sum(
                    int(row["is_malicious"]) == 0
                    and _shortcut_key(row, feature) in common
                    for row in rows
                )
            ),
            "retained_support_1": int(
                sum(
                    int(row["is_malicious"]) == 1
                    and _shortcut_key(row, feature) in common
                    for row in rows
                )
            ),
        }

    return {
        "protocol_counts_by_label": protocol_counts,
        "top_service_ports_by_label": {
            str(label): top_values(
                label, lambda row: (str(row["protocol"]), int(row["dst_port"]))
            )
            for label in (0, 1)
        },
        "top_five_tuples_by_label": {
            str(label): top_values(
                label,
                lambda row: (
                    str(row["protocol"]),
                    str(row["src_ip"]),
                    int(row["src_port"]),
                    str(row["dst_ip"]),
                    int(row["dst_port"]),
                ),
            )
            for label in (0, 1)
        },
        "unique_five_tuples_by_label": {
            str(label): int(
                len(
                    {
                        (
                            str(row["protocol"]),
                            str(row["src_ip"]),
                            int(row["src_port"]),
                            str(row["dst_ip"]),
                            int(row["dst_port"]),
                        )
                        for row in rows
                        if int(row["is_malicious"]) == label
                    }
                )
            )
            for label in (0, 1)
        },
        "multicast_or_broadcast_session_counts_by_label": {
            str(label): int(
                sum(
                    _is_multicast_or_broadcast(str(row["src_ip"]))
                    or _is_multicast_or_broadcast(str(row["dst_ip"]))
                    for row in rows
                    if int(row["is_malicious"]) == label
                )
            )
            for label in (0, 1)
        },
        "common_support": {
            feature: common_support(feature)
            for feature in (
                "protocol",
                "service_port",
                "session_length_log2",
                "protocol_service_port",
                "multicast_or_broadcast",
            )
        },
    }


def _lookup_baseline_predictions(
    train_rows: list[dict], test_rows: list[dict], feature: str
) -> list[int]:
    train_labels = [int(row["is_malicious"]) for row in train_rows]
    default = int(sum(train_labels) > len(train_labels) / 2.0)
    counts: dict[object, Counter] = {}
    for row in train_rows:
        key = _shortcut_key(row, feature)
        counts.setdefault(key, Counter())[int(row["is_malicious"])] += 1
    lookup = {
        key: int(counter[1] > counter[0]) if counter[1] != counter[0] else default
        for key, counter in counts.items()
    }
    return [lookup.get(_shortcut_key(row, feature), default) for row in test_rows]


def _packet_sequence_hashes(conn, session_ids: set[int]) -> dict[int, str]:
    """Hash ordered size/payload/direction sequences while ignoring timing jitter."""
    digests = {session_id: hashlib.sha256() for session_id in session_ids}
    counts: Counter = Counter()
    for packet in conn.execute(
        """
        SELECT p.session_id, p.packet_idx, p.packet_size, p.payload_size,
               COALESCE(p.direction, '') AS direction
        FROM packets p
        JOIN sessions s ON s.id=p.session_id
        JOIN datasets d ON d.id=s.dataset_id
        WHERE d.source_domain='mcfp'
        ORDER BY p.session_id, p.packet_idx
        """
    ):
        session_id = int(packet["session_id"])
        digest = digests.get(session_id)
        if digest is None:
            continue
        digest.update(
            (
                f"{int(packet['packet_idx'])}|{int(packet['packet_size'])}|"
                f"{int(packet['payload_size'])}|{str(packet['direction'])}\n"
            ).encode("utf-8")
        )
        counts[session_id] += 1
    missing = sorted(session_ids - set(counts))
    if missing:
        raise RuntimeError(
            f"Cross-capture overlap audit found sessions without packets: {missing[:10]}"
        )
    return {session_id: digest.hexdigest() for session_id, digest in digests.items()}


def _cross_capture_content_overlap_audit(
    conn, rows_by_stem: dict[str, list[dict]], minimum_packets: int
) -> dict:
    """Inventory exact time-jitter-insensitive session replays across captures."""
    session_ids = {
        int(row["session_id"])
        for rows in rows_by_stem.values()
        for row in rows
    }
    sequence_hashes = _packet_sequence_hashes(conn, session_ids) if session_ids else {}
    groups: defaultdict[tuple, list[dict]] = defaultdict(list)
    sequence_only_groups: defaultdict[str, list[dict]] = defaultdict(list)
    for stem, rows in rows_by_stem.items():
        for row in rows:
            endpoints = tuple(
                sorted(
                    (
                        (str(row["src_ip"]), int(row["src_port"])),
                        (str(row["dst_ip"]), int(row["dst_port"])),
                    )
                )
            )
            key = (
                str(row["protocol"]),
                endpoints,
                sequence_hashes[int(row["session_id"])],
            )
            member = {
                "pcap_stem": stem,
                "session_id": int(row["session_id"]),
                "ground_truth": int(row["is_malicious"]),
                "n_packets": int(row["n_packets"]),
            }
            groups[key].append(member)
            sequence_only_groups[sequence_hashes[int(row["session_id"])]].append(
                member
            )
    cross_capture_groups = [
        (key, members)
        for key, members in groups.items()
        if len({member["pcap_stem"] for member in members}) > 1
    ]

    thresholds = sorted({int(minimum_packets), 50, 100})
    by_threshold: dict[str, dict] = {}
    for threshold in thresholds:
        selected = [
            (key, members)
            for key, members in cross_capture_groups
            if int(members[0]["n_packets"]) >= threshold
        ]
        affected = Counter(
            member["pcap_stem"]
            for _key, members in selected
            for member in members
        )
        affected_session_ids = {
            int(member["session_id"])
            for _key, members in selected
            for member in members
        }
        repeated_sequence_groups = [
            members
            for members in sequence_only_groups.values()
            if len(members) > 1 and int(members[0]["n_packets"]) >= threshold
        ]
        sequence_conflict_groups = [
            members
            for members in repeated_sequence_groups
            if len({int(member["ground_truth"]) for member in members}) > 1
        ]
        sequence_conflict_by_capture_label = Counter(
            (str(member["pcap_stem"]), str(int(member["ground_truth"])))
            for members in sequence_conflict_groups
            for member in members
        )
        sequence_only_concentration: dict[str, dict] = {}
        for stem, rows in sorted(rows_by_stem.items()):
            by_label: dict[str, dict] = {}
            for label in (0, 1):
                selected_hashes = [
                    sequence_hashes[int(row["session_id"])]
                    for row in rows
                    if int(row["is_malicious"]) == label
                    and int(row["session_id"]) not in affected_session_ids
                ]
                counts = Counter(selected_hashes)
                largest = max(counts.values(), default=0)
                by_label[str(label)] = {
                    "retained_session_count": int(len(selected_hashes)),
                    "unique_sequence_cluster_count": int(len(counts)),
                    "largest_sequence_cluster_count": int(largest),
                    "largest_sequence_cluster_share": float(
                        largest / max(len(selected_hashes), 1)
                    ),
                }
            sequence_only_concentration[stem] = by_label
        by_threshold[str(threshold)] = {
            "cross_capture_group_count": int(len(selected)),
            "affected_session_count": int(sum(len(members) for _key, members in selected)),
            "affected_sessions_by_capture": dict(sorted(affected.items())),
            "affected_session_ids": sorted(affected_session_ids),
            "post_exclusion_sequence_only_concentration_by_capture_label": (
                sequence_only_concentration
            ),
            "sequence_only_repeated_group_count": int(
                len(repeated_sequence_groups)
            ),
            "sequence_only_repeated_session_count": int(
                sum(len(members) for members in repeated_sequence_groups)
            ),
            "sequence_only_cross_label_conflict_group_count": int(
                len(sequence_conflict_groups)
            ),
            "sequence_only_cross_label_conflict_session_count": int(
                sum(len(members) for members in sequence_conflict_groups)
            ),
            "sequence_only_cross_label_conflict_sessions_by_capture_label": {
                f"{stem}|{label}": int(count)
                for (stem, label), count in sorted(
                    sequence_conflict_by_capture_label.items()
                )
            },
        }

    examples = []
    for key, members in sorted(
        cross_capture_groups,
        key=lambda item: (-int(item[1][0]["n_packets"]), str(item[0])),
    )[:20]:
        protocol, endpoints, sequence_sha256 = key
        examples.append(
            {
                "protocol": protocol,
                "canonical_endpoints": [list(endpoint) for endpoint in endpoints],
                "packet_sequence_sha256": sequence_sha256,
                "n_packets": int(members[0]["n_packets"]),
                "members": sorted(members, key=lambda item: (item["pcap_stem"], item["session_id"])),
            }
        )
    return {
        "fingerprint_definition": (
            "canonical bidirectional IP/port tuple, protocol, and exact ordered "
            "packet-index/size/payload-size/direction sequence; packet timestamps "
            "and inter-arrival jitter are intentionally ignored"
        ),
        "minimum_packet_thresholds": by_threshold,
        "examples": examples,
        "interpretation": (
            "exact cross-capture content overlap weakens capture independence and "
            "must be reported as a shortcut/replay diagnostic; it does not by itself "
            "prove that the full PCAPs are duplicates"
        ),
        "sequence_only_concentration_interpretation": (
            "ordered packet size/payload-size/direction sequence clusters ignore "
            "timestamps and network tuples; low cluster counts reveal repeated "
            "behavioral templates even when ephemeral ports make five-tuples unique"
        ),
    }


def _shortcut_baseline_audit(
    rows_by_stem: dict[str, list[dict]], minimum_packets: int
) -> dict:
    shortcut_features = (
        "protocol",
        "service_port",
        "session_length_log2",
        "protocol_service_port",
        "multicast_or_broadcast",
    )
    shortcut_folds: list[dict] = []
    pooled: dict[str, dict[str, list[int]]] = {
        "training_majority": {"truth": [], "prediction": []},
        **{
            feature: {"truth": [], "prediction": []}
            for feature in shortcut_features
        },
    }
    for held_out_stem in sorted(rows_by_stem):
        test_rows = rows_by_stem[held_out_stem]
        train_rows = [
            row
            for stem, rows in rows_by_stem.items()
            if stem != held_out_stem
            for row in rows
        ]
        if not train_rows or not test_rows:
            continue
        truth = [int(row["is_malicious"]) for row in test_rows]
        train_labels = [int(row["is_malicious"]) for row in train_rows]
        majority = int(sum(train_labels) > len(train_labels) / 2.0)
        fold_metrics = {
            "training_majority": _binary_metrics(
                truth, [majority for _ in test_rows]
            )
        }
        pooled["training_majority"]["truth"].extend(truth)
        pooled["training_majority"]["prediction"].extend(
            [majority for _ in test_rows]
        )
        for feature in shortcut_features:
            predictions = _lookup_baseline_predictions(
                train_rows, test_rows, feature
            )
            fold_metrics[feature] = _binary_metrics(truth, predictions)
            pooled[feature]["truth"].extend(truth)
            pooled[feature]["prediction"].extend(predictions)
        shortcut_folds.append(
            {
                "held_out_pcap_stem": held_out_stem,
                "train_capture_count": int(len(rows_by_stem) - 1),
                "metrics": fold_metrics,
            }
        )
    return {
        "scope": (
            "diagnostic leave-one-capture-out lookup rules after the exact "
            "cross-capture replay exclusion over every remaining eligible "
            f">={minimum_packets}-packet row; not a replacement for the frozen "
            "model protocol"
        ),
        "features": list(shortcut_features),
        "folds": shortcut_folds,
        "pooled_metrics": {
            name: _binary_metrics(values["truth"], values["prediction"])
            for name, values in pooled.items()
            if values["truth"]
        },
    }


def audit_source_balanced_support(
    conn,
    *,
    minimum_packets: int | None = None,
    minimum_support_per_class: int | None = None,
    maximum_majority_to_minority_ratio: float | None = None,
    minimum_positive_eligibility_retention: float | None = None,
    require_uncapped_complete_extraction: bool = True,
    candidate_screening: bool = False,
) -> dict:
    """Audit every configured MCFP capture and return a JSON-ready report.

    The primary unit is a capture/scenario, not a malware family: the current
    corpus contains only one capture for each scenario metadata name.  All
    gates are applied before cohort sampling or model fitting.
    """
    min_packets = int(
        minimum_packets
        if minimum_packets is not None
        else SESSION_SPLIT_CONFIG.get("source_balanced_support_audit_min_packets", 6)
    )
    min_support = int(
        minimum_support_per_class
        if minimum_support_per_class is not None
        else SESSION_SPLIT_CONFIG.get("source_balanced_minimum_support_per_class", 200)
    )
    max_ratio = float(
        maximum_majority_to_minority_ratio
        if maximum_majority_to_minority_ratio is not None
        else SESSION_SPLIT_CONFIG.get(
            "source_balanced_max_majority_to_minority_ratio", 20.0
        )
    )
    min_retention = float(
        minimum_positive_eligibility_retention
        if minimum_positive_eligibility_retention is not None
        else SESSION_SPLIT_CONFIG.get(
            "source_balanced_minimum_positive_eligibility_retention", 0.20
        )
    )
    if min_packets < 2:
        raise ValueError("minimum_packets must be at least 2")
    if min_support <= 0 or max_ratio < 1.0 or not 0.0 <= min_retention <= 1.0:
        raise ValueError("Invalid source-balanced support gate configuration")

    dataset_rows = [
        _row_dict(row)
        for row in conn.execute(
            """
            SELECT id, name, source_url, malware_family, malware_type,
                   source_domain, capture_role, pcap_sha256,
                   extraction_config_hash, raw_frame_count,
                   eligible_packet_count, retained_packet_count,
                   extracted_session_count, inserted_packet_count,
                   packet_cap, cap_reached, pcap_start_timestamp,
                   cutoff_timestamp, scan_complete, extraction_complete
            FROM datasets
            WHERE source_domain='mcfp'
            ORDER BY name
            """
        ).fetchall()
    ]
    observed_by_name = {str(row["name"]): row for row in dataset_rows}
    configured_metadata = (
        MNT_ATTACK_METADATA if candidate_screening else MNT_PRIMARY_ATTACK_METADATA
    )
    expected_by_name = {
        f"mnt-attack-{stem}": (stem, metadata)
        for stem, metadata in configured_metadata.items()
    }
    corpus_reasons: list[str] = []
    required_capture_count = int(
        SESSION_SPLIT_CONFIG.get("source_balanced_required_primary_capture_count", 5)
    )
    if not candidate_screening and len(expected_by_name) != required_capture_count:
        corpus_reasons.append(
            "configured_primary_capture_count="
            f"{len(expected_by_name)}!=required_{required_capture_count}"
        )
    corpus_reasons.extend(
        _configured_identity_rejection_reasons(configured_metadata)
    )
    missing = sorted(set(expected_by_name) - set(observed_by_name))
    extra = sorted(set(observed_by_name) - set(expected_by_name))
    if missing:
        corpus_reasons.append(f"missing_configured_datasets={missing}")
    if extra:
        corpus_reasons.append(f"unexpected_mcfp_datasets={extra}")

    session_rows_by_dataset: dict[int, list[dict]] = {}
    for row in conn.execute(
        """
        SELECT s.id AS session_id, s.dataset_id, s.is_malicious,
               COALESCE(s.src_ip, '') AS src_ip,
               COALESCE(s.dst_ip, '') AS dst_ip,
               COALESCE(s.src_port, -1) AS src_port,
               COALESCE(s.dst_port, -1) AS dst_port,
               LOWER(COALESCE(s.protocol, '')) AS protocol,
               COALESCE(s.source_domain, '') AS source_domain,
               COALESCE(s.label_source, '') AS label_source,
               COALESCE(s.malware_family, '') AS malware_family,
               COALESCE(s.label, '') AS label,
               COALESCE(s.label_policy, '') AS label_policy,
               COALESCE(s.label_status, '') AS label_status,
               COALESCE(s.label_is_eligible, 0) AS label_is_eligible,
               COALESCE(s.is_right_censored, 0) AS is_right_censored,
               s.first_packet_ts, s.last_packet_ts,
               MIN(p.timestamp) AS observed_first_packet_ts,
               MAX(p.timestamp) AS observed_last_packet_ts,
               MIN(p.is_malicious) AS minimum_packet_label,
               MAX(p.is_malicious) AS maximum_packet_label,
               COUNT(p.id) AS n_packets
        FROM sessions s
        JOIN datasets d ON d.id=s.dataset_id
        LEFT JOIN packets p ON p.session_id=s.id
        WHERE d.source_domain='mcfp'
        GROUP BY s.id
        ORDER BY s.dataset_id, s.id
        """
    ).fetchall():
        payload = _row_dict(row)
        session_rows_by_dataset.setdefault(int(payload["dataset_id"]), []).append(payload)

    capture_reports: list[dict] = []
    baseline_rows_by_stem: dict[str, list[dict]] = {}
    for dataset_name in sorted(expected_by_name):
        stem, metadata = expected_by_name[dataset_name]
        dataset = observed_by_name.get(dataset_name)
        if dataset is None:
            capture_reports.append(
                {
                    "pcap_stem": stem,
                    "dataset_name": dataset_name,
                    "scenario_id": metadata.get("scenario_id"),
                    "scenario_metadata_name": metadata.get("family"),
                    "status": "reject",
                    "rejection_reasons": ["configured_capture_missing_from_database"],
                }
            )
            continue

        reasons: list[str] = []
        for field, expected_value in (
            ("pcap_sha256", metadata.get("pcap_sha256")),
            ("malware_family", metadata.get("family")),
            ("source_url", metadata.get("source_url")),
        ):
            if str(dataset.get(field) or "") != str(expected_value or ""):
                reasons.append(
                    f"{field}_mismatch(observed={dataset.get(field)!r},expected={expected_value!r})"
                )
        if not str(dataset.get("extraction_config_hash") or "").strip():
            reasons.append("missing_extraction_config_hash")
        pcap_path = MNT_ATTACK_DIR / f"{stem}.pcap"
        if not pcap_path.is_file():
            reasons.append("configured_pcap_missing_from_filesystem")
        else:
            stat = pcap_path.stat()
            observed_pcap_sha256 = _cached_file_sha256(
                str(pcap_path.resolve()), int(stat.st_size), int(stat.st_mtime_ns)
            )
            if observed_pcap_sha256 != str(metadata.get("pcap_sha256") or ""):
                reasons.append(
                    "filesystem_pcap_sha256_mismatch"
                    f"({observed_pcap_sha256}/{metadata.get('pcap_sha256')})"
                )
        from src.feature_extraction import _extraction_config_hash

        expected_extraction_hash = _extraction_config_hash(
            pcap_sha256=str(metadata["pcap_sha256"]),
            max_packets=dataset.get("packet_cap"),
            source_domain="mcfp",
            label_metadata=metadata,
        )
        if str(dataset.get("extraction_config_hash") or "") != expected_extraction_hash:
            reasons.append(
                "extraction_config_hash_mismatch"
                f"({dataset.get('extraction_config_hash')}/{expected_extraction_hash})"
            )
        if int(dataset.get("scan_complete") or 0) != 1:
            reasons.append("pcap_full_scan_not_complete")
        if require_uncapped_complete_extraction:
            if dataset.get("packet_cap") is not None:
                reasons.append(f"primary_extraction_is_capped({dataset.get('packet_cap')})")
            if int(dataset.get("cap_reached") or 0) != 0:
                reasons.append("primary_extraction_reached_packet_cap")
            if int(dataset.get("extraction_complete") or 0) != 1:
                reasons.append("primary_extraction_not_complete")
            eligible_packets = dataset.get("eligible_packet_count")
            retained_packets = dataset.get("retained_packet_count")
            if (
                eligible_packets is None
                or retained_packets is None
                or int(eligible_packets) != int(retained_packets)
            ):
                reasons.append(
                    "eligible_and_retained_packet_counts_differ"
                    f"({eligible_packets}/{retained_packets})"
                )

        rows = session_rows_by_dataset.get(int(dataset["id"]), [])
        actual_sessions = len(rows)
        actual_inserted_packets = sum(int(row["n_packets"]) for row in rows)
        if int(dataset.get("extracted_session_count") or -1) != actual_sessions:
            reasons.append(
                "extracted_session_count_mismatch"
                f"({dataset.get('extracted_session_count')}/{actual_sessions})"
            )
        if int(dataset.get("inserted_packet_count") or -1) != actual_inserted_packets:
            reasons.append(
                "inserted_packet_count_mismatch"
                f"({dataset.get('inserted_packet_count')}/{actual_inserted_packets})"
            )

        observed_policies = sorted({str(row["label_policy"]) for row in rows})
        if observed_policies != [CORRECTED_LABEL_POLICY]:
            reasons.append(f"unexpected_label_policies={observed_policies}")

        invariant_violations: Counter = Counter()
        for row in rows:
            first_ts = row.get("first_packet_ts")
            last_ts = row.get("last_packet_ts")
            observed_first = row.get("observed_first_packet_ts")
            observed_last = row.get("observed_last_packet_ts")
            if (
                first_ts is None
                or last_ts is None
                or observed_first is None
                or observed_last is None
                or not all(
                    math.isfinite(float(value))
                    for value in (first_ts, last_ts, observed_first, observed_last)
                )
                or float(first_ts) > float(last_ts)
            ):
                invariant_violations["invalid_or_missing_session_timestamps"] += 1
                continue
            if not math.isclose(
                float(first_ts), float(observed_first), rel_tol=0.0, abs_tol=1e-9
            ) or not math.isclose(
                float(last_ts), float(observed_last), rel_tol=0.0, abs_tol=1e-9
            ):
                invariant_violations["stored_packet_timestamp_mismatch"] += 1
            expected = _expected_host_time_fields(row, metadata)
            for field in (
                "is_malicious",
                "label",
                "malware_family",
                "label_source",
                "label_policy",
                "label_status",
                "label_is_eligible",
            ):
                observed_value = row.get(field)
                expected_value = expected[field]
                if field in {"is_malicious", "label_is_eligible"}:
                    mismatch = int(observed_value) != int(expected_value)
                else:
                    mismatch = str(observed_value or "") != str(expected_value or "")
                if mismatch:
                    invariant_violations[f"recomputed_{field}_mismatch"] += 1
            if str(row.get("source_domain") or "") != "mcfp":
                invariant_violations["session_source_domain_mismatch"] += 1
            if (
                row.get("minimum_packet_label") is None
                or row.get("maximum_packet_label") is None
                or int(row["minimum_packet_label"]) != int(row["is_malicious"])
                or int(row["maximum_packet_label"]) != int(row["is_malicious"])
            ):
                invariant_violations["packet_session_label_mismatch"] += 1
        if invariant_violations:
            reasons.append(
                "host_time_label_invariant_violations="
                + str(dict(sorted(invariant_violations.items())))
            )

        eligible_rows = [
            row
            for row in rows
            if int(row["label_is_eligible"]) == 1
            and int(row["is_right_censored"]) == 0
        ]
        base_rows = [row for row in eligible_rows if int(row["n_packets"]) >= 2]
        primary_rows = [
            row for row in eligible_rows if int(row["n_packets"]) >= min_packets
        ]
        eof_edge_rows = [
            row
            for row in primary_rows
            if _natural_pcap_eof_edge(row, dataset.get("cutoff_timestamp"))
        ]
        baseline_rows_by_stem[stem] = primary_rows
        support_at_2 = {
            str(label): sum(int(row["is_malicious"]) == label for row in base_rows)
            for label in (0, 1)
        }
        support_at_min = {
            str(label): sum(int(row["is_malicious"]) == label for row in primary_rows)
            for label in (0, 1)
        }
        minority = min(support_at_min.values()) if support_at_min else 0
        majority = max(support_at_min.values()) if support_at_min else 0
        imbalance_ratio = float(majority / minority) if minority else math.inf
        positive_base = int(support_at_2["1"])
        positive_retention = (
            float(support_at_min["1"] / positive_base) if positive_base else 0.0
        )
        for label in (0, 1):
            if support_at_min[str(label)] < min_support:
                reasons.append(
                    f"support_{label}_at_{min_packets}={support_at_min[str(label)]}"
                    f"<minimum_{min_support}"
                )
        if imbalance_ratio > max_ratio:
            reasons.append(
                f"majority_to_minority_ratio={imbalance_ratio:.6g}>maximum_{max_ratio:.6g}"
            )
        if positive_retention < min_retention:
            reasons.append(
                f"positive_eligibility_retention_2_to_{min_packets}="
                f"{positive_retention:.6g}<minimum_{min_retention:.6g}"
            )

        label_status_counts = Counter(str(row["label_status"]) for row in rows)
        label_subtype_counts = Counter(str(row["label"]) for row in rows)
        packet_distributions = {
            str(label): _distribution(
                [
                    int(row["n_packets"])
                    for row in primary_rows
                    if int(row["is_malicious"]) == label
                ]
            )
            for label in (0, 1)
        }
        pre_overlap_shortcut_inventory = _capture_shortcut_inventory(primary_rows)
        capture_reports.append(
            {
                "pcap_stem": stem,
                "dataset_id": int(dataset["id"]),
                "dataset_name": dataset_name,
                "scenario_id": metadata.get("scenario_id"),
                "scenario_metadata_name": metadata.get("family"),
                "infected_ip": metadata.get("infected_ip"),
                "infection_boundary_type": metadata.get("infection_boundary_type"),
                "infection_offset_seconds": float(metadata["infection_offset_seconds"]),
                "pcap_sha256": str(dataset.get("pcap_sha256") or ""),
                "extraction_config_hash": str(
                    dataset.get("extraction_config_hash") or ""
                ),
                "total_inserted_sessions": actual_sessions,
                "total_inserted_packets": actual_inserted_packets,
                "label_status_counts": dict(sorted(label_status_counts.items())),
                "label_subtype_counts": dict(sorted(label_subtype_counts.items())),
                "host_time_label_invariant_violations": dict(
                    sorted(invariant_violations.items())
                ),
                "right_censored_session_count": int(
                    sum(int(row["is_right_censored"]) == 1 for row in rows)
                ),
                "natural_pcap_eof_edge_audit": {
                    "definition": (
                        "eligible record with at least the audit packet minimum whose "
                        "last retained packet occurs no more than its protocol inactivity "
                        "timeout before the natural PCAP cutoff"
                    ),
                    "cutoff_timestamp": (
                        None
                        if dataset.get("cutoff_timestamp") is None
                        else float(dataset["cutoff_timestamp"])
                    ),
                    "protocol_idle_timeout_seconds": {
                        str(key): float(value)
                        for key, value in sorted(FLOW_TIMEOUTS.items())
                    },
                    "count": int(len(eof_edge_rows)),
                    "support_by_label": {
                        str(label): int(
                            sum(
                                int(row["is_malicious"]) == label
                                for row in eof_edge_rows
                            )
                        )
                        for label in (0, 1)
                    },
                    "session_ids": sorted(
                        int(row["session_id"]) for row in eof_edge_rows
                    ),
                    "packet_count_distribution": _distribution(
                        [int(row["n_packets"]) for row in eof_edge_rows]
                    ),
                    "interpretation": (
                        "conservative possible natural-EOF censoring flag; it is not "
                        "proof that the underlying conversation continued"
                    ),
                },
                "eligible_support_at_2_packets": support_at_2,
                f"eligible_support_at_{min_packets}_packets": support_at_min,
                "positive_eligibility_retention_from_2_packets": positive_retention,
                "majority_to_minority_ratio": (
                    None if not math.isfinite(imbalance_ratio) else imbalance_ratio
                ),
                f"packet_count_distribution_at_{min_packets}_packets": packet_distributions,
                "pre_overlap_shortcut_inventory": pre_overlap_shortcut_inventory,
                "shortcut_inventory": pre_overlap_shortcut_inventory,
                "shortcut_inventory_scope": "pre_overlap_exclusion",
                "status": "pass" if not reasons else "reject",
                "rejection_reasons": reasons,
            }
        )

    cross_capture_content_overlap_audit = _cross_capture_content_overlap_audit(
        conn, baseline_rows_by_stem, min_packets
    )
    overlap_exclusion_min_packets = int(
        SESSION_SPLIT_CONFIG.get(
            "source_balanced_cross_capture_overlap_exclusion_min_packets", 50
        )
    )
    overlap_thresholds = cross_capture_content_overlap_audit[
        "minimum_packet_thresholds"
    ]
    if str(overlap_exclusion_min_packets) not in overlap_thresholds:
        raise RuntimeError(
            "Cross-capture overlap audit did not compute the configured modeling "
            f"threshold={overlap_exclusion_min_packets}"
        )
    overlap_excluded_session_ids = set(
        int(value)
        for value in overlap_thresholds[str(overlap_exclusion_min_packets)][
            "affected_session_ids"
        ]
    )
    cross_capture_content_overlap_audit["modeling_exclusion"] = {
        "minimum_packets": overlap_exclusion_min_packets,
        "affected_session_count": int(len(overlap_excluded_session_ids)),
        "affected_session_ids": sorted(overlap_excluded_session_ids),
        "application": (
            "excluded before cohort sampling, fold construction, fitting, calibration, "
            "memory-example selection, and test/API evaluation"
        ),
    }
    for report in capture_reports:
        stem = str(report.get("pcap_stem") or "")
        if "eligible_support_at_2_packets" not in report:
            # A partial or stale database may legitimately be missing a newly
            # configured candidate. Preserve the structured reject produced
            # above instead of crashing while applying overlap exclusions.
            report["cross_capture_overlap_modeling_exclusion"] = {
                "minimum_packets": overlap_exclusion_min_packets,
                "status": "not_computable_for_missing_capture",
                "removed_support_by_label": {"0": 0, "1": 0},
                "retained_support_at_2_packets_by_label": {"0": 0, "1": 0},
                "retained_support_by_label": {"0": 0, "1": 0},
                "retained_majority_to_minority_ratio": None,
                "retained_positive_eligibility_retention_from_2_packets": 0.0,
            }
            continue
        rows = baseline_rows_by_stem.get(stem, [])
        retained = [
            row
            for row in rows
            if int(row["session_id"]) not in overlap_excluded_session_ids
        ]
        support = {
            str(label): int(
                sum(int(row["is_malicious"]) == label for row in retained)
            )
            for label in (0, 1)
        }
        removed = {
            str(label): int(
                sum(
                    int(row["is_malicious"]) == label
                    and int(row["session_id"]) in overlap_excluded_session_ids
                    for row in rows
                )
            )
            for label in (0, 1)
        }
        retained_support_at_2 = {
            str(label): int(
                report["eligible_support_at_2_packets"][str(label)]
                - removed[str(label)]
            )
            for label in (0, 1)
        }
        retained_minority = min(support.values()) if support else 0
        retained_majority = max(support.values()) if support else 0
        retained_ratio = (
            float(retained_majority / retained_minority)
            if retained_minority
            else math.inf
        )
        retained_positive_base = int(retained_support_at_2["1"])
        retained_positive_retention = (
            float(support["1"] / retained_positive_base)
            if retained_positive_base
            else 0.0
        )
        report["cross_capture_overlap_modeling_exclusion"] = {
            "minimum_packets": overlap_exclusion_min_packets,
            "removed_support_by_label": removed,
            "retained_support_at_2_packets_by_label": retained_support_at_2,
            "retained_support_by_label": support,
            "retained_majority_to_minority_ratio": (
                None if not math.isfinite(retained_ratio) else retained_ratio
            ),
            "retained_positive_eligibility_retention_from_2_packets": (
                retained_positive_retention
            ),
        }
        report["shortcut_inventory"] = _capture_shortcut_inventory(retained)
        report["shortcut_inventory_scope"] = (
            "post_overlap_exclusion_modeling_rows"
        )
        for label in (0, 1):
            if support[str(label)] < min_support:
                report["rejection_reasons"].append(
                    "support_after_cross_capture_overlap_exclusion_"
                    f"{label}={support[str(label)]}<minimum_{min_support}"
                )
        if retained_ratio > max_ratio:
            report["rejection_reasons"].append(
                "majority_to_minority_ratio_after_cross_capture_overlap_exclusion="
                f"{retained_ratio:.6g}>maximum_{max_ratio:.6g}"
            )
        if retained_positive_retention < min_retention:
            report["rejection_reasons"].append(
                "positive_eligibility_retention_after_cross_capture_overlap_exclusion="
                f"{retained_positive_retention:.6g}<minimum_{min_retention:.6g}"
            )
        report["status"] = (
            "pass" if not report["rejection_reasons"] else "reject"
        )
    modeling_rows_by_stem = {
        stem: [
            row
            for row in rows
            if int(row["session_id"]) not in overlap_excluded_session_ids
        ]
        for stem, rows in baseline_rows_by_stem.items()
    }
    shortcut_baseline_audit = _shortcut_baseline_audit(
        modeling_rows_by_stem, min_packets
    )

    rejected = [
        report["pcap_stem"]
        for report in capture_reports
        if report.get("status") != "pass"
    ]
    if rejected and not candidate_screening:
        corpus_reasons.append(f"rejected_capture_scenarios={rejected}")
    audit_status = (
        "reject"
        if corpus_reasons
        else (
            "complete_with_rejections"
            if candidate_screening and rejected
            else "pass"
        )
    )
    return {
        "schema_version": 4,
        "audit_target": (
            "all_configured_mcfp_candidate_scenarios"
            if candidate_screening
            else "source_balanced_mcfp_capture_scenarios"
        ),
        "interpretation": (
            "pre-model feasibility audit for the infected-host/time proxy; a scenario "
            "name represented by one capture is not evidence of family generalization"
        ),
        "thresholds": {
            "minimum_packets": min_packets,
            "minimum_support_per_class_per_capture": min_support,
            "maximum_majority_to_minority_ratio": max_ratio,
            "minimum_positive_eligibility_retention_from_2_packets": min_retention,
            "exclude_right_censored": True,
            "cross_capture_overlap_exclusion_min_packets": (
                overlap_exclusion_min_packets
            ),
            "require_uncapped_complete_extraction": bool(
                require_uncapped_complete_extraction
            ),
        },
        "configured_capture_count": len(expected_by_name),
        "required_primary_capture_count": required_capture_count,
        "observed_capture_count": len(observed_by_name),
        "candidate_screening": bool(candidate_screening),
        "screened_pass_count": int(
            sum(report.get("status") == "pass" for report in capture_reports)
        ),
        "screened_reject_count": int(len(rejected)),
        "screened_rejected_capture_scenarios": rejected,
        "configured_nonprimary_candidates": [
            {
                "pcap_stem": stem,
                "scenario_id": metadata.get("scenario_id"),
                "scenario_metadata_name": metadata.get("family"),
                "reason": metadata.get("primary_exclusion_reason"),
            }
            for stem, metadata in MNT_ATTACK_METADATA.items()
            if stem not in MNT_PRIMARY_ATTACK_METADATA
        ],
        "status": audit_status,
        "rejection_reasons": corpus_reasons,
        "captures": capture_reports,
        "natural_pcap_eof_edge_audit": {
            "count": int(
                sum(
                    int(report.get("natural_pcap_eof_edge_audit", {}).get("count", 0))
                    for report in capture_reports
                )
            ),
            "session_ids": sorted(
                session_id
                for report in capture_reports
                for session_id in report.get("natural_pcap_eof_edge_audit", {}).get(
                    "session_ids", []
                )
            ),
            "claim_limit": (
                "This audit distinguishes natural-PCAP-EOF risk from artificial-cap "
                "censoring; do not claim all conversations completed."
            ),
        },
        "cross_capture_content_overlap_audit": cross_capture_content_overlap_audit,
        "shortcut_baseline_audit": shortcut_baseline_audit,
    }


def require_source_balanced_support(conn, **kwargs) -> dict:
    """Return the audit or raise before any cohort/model work on failure."""
    report = audit_source_balanced_support(conn, **kwargs)
    if report["status"] != "pass":
        details = [
            f"corpus: {reason}"
            for reason in report.get("rejection_reasons", [])
        ]
        for capture in report["captures"]:
            if capture.get("status") != "pass":
                details.append(
                    f"{capture.get('pcap_stem')}: "
                    + "; ".join(capture.get("rejection_reasons", []))
                )
        raise RuntimeError(
            "Corrected MCFP support audit rejected the primary corpus before "
            "manifest/model execution. " + " | ".join(details)
        )
    return report
