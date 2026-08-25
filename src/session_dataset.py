#!/usr/bin/env python3
"""
Session experiment dataset builders.

This module adds a second, more deployment-oriented feature configuration and
sample units beyond single packets:

- packet_ablation: retained only as an ablation against the original design
- packet_prefix: ordered raw minimal-feature rows from the first up-to-N packets
- session_sequence: whole-session ordered segment summaries + tabular profiles
- behavior_window: ordered summaries of fixed-duration windows across a session
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from configs.config import (
    ML_CONFIG,
    MNT_PRIMARY_ATTACK_METADATA,
    SESSION_CONFIG,
    RESULTS_DIR,
    SESSION_SPLIT_CONFIG,
)
from src.session_support import require_source_balanced_support
from src.session_splits import (
    CAPTURE_DISJOINT_5FOLD,
    SOURCE_BALANCED_5FOLD,
    SESSION_MANIFEST_SCHEMA_VERSION,
    WITHIN_CAPTURE_TEMPORAL,
    build_session_split_manifest,
    capture_stratified_sample_ids,
    load_session_manifest,
    save_session_manifest,
)


MINIMAL_FEATURES = [
    "packet_size",
    "payload_size",
    "payload_ratio",
    "ratio_to_prev",
    "time_diff",
]

MERCURY_FEATURES = [
    "direction_is_outgoing",
    "direction_switch",
    "protocol_is_tcp",
    "protocol_is_udp",
    "session_is_encrypted",
    "src_port",
    "dst_port",
    "service_port",
    "src_port_well_known",
    "dst_port_well_known",
    "src_port_ephemeral",
    "dst_port_ephemeral",
    "service_port_is_tls",
    "service_port_is_dns",
    "service_port_is_web",
    "packet_idx_norm",
    "time_since_session_start",
    "log_time_diff",
    "packet_size_delta",
    "payload_size_delta",
]

COMBINED_FEATURES = MINIMAL_FEATURES + MERCURY_FEATURES

FEATURE_SET_DESCRIPTIONS = {
    "minimal": (
        "Five original side-channel features: packet size, payload size, "
        "payload ratio, ratio to previous packet, and inter-arrival time."
    ),
    "mercury": (
        "Mercury-style network metadata available from this project's extracted "
        "packet/session tables: direction, protocol, ports, service-port hints, "
        "encryption hint, packet position, elapsed time, direction changes, "
        "and packet/payload deltas. Raw TLS extension, SSH, HTTP, and TCP-option "
        "fingerprints are not present in the current SQLite schema."
    ),
    "combined": (
        "The original five side-channel features plus the Mercury-style metadata "
        "features available in the extracted packet/session tables."
    ),
    "practical_metadata": (
        "Backward-compatible alias for the combined minimal plus Mercury-style "
        "metadata feature set."
    ),
}

TLS_PORTS = {443, 465, 587, 8443, 993, 995}
DNS_PORTS = {53, 5353}
WEB_PORTS = {80, 443, 8000, 8080, 8443, 8888}


@dataclass(frozen=True)
class SessionDatasetSpec:
    sample_unit: str
    feature_set: str
    group_by: str
    sample_size: int
    evaluation_mode: str = "balanced"
    encrypted_only: bool = False
    window_seconds: float | None = None
    prefix_packets: int | None = None
    prefix_observation_policy: str | None = None
    split_mode: str = CAPTURE_DISJOINT_5FOLD
    include_censored: bool = False
    allow_capped_sensitivity: bool = False


def get_feature_columns(feature_set: str) -> list[str]:
    key = str(feature_set).strip().lower()
    if key == "minimal":
        return list(MINIMAL_FEATURES)
    if key == "mercury":
        return list(MERCURY_FEATURES)
    if key == "combined":
        return list(COMBINED_FEATURES)
    if key == "practical_metadata":
        return list(COMBINED_FEATURES)
    raise ValueError(f"Unknown feature_set={feature_set!r}")


def profile_feature_columns(feature_set: str) -> list[str]:
    feature_cols = get_feature_columns(feature_set)
    stats = ["mean", "std", "min", "max", "p25", "p75"]
    columns: list[str] = []
    for col in feature_cols:
        columns.extend([f"{col}__{stat}" for stat in stats])
    columns.extend(["sample_n_packets", "sample_duration_s"])
    return columns


def behavior_window_feature_columns(feature_set: str) -> list[str]:
    columns = profile_feature_columns(feature_set)
    columns.extend(
        [
            "window_n_windows",
            "window_packets_mean",
            "window_packets_std",
            "window_packets_max",
            "window_duration_mean",
            "window_duration_std",
            "window_duration_max",
        ]
    )
    return columns


def packet_prefix_feature_columns(feature_set: str) -> list[str]:
    """Local prefix baselines use aggregates computed only from observed rows."""
    return profile_feature_columns(feature_set)


def session_manifest_dir() -> Path:
    path = (
        Path(RESULTS_DIR)
        / str(ML_CONFIG.get("split_manifest_dir", "split_manifests"))
        / "session_protocol_v4"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _database_extraction_provenance(conn, spec: SessionDatasetSpec) -> dict:
    where = "WHERE source_domain='mcfp'" if spec.split_mode == SOURCE_BALANCED_5FOLD else ""
    rows = [
        dict(row)
        for row in conn.execute(
            f"""
            SELECT id, name, source_domain, capture_role, pcap_sha256,
                   extraction_config_hash, raw_frame_count, eligible_packet_count,
                   retained_packet_count, extracted_session_count, inserted_packet_count,
                   packet_cap, cap_reached,
                   pcap_start_timestamp, cutoff_timestamp, scan_complete,
                   extraction_complete
            FROM datasets {where} ORDER BY id
            """
        ).fetchall()
    ]
    support_audit = None
    if spec.split_mode == SOURCE_BALANCED_5FOLD:
        expected_count = len(MNT_PRIMARY_ATTACK_METADATA)
        if len(rows) != expected_count:
            raise RuntimeError(
                "Corrected source-balanced manifests require exactly the configured "
                f"MCFP dataset records; expected={expected_count}, observed={len(rows)}"
            )
        missing = [
            row["name"]
            for row in rows
            if not str(row.get("pcap_sha256") or "").strip()
            or not str(row.get("extraction_config_hash") or "").strip()
            or row.get("extracted_session_count") is None
            or row.get("inserted_packet_count") is None
        ]
        if missing:
            raise RuntimeError(
                "MCFP extraction provenance is incomplete for datasets="
                f"{missing}; rebuild the corrected database"
            )
        # This audit is deliberately run before cohort sampling and model work.
        # A configured capture with sparse or severely imbalanced >=6-packet
        # proxy classes rejects the entire primary protocol cell.
        if spec.allow_capped_sensitivity:
            if any(row.get("packet_cap") is None for row in rows):
                raise RuntimeError(
                    "allow_capped_sensitivity is valid only when every corrected "
                    "MCFP dataset declares an extraction packet cap"
                )
            support_audit = require_source_balanced_support(
                conn, require_uncapped_complete_extraction=False
            )
        else:
            support_audit = require_source_balanced_support(conn)
    fingerprint_payload = {
        "datasets": rows,
        "support_audit": support_audit,
    }
    canonical = json.dumps(
        fingerprint_payload, sort_keys=True, separators=(",", ":")
    )
    return {
        "fingerprint": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "datasets": rows,
        "support_audit": support_audit,
    }


def _cross_capture_overlap_exclusion(database_extraction: dict) -> dict:
    try:
        exclusion = database_extraction["support_audit"][
            "cross_capture_content_overlap_audit"
        ]["modeling_exclusion"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            "Corrected source-balanced provenance lacks the audited cross-capture "
            "overlap exclusion; rebuild the support artifact and manifests"
        ) from exc
    minimum_packets = exclusion.get("minimum_packets")
    affected_ids = exclusion.get("affected_session_ids")
    if minimum_packets is None or not isinstance(affected_ids, list):
        raise RuntimeError(
            "Cross-capture overlap exclusion metadata is incomplete"
        )
    return {
        "minimum_packets": int(minimum_packets),
        "affected_session_ids": sorted(int(value) for value in affected_ids),
    }


def eligibility_for_spec(
    spec: SessionDatasetSpec, database_extraction: dict | None = None
) -> dict:
    if spec.sample_unit == "behavior_window":
        minimum = int(SESSION_CONFIG["behavior_window_min_packets"])
    elif spec.sample_unit == "session_sequence":
        minimum = int(SESSION_CONFIG["session_min_packets"])
    elif spec.sample_unit == "packet_prefix":
        if spec.prefix_packets is None or int(spec.prefix_packets) <= 0:
            raise ValueError("packet_prefix requires a positive prefix_packets value")
        policy = str(spec.prefix_observation_policy or "").strip().lower()
        if policy == "first_n_packets":
            minimum = max(
                int(SESSION_CONFIG["session_min_packets"]),
                int(spec.prefix_packets),
            )
        elif policy == "up_to_n_or_extracted_record_end":
            minimum = int(SESSION_CONFIG["session_min_packets"])
        else:
            raise ValueError(
                "packet_prefix requires prefix_observation_policy="
                "first_n_packets or up_to_n_or_extracted_record_end"
            )
    elif spec.sample_unit == "packet_ablation":
        minimum = 2
    else:
        raise ValueError(f"Unknown sample_unit={spec.sample_unit!r}")
    result = {
        "sample_unit": str(spec.sample_unit),
        "feature_set": str(spec.feature_set),
        "minimum_packets_per_session": int(minimum),
        "encrypted_only": bool(spec.encrypted_only),
        "label_is_eligible": True,
        "include_censored": bool(spec.include_censored),
        "allow_capped_sensitivity": bool(spec.allow_capped_sensitivity),
        "source_domain": "mcfp" if spec.split_mode == SOURCE_BALANCED_5FOLD else None,
    }
    if spec.sample_unit == "packet_prefix":
        result.update(
            {
                "prefix_packets": int(spec.prefix_packets or 0),
                "prefix_observation_policy": spec.prefix_observation_policy,
            }
        )
    if database_extraction is not None:
        result["database_extraction"] = database_extraction
        if spec.split_mode == SOURCE_BALANCED_5FOLD:
            exclusion = _cross_capture_overlap_exclusion(database_extraction)
            excluded_ids = [int(value) for value in exclusion["affected_session_ids"]]
            result["cross_capture_overlap_exclusion"] = {
                "minimum_packets": int(exclusion["minimum_packets"]),
                "affected_session_count": int(len(excluded_ids)),
                "affected_session_ids_sha256": hashlib.sha256(
                    json.dumps(excluded_ids, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
            }
    return result


def _manifest_path(spec: SessionDatasetSpec, database_extraction: dict) -> Path:
    eligibility = eligibility_for_spec(spec, database_extraction)
    payload = {
        "session_manifest_schema": SESSION_MANIFEST_SCHEMA_VERSION,
        "session_dataset_version": "session_v6_input_bound",
        "sample_unit": spec.sample_unit,
        "feature_set": spec.feature_set,
        "group_by": spec.group_by,
        "sample_size": int(spec.sample_size),
        "evaluation_mode": spec.evaluation_mode,
        "split_mode": spec.split_mode,
        "encrypted_only": bool(spec.encrypted_only),
        "include_censored": bool(spec.include_censored),
        "allow_capped_sensitivity": bool(spec.allow_capped_sensitivity),
        "window_seconds": None if spec.window_seconds is None else float(spec.window_seconds),
        "eligibility": eligibility,
        "random_state": int(ML_CONFIG["random_state"]),
    }
    if spec.sample_unit == "packet_prefix":
        payload.update(
            {
                "prefix_packets": int(spec.prefix_packets or 0),
                "prefix_observation_policy": spec.prefix_observation_policy,
            }
        )
    suffix = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    stem = (
        f"{spec.sample_unit}_{spec.feature_set}_{spec.split_mode}_"
        f"{spec.evaluation_mode}"
    )
    if spec.window_seconds is not None:
        stem += f"_{str(spec.window_seconds).replace('.', 'p')}s"
    if spec.prefix_packets is not None:
        stem += f"_{int(spec.prefix_packets)}pkt"
    if spec.prefix_observation_policy:
        stem += "_" + str(spec.prefix_observation_policy).replace("_", "-")
    return session_manifest_dir() / f"{stem}__{suffix}.json"


@contextmanager
def _manifest_lock(path: Path):
    """Serialize manifest creation so parallel feature runs cannot overwrite it."""
    lock_path = path.with_suffix(path.suffix + ".lock")
    timeout = float(SESSION_SPLIT_CONFIG.get("manifest_lock_timeout_seconds", 60))
    deadline = time.monotonic() + timeout
    descriptor = None
    while descriptor is None:
        try:
            descriptor = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(descriptor, str(os.getpid()).encode("ascii"))
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for manifest lock: {lock_path}")
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(descriptor)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _sample_without_replacement(values: list[int], count: int, seed: int) -> list[int]:
    if count >= len(values):
        return list(values)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(values), size=count, replace=False)
    chosen = [int(values[i]) for i in idx]
    chosen.sort()
    return chosen


def _eligible_session_pool(
    conn,
    *,
    min_packets: int,
    encrypted_only: bool = False,
    include_censored: bool = False,
    source_domain: str | None = None,
) -> pd.DataFrame:
    session_columns = {
        str(row[1]) for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
    }
    where = []
    if "label_is_eligible" in session_columns:
        where.append("COALESCE(s.label_is_eligible, 1) = 1")
    params: list[object] = []
    if encrypted_only:
        where.append("s.is_encrypted = 1")
    if not include_censored and "is_right_censored" in session_columns:
        where.append("COALESCE(s.is_right_censored, 0) = 0")
    if source_domain is not None:
        if "source_domain" not in session_columns:
            raise RuntimeError(
                "source-balanced evaluation requires the corrected provenance schema"
            )
        where.append("COALESCE(s.source_domain, '') = ?")
        params.append(str(source_domain))
    where_sql = " AND ".join(where) if where else "1=1"
    source_expr = (
        "COALESCE(s.source_domain, '')" if "source_domain" in session_columns else "''"
    )
    label_source_expr = (
        "COALESCE(s.label_source, '')" if "label_source" in session_columns else "''"
    )
    label_policy_expr = (
        "COALESCE(s.label_policy, '')" if "label_policy" in session_columns else "''"
    )
    censored_expr = (
        "COALESCE(s.is_right_censored, 0)"
        if "is_right_censored" in session_columns
        else "0"
    )
    query = f"""
        SELECT
            s.id AS session_id,
            s.dataset_id,
            s.is_malicious,
            COALESCE(s.malware_family, '') AS malware_family,
            {source_expr} AS source_domain,
            {label_source_expr} AS label_source,
            {label_policy_expr} AS label_policy,
            {censored_expr} AS is_right_censored,
            COUNT(p.id) AS n_packets
        FROM sessions s
        INNER JOIN packets p ON (p.session_id = s.id)
        WHERE {where_sql}
        GROUP BY s.id
        HAVING COUNT(p.id) >= ?
        ORDER BY s.id
    """
    params.append(int(min_packets))
    session_df = pd.read_sql_query(query, conn, params=params)
    return session_df


def sample_session_ids(
    conn,
    *,
    sample_size: int,
    min_packets: int,
    evaluation_mode: str,
    encrypted_only: bool = False,
    include_censored: bool = False,
    source_domain: str | None = None,
    seed: int | None = None,
    family_stratified: bool = True,
    exclude_session_ids: set[int] | None = None,
) -> list[int]:
    session_df = _eligible_session_pool(
        conn,
        min_packets=min_packets,
        encrypted_only=encrypted_only,
        include_censored=include_censored,
        source_domain=source_domain,
    )
    if session_df.empty:
        return []
    if exclude_session_ids:
        excluded = {int(value) for value in exclude_session_ids}
        session_df = session_df[
            ~session_df["session_id"].astype(int).isin(excluded)
        ].copy()
        if session_df.empty:
            return []

    mal_df = session_df[session_df["is_malicious"] == 1].copy()
    norm_df = session_df[session_df["is_malicious"] == 0].copy()
    if mal_df.empty or norm_df.empty:
        return []

    base_seed = int(seed if seed is not None else ML_CONFIG["random_state"])
    mode = str(evaluation_mode).strip().lower()
    if mode == "balanced":
        target_each = max(1, int(sample_size) // 2)
        target_each = min(target_each, len(mal_df), len(norm_df))
        if family_stratified:
            chosen_mal = capture_stratified_sample_ids(
                mal_df,
                target_each,
                base_seed + 11,
                id_col="session_id",
            )
            chosen_norm = capture_stratified_sample_ids(
                norm_df,
                target_each,
                base_seed + 29,
                id_col="session_id",
            )
        else:
            chosen_mal = _sample_without_replacement(
                mal_df["session_id"].astype(int).tolist(), target_each, base_seed + 11
            )
            chosen_norm = _sample_without_replacement(
                norm_df["session_id"].astype(int).tolist(), target_each, base_seed + 29
            )
        return sorted(chosen_mal + chosen_norm)

    if mode == "deployment":
        available = session_df["session_id"].astype(int).tolist()
        target = min(int(sample_size), len(available))
        captures = sorted(session_df["dataset_id"].astype(int).unique().tolist())
        if target < len(captures):
            raise RuntimeError(
                f"Deployment cohort size={target} cannot represent all {len(captures)} captures"
            )
        required: list[int] = []
        if source_domain == "mcfp":
            per_cell = int(
                SESSION_SPLIT_CONFIG.get("source_balanced_minimum_support_per_class", 1)
            )
            for capture_id in captures:
                capture_df = session_df[
                    session_df["dataset_id"].astype(int) == capture_id
                ]
                for label in (0, 1):
                    values = capture_df[
                        capture_df["is_malicious"].astype(int) == label
                    ]["session_id"].astype(int).tolist()
                    if len(values) < per_cell:
                        raise RuntimeError(
                            f"MCFP capture {capture_id} class {label} has {len(values)} "
                            f"eligible sessions; source-balanced deployment requires {per_cell}"
                        )
                    required.extend(
                        _sample_without_replacement(
                            values,
                            per_cell,
                            base_seed + 41 + capture_id * 101 + label * 17,
                        )
                    )
        else:
            for capture_id in captures:
                values = session_df[session_df["dataset_id"].astype(int) == capture_id][
                    "session_id"
                ].astype(int).tolist()
                required.extend(
                    _sample_without_replacement(values, 1, base_seed + 41 + capture_id * 101)
                )
        if target < len(required):
            raise RuntimeError(
                f"Deployment cohort size={target} is smaller than the required "
                f"source/class coverage floor={len(required)}"
            )
        remaining_pool = sorted(set(available) - set(required))
        chosen = sorted(
            required
            + _sample_without_replacement(
                remaining_pool,
                target - len(required),
                base_seed + 53,
            )
        )
        chosen_df = session_df[session_df["session_id"].isin(chosen)]
        if chosen_df["is_malicious"].nunique() < 2:
            raise RuntimeError(
                "Deployment-style Session sampling produced a single-class cohort. "
                "Increase sample_size or adjust filters."
            )
        return sorted(chosen)

    raise ValueError(f"Unknown Session evaluation_mode={evaluation_mode!r}")


def load_packets_for_session_ids(conn, session_ids: list[int]) -> pd.DataFrame:
    columns = [
        "packet_id",
        "session_id",
        "dataset_id",
        "packet_idx",
        "packet_size",
        "payload_size",
        "payload_ratio",
        "ratio_to_prev",
        "time_diff",
        "timestamp",
        "direction",
        "src_port",
        "dst_port",
        "protocol",
        "session_is_encrypted",
        "is_malicious",
        "malware_family",
        "source_domain",
        "label_source",
        "label_policy",
        "is_right_censored",
    ]
    if not session_ids:
        return pd.DataFrame(columns=columns)

    table_name = "_selected_session_sessions"
    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    conn.execute(
        f"CREATE TEMP TABLE {table_name} (session_id INTEGER PRIMARY KEY, ord INTEGER NOT NULL)"
    )
    try:
        conn.executemany(
            f"INSERT INTO {table_name} (session_id, ord) VALUES (?, ?)",
            ((int(session_id), idx) for idx, session_id in enumerate(session_ids)),
        )
        query = f"""
            SELECT
                p.id AS packet_id,
                p.session_id,
                s.dataset_id,
                p.packet_idx,
                p.packet_size,
                p.payload_size,
                p.payload_ratio,
                p.ratio_to_prev,
                p.time_diff,
                p.timestamp,
                p.direction,
                s.src_port,
                s.dst_port,
                s.protocol,
                s.is_encrypted AS session_is_encrypted,
                p.is_malicious,
                s.malware_family
                ,COALESCE(s.source_domain, '') AS source_domain
                ,COALESCE(s.label_source, '') AS label_source
                ,COALESCE(s.label_policy, '') AS label_policy
                ,COALESCE(s.is_right_censored, 0) AS is_right_censored
            FROM {table_name} q
            INNER JOIN sessions s ON (s.id = q.session_id)
            INNER JOIN packets p ON (p.session_id = q.session_id)
            ORDER BY q.ord, p.packet_idx
        """
        df = pd.read_sql_query(query, conn)
    finally:
        conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    return df


def derive_practical_packet_features(packet_df: pd.DataFrame) -> pd.DataFrame:
    df = packet_df.copy()
    if df.empty:
        return df

    df["direction_is_outgoing"] = (df["direction"].fillna("") == "outgoing").astype(int)
    prev_direction = df.groupby("session_id")["direction_is_outgoing"].shift(1)
    df["direction_switch"] = (
        (df["direction_is_outgoing"] != prev_direction.fillna(df["direction_is_outgoing"]))
        .astype(int)
    )
    df.loc[df["packet_idx"] == 0, "direction_switch"] = 0

    proto = df["protocol"].fillna("").str.lower()
    df["protocol_is_tcp"] = (proto == "tcp").astype(int)
    df["protocol_is_udp"] = (proto == "udp").astype(int)
    df["session_is_encrypted"] = df["session_is_encrypted"].fillna(0).astype(int)

    df["src_port"] = df["src_port"].fillna(0).astype(int)
    df["dst_port"] = df["dst_port"].fillna(0).astype(int)
    df["service_port"] = np.minimum(df["src_port"], df["dst_port"]).astype(int)
    df["src_port_well_known"] = (df["src_port"] <= 1024).astype(int)
    df["dst_port_well_known"] = (df["dst_port"] <= 1024).astype(int)
    df["src_port_ephemeral"] = (df["src_port"] >= 49152).astype(int)
    df["dst_port_ephemeral"] = (df["dst_port"] >= 49152).astype(int)
    df["service_port_is_tls"] = df["service_port"].isin(TLS_PORTS).astype(int)
    df["service_port_is_dns"] = df["service_port"].isin(DNS_PORTS).astype(int)
    df["service_port_is_web"] = df["service_port"].isin(WEB_PORTS).astype(int)

    session_counts = df.groupby("session_id")["packet_id"].transform("size").clip(lower=1)
    df["packet_idx_norm"] = df["packet_idx"].astype(float) / np.maximum(session_counts - 1, 1)
    session_start = df.groupby("session_id")["timestamp"].transform("min")
    df["time_since_session_start"] = (
        df["timestamp"].astype(float).fillna(0.0) - session_start.astype(float).fillna(0.0)
    )
    df["log_time_diff"] = np.log1p(df["time_diff"].clip(lower=0.0).astype(float))

    prev_packet_size = df.groupby("session_id")["packet_size"].shift(1).fillna(df["packet_size"])
    prev_payload_size = df.groupby("session_id")["payload_size"].shift(1).fillna(df["payload_size"])
    df["packet_size_delta"] = df["packet_size"].astype(float) - prev_packet_size.astype(float)
    df["payload_size_delta"] = df["payload_size"].astype(float) - prev_payload_size.astype(float)
    return df


def _safe_std(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def _round_float(value: float) -> float:
    return round(float(value), 6)


def _segment_summary(segment_df: pd.DataFrame, feature_cols: list[str], segment_index: int) -> dict:
    payload = {
        "segment_index": int(segment_index),
        "n_packets": int(len(segment_df)),
        "start_s": _round_float(segment_df["time_since_session_start"].min()),
        "end_s": _round_float(segment_df["time_since_session_start"].max()),
        "mean": [],
        "std": [],
    }
    for col in feature_cols:
        values = segment_df[col].astype(float).to_numpy()
        payload["mean"].append(_round_float(np.mean(values)))
        payload["std"].append(_round_float(_safe_std(values)))
    return payload


def serialize_segment_sequence(
    sample_df: pd.DataFrame,
    *,
    feature_set: str,
    window_seconds: float | None = None,
) -> str:
    feature_cols = get_feature_columns(feature_set)
    segment_size = int(SESSION_CONFIG.get("sequence_segment_size", 16))
    max_segments = int(SESSION_CONFIG.get("max_sequence_segments", 32))
    work = sample_df.sort_values("packet_idx").reset_index(drop=True)
    if window_seconds is not None:
        work = work[work["time_since_session_start"] <= float(window_seconds)].reset_index(drop=True)
    if work.empty:
        return json.dumps({"feature_names": feature_cols, "segments": [], "total_packets": 0})

    if len(work) <= segment_size * max_segments:
        bounds = list(range(0, len(work), segment_size))
        chunks = [work.iloc[start:start + segment_size] for start in bounds]
    else:
        split_points = np.array_split(np.arange(len(work)), max_segments)
        chunks = [work.iloc[idx] for idx in split_points if len(idx) > 0]

    segments = [
        _segment_summary(chunk.reset_index(drop=True), feature_cols, idx)
        for idx, chunk in enumerate(chunks)
    ]
    payload = {
        "feature_set": feature_set,
        "feature_names": feature_cols,
        "total_packets": int(len(work)),
        "duration_s": _round_float(work["time_since_session_start"].max()),
        "window_seconds": None if window_seconds is None else float(window_seconds),
        "segments": segments,
    }
    return json.dumps(payload, separators=(",", ":"))


def serialize_packet_prefix(
    sample_df: pd.DataFrame,
    *,
    feature_set: str,
) -> str:
    """Serialize ordered raw packet rows without full-record side information.

    Corrected 4E intentionally uses only the five causal minimal fields.  In
    particular, it excludes packet_idx_norm and every source/capture/host/label
    field, as well as the complete record length.  The requested packet budget
    is condition metadata rather than prompt content, so two saturated caps with
    byte-identical evidence also have byte-identical prompts.
    """
    if str(feature_set).strip().lower() != "minimal":
        raise ValueError(
            "Corrected packet-prefix inputs are restricted to feature_set=minimal"
        )
    feature_cols = get_feature_columns(feature_set)
    work = sample_df.sort_values("packet_idx").reset_index(drop=True)
    packet_rows = [
        [_round_float(value) for value in row]
        for row in work[feature_cols].astype(float).itertuples(index=False, name=None)
    ]
    payload = {
        "observation": "ordered_initial_packet_rows",
        "feature_set": feature_set,
        "feature_names": feature_cols,
        "observed_packet_count": int(len(work)),
        "packets": packet_rows,
    }
    return json.dumps(payload, separators=(",", ":"))


def _profile_payload(sample_df: pd.DataFrame, feature_cols: list[str]) -> dict[str, float]:
    payload: dict[str, float] = {}
    for col in feature_cols:
        values = sample_df[col].astype(float).to_numpy()
        payload[f"{col}__mean"] = float(np.mean(values))
        payload[f"{col}__std"] = _safe_std(values)
        payload[f"{col}__min"] = float(np.min(values))
        payload[f"{col}__max"] = float(np.max(values))
        payload[f"{col}__p25"] = float(np.percentile(values, 25))
        payload[f"{col}__p75"] = float(np.percentile(values, 75))
    payload["sample_n_packets"] = float(len(sample_df))
    payload["sample_duration_s"] = float(sample_df["time_since_session_start"].max())
    return payload


def _window_groups(sample_df: pd.DataFrame, window_seconds: float) -> list[pd.DataFrame]:
    work = sample_df.sort_values("packet_idx").reset_index(drop=True)
    if work.empty:
        return []
    window = max(float(window_seconds), 1e-9)
    window_index = np.floor(work["time_since_session_start"].astype(float) / window).astype(int)
    return [
        group.reset_index(drop=True)
        for _idx, group in work.assign(_window_index=window_index).groupby("_window_index", sort=True)
        if not group.empty
    ]


def _behavior_window_profile(sample_df: pd.DataFrame, feature_cols: list[str], window_seconds: float) -> dict[str, float]:
    payload = _profile_payload(sample_df, feature_cols)
    windows = _window_groups(sample_df, window_seconds)
    packet_counts = np.asarray([len(window) for window in windows], dtype=float)
    durations = np.asarray(
        [
            max(
                float(window["time_since_session_start"].max())
                - float(window["time_since_session_start"].min()),
                0.0,
            )
            for window in windows
        ],
        dtype=float,
    )
    payload["window_n_windows"] = float(len(windows))
    payload["window_packets_mean"] = float(np.mean(packet_counts)) if len(packet_counts) else 0.0
    payload["window_packets_std"] = _safe_std(packet_counts) if len(packet_counts) else 0.0
    payload["window_packets_max"] = float(np.max(packet_counts)) if len(packet_counts) else 0.0
    payload["window_duration_mean"] = float(np.mean(durations)) if len(durations) else 0.0
    payload["window_duration_std"] = _safe_std(durations) if len(durations) else 0.0
    payload["window_duration_max"] = float(np.max(durations)) if len(durations) else 0.0
    return payload


def serialize_behavior_window_sequence(
    sample_df: pd.DataFrame,
    *,
    feature_set: str,
    window_seconds: float,
) -> str:
    feature_cols = get_feature_columns(feature_set)
    windows = _window_groups(sample_df, window_seconds)
    max_windows = int(SESSION_CONFIG.get("max_sequence_segments", 32))
    reported: list[dict] = []
    if len(windows) <= max_windows:
        for idx, window in enumerate(windows):
            summary = _segment_summary(window, feature_cols, idx)
            summary["source_window_start"] = int(idx)
            summary["source_window_end"] = int(idx)
            summary["n_source_windows"] = 1
            reported.append(summary)
    else:
        for out_idx, source_indices in enumerate(np.array_split(np.arange(len(windows)), max_windows)):
            if len(source_indices) == 0:
                continue
            merged = pd.concat(
                [windows[int(source_idx)] for source_idx in source_indices],
                ignore_index=True,
            )
            summary = _segment_summary(merged, feature_cols, out_idx)
            summary["source_window_start"] = int(source_indices[0])
            summary["source_window_end"] = int(source_indices[-1])
            summary["n_source_windows"] = int(len(source_indices))
            reported.append(summary)
    payload = {
        "feature_set": feature_set,
        "feature_names": feature_cols,
        "window_seconds": float(window_seconds),
        "total_packets": int(len(sample_df)),
        "total_windows": int(len(windows)),
        "reported_windows": int(len(reported)),
        "window_reporting": "all" if len(windows) <= max_windows else "compressed_ordered_bins",
        "duration_s": _round_float(sample_df["time_since_session_start"].max()) if len(sample_df) else 0.0,
        "windows": reported,
    }
    return json.dumps(payload, separators=(",", ":"))


def _session_start_time(packet_df: pd.DataFrame) -> float:
    timestamps = pd.to_numeric(packet_df["timestamp"], errors="coerce").dropna()
    if timestamps.empty:
        session_id = packet_df["session_id"].iloc[0] if len(packet_df) else "unknown"
        raise RuntimeError(f"Session {session_id} has no usable packet timestamp")
    return float(timestamps.min())


def _sample_provenance(packet_df: pd.DataFrame) -> dict:
    first = packet_df.iloc[0]
    return {
        "source_domain": str(first.get("source_domain") or ""),
        "label_source": str(first.get("label_source") or ""),
        "label_policy": str(first.get("label_policy") or ""),
        "is_right_censored": int(first.get("is_right_censored") or 0),
    }


def build_session_sequence_samples(packet_df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    feature_cols = get_feature_columns(feature_set)
    rows: list[dict] = []
    for session_id, group in packet_df.groupby("session_id", sort=True):
        work = group.sort_values("packet_idx").reset_index(drop=True)
        profile = _profile_payload(work, feature_cols)
        rows.append(
            {
                "packet_id": int(session_id),
                "session_id": int(session_id),
                "dataset_id": int(work["dataset_id"].iloc[0]),
                "is_malicious": int(work["is_malicious"].iloc[0]),
                "malware_family": str(work["malware_family"].iloc[0] or ""),
                "session_start_time": _session_start_time(work),
                "sample_unit": "session_sequence",
                "feature_set": feature_set,
                "window_seconds": None,
                "sequence_json": serialize_segment_sequence(work, feature_set=feature_set),
                **_sample_provenance(work),
                **profile,
            }
        )
    return pd.DataFrame(rows)


def build_packet_prefix_samples(
    packet_df: pd.DataFrame,
    feature_set: str,
    *,
    prefix_packets: int,
    observation_policy: str,
) -> pd.DataFrame:
    """Build one ordered record-prefix observation per corrected session.

    ``first_n_packets`` requires an exact N-row prefix.  The publication profile
    instead uses ``up_to_n_or_extracted_record_end`` because the accepted five-capture
    corpus contains many complete records shorter than 10 packets.  Both modes
    retain their semantics explicitly in every row and manifest.
    """
    budget = int(prefix_packets)
    if budget <= 0:
        raise ValueError("prefix_packets must be positive")
    policy = str(observation_policy).strip().lower()
    if policy not in {"first_n_packets", "up_to_n_or_extracted_record_end"}:
        raise ValueError(f"Unknown packet-prefix observation policy={observation_policy!r}")
    feature_cols = get_feature_columns(feature_set)
    rows: list[dict] = []
    for session_id, group in packet_df.groupby("session_id", sort=True):
        full = group.sort_values("packet_idx").reset_index(drop=True)
        source_count = int(len(full))
        if source_count < budget and policy == "first_n_packets":
            continue
        observed = full.iloc[: min(budget, source_count)].copy().reset_index(drop=True)
        closed_before_budget = source_count < budget
        sequence_json = serialize_packet_prefix(
            observed,
            feature_set=feature_set,
        )
        profile = _profile_payload(observed, feature_cols)
        rows.append(
            {
                "packet_id": int(session_id),
                "session_id": int(session_id),
                "dataset_id": int(full["dataset_id"].iloc[0]),
                "is_malicious": int(full["is_malicious"].iloc[0]),
                "malware_family": str(full["malware_family"].iloc[0] or ""),
                "session_start_time": _session_start_time(full),
                "sample_unit": "packet_prefix",
                "feature_set": feature_set,
                "window_seconds": None,
                "prefix_packets": budget,
                "prefix_observation_policy": policy,
                "observed_packet_count": int(len(observed)),
                "source_session_packet_count": source_count,
                "extracted_record_ended_before_budget": bool(closed_before_budget),
                "prefix_content_hash": hashlib.sha256(
                    sequence_json.encode("utf-8")
                ).hexdigest(),
                "sequence_json": sequence_json,
                **_sample_provenance(full),
                **profile,
            }
        )
    return pd.DataFrame(rows)


def build_behavior_window_samples(
    packet_df: pd.DataFrame,
    feature_set: str,
    *,
    window_seconds: float,
    min_packets: int,
) -> pd.DataFrame:
    feature_cols = get_feature_columns(feature_set)
    window_code = int(round(float(window_seconds) * 1000))
    rows: list[dict] = []
    for session_id, group in packet_df.groupby("session_id", sort=True):
        work = group.sort_values("packet_idx").reset_index(drop=True)
        if len(work) < int(min_packets):
            continue
        windows = _window_groups(work, float(window_seconds))
        if not windows:
            continue
        profile = _behavior_window_profile(work, feature_cols, float(window_seconds))
        rows.append(
            {
                "packet_id": int(session_id) * 100000 + window_code,
                "session_id": int(session_id),
                "dataset_id": int(work["dataset_id"].iloc[0]),
                "is_malicious": int(work["is_malicious"].iloc[0]),
                "malware_family": str(work["malware_family"].iloc[0] or ""),
                "session_start_time": _session_start_time(work),
                "sample_unit": "behavior_window",
                "feature_set": feature_set,
                "window_seconds": float(window_seconds),
                "sequence_json": serialize_behavior_window_sequence(
                    work,
                    feature_set=feature_set,
                    window_seconds=window_seconds,
                ),
                **_sample_provenance(work),
                **profile,
            }
        )
    return pd.DataFrame(rows)


def build_packet_ablation_samples(
    packet_df: pd.DataFrame,
    feature_set: str,
    sample_size: int,
    *,
    evaluation_mode: str,
    packet_ids: list[int] | None = None,
) -> pd.DataFrame:
    feature_cols = get_feature_columns(feature_set)
    base = packet_df.copy().sort_values(["is_malicious", "packet_id"]).reset_index(drop=True)
    base_seed = int(ML_CONFIG["random_state"])
    mode = str(evaluation_mode).strip().lower()

    if packet_ids is not None:
        wanted = [int(packet_id) for packet_id in packet_ids]
        order = {packet_id: idx for idx, packet_id in enumerate(wanted)}
        work = base[base["packet_id"].astype(int).isin(order)].copy()
        if len(work) != len(wanted):
            missing = sorted(set(wanted) - set(work["packet_id"].astype(int).tolist()))
            raise RuntimeError(
                f"Unable to reconstruct packet-ablation cohort; missing {len(missing)} packet ids"
            )
        work["_manifest_order"] = work["packet_id"].astype(int).map(order)
        work = work.sort_values("_manifest_order").drop(columns=["_manifest_order"]).reset_index(drop=True)
    elif mode == "balanced":
        mal = base[base["is_malicious"] == 1]
        norm = base[base["is_malicious"] == 0]
        target_each = min(int(sample_size) // 2, len(mal), len(norm))
        mal_ids = capture_stratified_sample_ids(
            mal,
            target_each,
            base_seed + 101,
            id_col="packet_id",
        )
        norm_ids = capture_stratified_sample_ids(
            norm,
            target_each,
            base_seed + 211,
            id_col="packet_id",
        )
        chosen = set(mal_ids + norm_ids)
        work = base[base["packet_id"].isin(chosen)].copy().reset_index(drop=True)
    elif mode == "deployment":
        packet_ids = base["packet_id"].astype(int).tolist()
        target_size = min(int(sample_size), len(packet_ids))
        if target_size <= 0:
            return pd.DataFrame()
        source_class_cells = sorted(
            {
                (int(row.dataset_id), int(row.is_malicious))
                for row in base[["dataset_id", "is_malicious"]].itertuples(index=False)
            }
        )
        if target_size < len(source_class_cells):
            raise RuntimeError(
                f"Deployment packet cohort size={target_size} cannot represent all "
                f"{len(source_class_cells)} capture/class cells"
            )
        required: list[int] = []
        for capture_id, class_label in source_class_cells:
            cell_ids = base[
                (base["dataset_id"].astype(int) == capture_id)
                & (base["is_malicious"].astype(int) == class_label)
            ]["packet_id"].astype(int).tolist()
            required.extend(
                _sample_without_replacement(
                    cell_ids,
                    1,
                    base_seed + 307 + capture_id * 101 + class_label * 1009,
                )
            )
        remaining_pool = sorted(set(packet_ids) - set(required))
        chosen_ids = required + _sample_without_replacement(
            remaining_pool,
            target_size - len(required),
            base_seed + 401,
        )
        work = base[base["packet_id"].isin(set(chosen_ids))].copy().reset_index(drop=True)
        if work["is_malicious"].nunique() < 2:
            raise RuntimeError(
                "Deployment-style packet-ablation sampling produced a single-class cohort. "
                "Increase SESSION_CONFIG['packet_ablation_sample_size'] to keep deployment-mode "
                "evaluation informative."
            )
    else:
        raise ValueError(f"Unknown Session evaluation_mode={evaluation_mode!r}")

    session_starts = {
        int(session_id): _session_start_time(group)
        for session_id, group in base.groupby("session_id", sort=False)
    }
    rows: list[dict] = []
    for row in work.itertuples(index=False):
        payload = {col: float(getattr(row, col)) for col in feature_cols}
        rows.append(
            {
                "packet_id": int(row.packet_id),
                "session_id": int(row.session_id),
                "dataset_id": int(row.dataset_id),
                "is_malicious": int(row.is_malicious),
                "malware_family": str(row.malware_family or ""),
                "session_start_time": float(session_starts[int(row.session_id)]),
                "sample_unit": "packet_ablation",
                "feature_set": feature_set,
                "window_seconds": None,
                "sequence_json": json.dumps(payload, separators=(",", ":")),
                "source_domain": str(getattr(row, "source_domain", "") or ""),
                "label_source": str(getattr(row, "label_source", "") or ""),
                "label_policy": str(getattr(row, "label_policy", "") or ""),
                "is_right_censored": int(getattr(row, "is_right_censored", 0) or 0),
                **payload,
            }
        )
    return pd.DataFrame(rows)


def build_session_dataset(
    conn, spec: SessionDatasetSpec, database_extraction: dict
) -> tuple[pd.DataFrame, list[str]]:
    eligibility = eligibility_for_spec(spec)
    min_packets = int(eligibility["minimum_packets_per_session"])
    overlap_excluded_session_ids: set[int] = set()
    if spec.split_mode == SOURCE_BALANCED_5FOLD:
        exclusion = _cross_capture_overlap_exclusion(database_extraction)
        overlap_excluded_session_ids = {
            int(value) for value in exclusion["affected_session_ids"]
        }
    session_ids = sample_session_ids(
        conn,
        sample_size=int(spec.sample_size),
        min_packets=min_packets,
        evaluation_mode=spec.evaluation_mode,
        encrypted_only=bool(spec.encrypted_only),
        seed=int(ML_CONFIG["random_state"]),
        family_stratified=bool(
            SESSION_SPLIT_CONFIG.get("balanced_family_stratified", True)
        ),
        include_censored=bool(spec.include_censored),
        source_domain="mcfp" if spec.split_mode == SOURCE_BALANCED_5FOLD else None,
        exclude_session_ids=overlap_excluded_session_ids,
    )
    if not session_ids:
        return pd.DataFrame(), []

    packet_df = load_packets_for_session_ids(conn, session_ids)
    packet_df = derive_practical_packet_features(packet_df)

    if spec.sample_unit == "session_sequence":
        dataset = build_session_sequence_samples(packet_df, spec.feature_set)
        return dataset, profile_feature_columns(spec.feature_set)
    if spec.sample_unit == "packet_prefix":
        if spec.prefix_packets is None or not spec.prefix_observation_policy:
            raise ValueError(
                "packet_prefix requires prefix_packets and prefix_observation_policy"
            )
        dataset = build_packet_prefix_samples(
            packet_df,
            spec.feature_set,
            prefix_packets=int(spec.prefix_packets),
            observation_policy=str(spec.prefix_observation_policy),
        )
        return dataset, packet_prefix_feature_columns(spec.feature_set)
    if spec.sample_unit == "behavior_window":
        if spec.window_seconds is None:
            raise ValueError("behavior_window requires window_seconds")
        dataset = build_behavior_window_samples(
            packet_df,
            spec.feature_set,
            window_seconds=float(spec.window_seconds),
            min_packets=int(SESSION_CONFIG.get("behavior_window_min_packets", 6)),
        )
        return dataset, behavior_window_feature_columns(spec.feature_set)
    if spec.sample_unit == "packet_ablation":
        dataset = build_packet_ablation_samples(
            packet_df,
            spec.feature_set,
            sample_size=int(spec.sample_size),
            evaluation_mode=spec.evaluation_mode,
        )
        return dataset, get_feature_columns(spec.feature_set)
    raise ValueError(f"Unknown sample_unit={spec.sample_unit!r}")


def _session_ids_for_packet_ids(conn, packet_ids: list[int]) -> list[int]:
    if not packet_ids:
        return []
    table_name = "_selected_session_packet_ids"
    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    conn.execute(f"CREATE TEMP TABLE {table_name} (packet_id INTEGER PRIMARY KEY)")
    try:
        conn.executemany(
            f"INSERT INTO {table_name} (packet_id) VALUES (?)",
            ((int(packet_id),) for packet_id in packet_ids),
        )
        rows = conn.execute(
            f"""
            SELECT DISTINCT p.session_id
            FROM packets p
            INNER JOIN {table_name} q ON (q.packet_id = p.id)
            ORDER BY p.session_id
            """
        ).fetchall()
    finally:
        conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    return [int(row[0]) for row in rows]


def build_session_dataset_from_manifest(
    conn,
    spec: SessionDatasetSpec,
    manifest: dict,
) -> tuple[pd.DataFrame, list[str]]:
    cohort_ids = [int(packet_id) for packet_id in manifest.get("cohort_sample_ids", [])]
    if not cohort_ids:
        raise RuntimeError("Session manifest does not contain a frozen cohort")

    if spec.sample_unit in {"session_sequence", "packet_prefix"}:
        session_ids = cohort_ids
    elif spec.sample_unit == "behavior_window":
        session_ids = sorted({int(packet_id) // 100000 for packet_id in cohort_ids})
    elif spec.sample_unit == "packet_ablation":
        session_ids = _session_ids_for_packet_ids(conn, cohort_ids)
    else:
        raise ValueError(f"Unknown sample_unit={spec.sample_unit!r}")

    packet_df = load_packets_for_session_ids(conn, session_ids)
    packet_df = derive_practical_packet_features(packet_df)

    if spec.sample_unit == "session_sequence":
        dataset = build_session_sequence_samples(packet_df, spec.feature_set)
        feature_cols = profile_feature_columns(spec.feature_set)
    elif spec.sample_unit == "packet_prefix":
        if spec.prefix_packets is None or not spec.prefix_observation_policy:
            raise ValueError(
                "packet_prefix requires prefix_packets and prefix_observation_policy"
            )
        dataset = build_packet_prefix_samples(
            packet_df,
            spec.feature_set,
            prefix_packets=int(spec.prefix_packets),
            observation_policy=str(spec.prefix_observation_policy),
        )
        feature_cols = packet_prefix_feature_columns(spec.feature_set)
    elif spec.sample_unit == "behavior_window":
        if spec.window_seconds is None:
            raise ValueError("behavior_window requires window_seconds")
        dataset = build_behavior_window_samples(
            packet_df,
            spec.feature_set,
            window_seconds=float(spec.window_seconds),
            min_packets=int(SESSION_CONFIG.get("behavior_window_min_packets", 6)),
        )
        feature_cols = behavior_window_feature_columns(spec.feature_set)
    else:
        dataset = build_packet_ablation_samples(
            packet_df,
            spec.feature_set,
            sample_size=len(cohort_ids),
            evaluation_mode=spec.evaluation_mode,
            packet_ids=cohort_ids,
        )
        feature_cols = get_feature_columns(spec.feature_set)

    missing = sorted(set(cohort_ids) - set(dataset["packet_id"].astype(int).tolist()))
    if missing:
        raise RuntimeError(
            f"Unable to reconstruct Session manifest cohort; missing {len(missing)} sample ids"
        )
    return dataset, feature_cols


def _validate_manifest_request(manifest: dict, spec: SessionDatasetSpec) -> None:
    expected_filters = {
        "sample_unit": spec.sample_unit,
        "feature_set": spec.feature_set,
        "group_by": spec.group_by,
        "evaluation_mode": spec.evaluation_mode,
        "encrypted_only": bool(spec.encrypted_only),
        "include_censored": bool(spec.include_censored),
        "allow_capped_sensitivity": bool(spec.allow_capped_sensitivity),
        "window_seconds": None if spec.window_seconds is None else float(spec.window_seconds),
        "requested_sample_size": int(spec.sample_size),
    }
    if spec.sample_unit == "packet_prefix":
        expected_filters.update(
            {
                "prefix_packets": int(spec.prefix_packets or 0),
                "prefix_observation_policy": spec.prefix_observation_policy,
            }
        )
    if manifest.get("cohort_filters") != expected_filters:
        raise RuntimeError(
            "Frozen session manifest filters do not match the requested experiment: "
            f"{manifest.get('cohort_filters')} != {expected_filters}"
        )


def _build_manifest_for_spec(
    dataset: pd.DataFrame, spec: SessionDatasetSpec, database_extraction: dict
) -> dict:
    eligibility = eligibility_for_spec(spec, database_extraction)
    expected_families = list(SESSION_CONFIG["expected_malware_families"])
    if spec.sample_unit == "session_sequence":
        numeric_input_columns = profile_feature_columns(spec.feature_set)
    elif spec.sample_unit == "packet_prefix":
        numeric_input_columns = packet_prefix_feature_columns(spec.feature_set)
    elif spec.sample_unit == "behavior_window":
        numeric_input_columns = behavior_window_feature_columns(spec.feature_set)
    elif spec.sample_unit == "packet_ablation":
        numeric_input_columns = get_feature_columns(spec.feature_set)
    else:
        raise ValueError(f"Unknown sample_unit={spec.sample_unit!r}")
    model_input_columns = [
        "packet_id",
        "session_id",
        "dataset_id",
        "feature_set",
        "sample_unit",
        "window_seconds",
    ]
    if spec.sample_unit == "packet_prefix":
        model_input_columns.append("prefix_observation_policy")
    model_input_columns = list(
        dict.fromkeys([*model_input_columns, *numeric_input_columns, "sequence_json"])
    )
    common = {
        "experiment_key": f"Session_{spec.sample_unit}",
        "evaluation_mode": spec.evaluation_mode,
        "cohort_filters": {
            "sample_unit": spec.sample_unit,
            "feature_set": spec.feature_set,
            "group_by": spec.group_by,
            "evaluation_mode": spec.evaluation_mode,
            "encrypted_only": bool(spec.encrypted_only),
            "include_censored": bool(spec.include_censored),
            "allow_capped_sensitivity": bool(spec.allow_capped_sensitivity),
            "window_seconds": None if spec.window_seconds is None else float(spec.window_seconds),
            "requested_sample_size": int(spec.sample_size),
        },
        "eligibility": eligibility,
        "expected_families": expected_families,
        "random_state": int(ML_CONFIG["random_state"]),
        "model_input_columns": model_input_columns,
    }
    if spec.sample_unit == "packet_prefix":
        common["cohort_filters"].update(
            {
                "prefix_packets": int(spec.prefix_packets or 0),
                "prefix_observation_policy": spec.prefix_observation_policy,
            }
        )
        grouped = []
        for (dataset_id, label), group in dataset.groupby(
            ["dataset_id", "is_malicious"], sort=True
        ):
            total = int(len(group))
            reaches = int(
                (group["source_session_packet_count"].astype(int) >= int(spec.prefix_packets or 0)).sum()
            )
            grouped.append(
                {
                    "dataset_id": int(dataset_id),
                    "ground_truth": int(label),
                    "cohort_count": total,
                    "reaches_requested_budget_count": reaches,
                    "extracted_record_ended_before_budget_count": int(total - reaches),
                    "reaches_requested_budget_rate": float(reaches / max(total, 1)),
                }
            )
        common["protocol_metadata"] = {
            "packet_prefix_observation_audit": {
                "prefix_packets": int(spec.prefix_packets or 0),
                "observation_policy": spec.prefix_observation_policy,
                "model_input_excludes_requested_budget": True,
                "model_input_excludes_full_session_length": True,
                "by_capture_and_label": grouped,
            }
        }
    if spec.split_mode in {SOURCE_BALANCED_5FOLD, CAPTURE_DISJOINT_5FOLD}:
        minimum_support = int(
            SESSION_SPLIT_CONFIG[
                "source_balanced_minimum_support_per_class"
                if spec.split_mode == SOURCE_BALANCED_5FOLD
                else "minimum_test_support_per_class"
            ]
        )
        return build_session_split_manifest(
            dataset,
            split_mode=spec.split_mode,
            minimum_test_support_per_class=minimum_support,
            minimum_validation_support_per_class=minimum_support,
            **common,
        )
    if spec.split_mode == WITHIN_CAPTURE_TEMPORAL:
        return build_session_split_manifest(
            dataset,
            split_mode=spec.split_mode,
            train_fraction=float(SESSION_SPLIT_CONFIG["within_capture_train_fraction"]),
            validation_fraction=float(
                SESSION_SPLIT_CONFIG["within_capture_validation_fraction"]
            ),
            test_fraction=float(SESSION_SPLIT_CONFIG["within_capture_test_fraction"]),
            minimum_sessions_per_capture=int(
                SESSION_SPLIT_CONFIG["within_capture_minimum_sessions_per_capture"]
            ),
            **common,
        )
    raise ValueError(f"Unknown session split mode={spec.split_mode!r}")


def load_or_create_session_manifest(conn, spec: SessionDatasetSpec) -> tuple[pd.DataFrame, list[str], dict, Path]:
    database_extraction = _database_extraction_provenance(conn, spec)
    manifest_path = _manifest_path(spec, database_extraction)
    eligibility = eligibility_for_spec(spec, database_extraction)
    with _manifest_lock(manifest_path):
        if manifest_path.exists():
            manifest = load_session_manifest(
                manifest_path,
                expected_split_mode=spec.split_mode,
                expected_eligibility=eligibility,
            )
            _validate_manifest_request(manifest, spec)
            dataset, feature_cols = build_session_dataset_from_manifest(conn, spec, manifest)
            return dataset, feature_cols, manifest, manifest_path

        dataset, feature_cols = build_session_dataset(
            conn, spec, database_extraction
        )
        if dataset.empty:
            raise RuntimeError(
                f"Unable to build session dataset for sample_unit={spec.sample_unit}, "
                f"feature_set={spec.feature_set}, split_mode={spec.split_mode}"
            )
        manifest = _build_manifest_for_spec(dataset, spec, database_extraction)
        save_session_manifest(manifest_path, manifest)
        return dataset, feature_cols, manifest, manifest_path
