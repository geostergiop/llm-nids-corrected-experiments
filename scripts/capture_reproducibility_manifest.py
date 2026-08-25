#!/usr/bin/env python3
"""Freeze corpus, code, database, dependency, and hardware provenance for a run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    DB_PATH,
    LLM_CONFIG,
    MNT_ATTACK_DIR,
    MNT_PRIMARY_ATTACK_METADATA,
    SESSION_SPLIT_CONFIG,
)
from src.feature_extraction import _extraction_config_hash
from src.session_support import require_source_balanced_support


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _require_clean_worktree(status_porcelain: str, *, allow_dirty: bool) -> None:
    if status_porcelain and not allow_dirty:
        raise RuntimeError(
            "Refusing to freeze publication provenance from a dirty worktree. "
            "Commit the exact corrected code and rerun; use the explicit dirty-tree "
            "override only for a non-public development snapshot."
        )


def _code_inventory() -> list[dict]:
    roots = [PROJECT_ROOT / "configs", PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"]
    paths = [PROJECT_ROOT / "run_all.py", PROJECT_ROOT / "requirements-rerun.lock"]
    for root in roots:
        paths.extend(root.rglob("*.py"))
    return [
        {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(set(paths))
        if path.is_file()
    ]


def _memory_bytes() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def _database_inventory(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Database does not exist: {path}")
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT id, name, source_url, malware_family, malware_type,
                   source_domain, capture_role, pcap_sha256, raw_frame_count,
                   extraction_config_hash,
                   eligible_packet_count, retained_packet_count, packet_cap,
                   extracted_session_count,
                   inserted_packet_count,
                   cap_reached, pcap_start_timestamp, cutoff_timestamp,
                   scan_complete, extraction_complete
            FROM datasets ORDER BY id
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def _validate_corrected_database(path: Path, rows: list[dict]) -> dict:
    """Reject a legacy or unrelated DB before it is frozen as corrected evidence."""
    expected = {
        f"mnt-attack-{stem}": metadata
        for stem, metadata in MNT_PRIMARY_ATTACK_METADATA.items()
    }
    observed = {str(row.get("name")): row for row in rows}
    required_count = int(
        SESSION_SPLIT_CONFIG.get("source_balanced_required_primary_capture_count", 5)
    )
    if len(expected) != required_count:
        raise RuntimeError(
            "Corrected provenance cannot be frozen until exactly "
            f"{required_count} primary captures are configured; observed={len(expected)}"
        )
    if len(rows) != required_count or set(observed) != set(expected):
        raise RuntimeError(
            f"Corrected provenance requires exactly {required_count} pinned MCFP datasets; "
            f"observed={sorted(observed)}"
        )
    for name, metadata in expected.items():
        row = observed[name]
        problems = []
        if str(row.get("source_domain")) != "mcfp":
            problems.append("source_domain")
        if str(row.get("capture_role")) != "host_time_policy_labeled":
            problems.append("capture_role")
        if str(row.get("pcap_sha256")) != str(metadata["pcap_sha256"]):
            problems.append("pcap_sha256")
        if str(row.get("malware_family")) != str(metadata["family"]):
            problems.append("scenario_metadata_name")
        if not str(row.get("extraction_config_hash") or "").strip():
            problems.append("extraction_config_hash")
        expected_extraction_hash = _extraction_config_hash(
            pcap_sha256=str(metadata["pcap_sha256"]),
            max_packets=None,
            source_domain="mcfp",
            label_metadata=metadata,
        )
        if str(row.get("extraction_config_hash") or "") != expected_extraction_hash:
            problems.append("extraction_config_hash_recompute_mismatch")
        if row.get("packet_cap") is not None:
            problems.append("packet_cap_not_uncapped")
        if int(row.get("cap_reached") or 0) != 0:
            problems.append("cap_reached")
        if int(row.get("scan_complete") or 0) != 1:
            problems.append("pcap_full_scan_incomplete")
        if int(row.get("extraction_complete") or 0) != 1:
            problems.append("extraction_incomplete")
        if int(row.get("eligible_packet_count") or -1) != int(
            row.get("retained_packet_count") or -2
        ):
            problems.append("eligible_retained_count_mismatch")
        if int(row.get("extracted_session_count") or 0) <= 0:
            problems.append("missing_extracted_sessions")
        if problems:
            raise RuntimeError(
                f"Corrected database dataset {name} failed provenance checks: {problems}"
            )

    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        policies = sorted(
            {
                str(row[0] or "")
                for row in conn.execute(
                    "SELECT DISTINCT label_policy FROM sessions"
                )
            }
        )
        source_domains = sorted(
            {str(row[0] or "") for row in conn.execute("SELECT DISTINCT source_domain FROM sessions")}
        )
        session_count = int(conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
        actual_counts = {
            int(row[0]): (int(row[1]), int(row[2]))
            for row in conn.execute(
                """
                SELECT d.id,
                       (SELECT COUNT(*) FROM sessions s WHERE s.dataset_id=d.id),
                       (SELECT COUNT(*) FROM packets p JOIN sessions s
                        ON s.id=p.session_id WHERE s.dataset_id=d.id)
                FROM datasets d
                """
            )
        }
        support_audit = require_source_balanced_support(conn)
    finally:
        conn.close()
    if policies != ["mcfp_infected_host_and_time_boundary_v2"]:
        raise RuntimeError(f"Corrected database has unexpected label policies: {policies}")
    if source_domains != ["mcfp"] or session_count <= 0:
        raise RuntimeError(
            "Corrected database must contain only nonempty MCFP session rows; "
            f"source_domains={source_domains}, sessions={session_count}"
        )
    for row in rows:
        actual_sessions, actual_packets = actual_counts[int(row["id"])]
        if int(row.get("extracted_session_count") or -1) != actual_sessions:
            raise RuntimeError(
                f"Stored/actual session count mismatch for {row['name']}: "
                f"{row.get('extracted_session_count')}/{actual_sessions}"
            )
        if int(row.get("inserted_packet_count") or -1) != actual_packets:
            raise RuntimeError(
                f"Stored/actual inserted-packet count mismatch for {row['name']}: "
                f"{row.get('inserted_packet_count')}/{actual_packets}"
            )
    return support_audit


def _snapshot_database(source: Path, destination: Path) -> None:
    """Create an atomic logical SQLite snapshot, including committed WAL rows."""
    if not source.exists():
        raise FileNotFoundError(f"Database does not exist: {source}")
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen database snapshot: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Stale snapshot temporary exists: {temporary}")
    source_uri = f"file:{source.as_posix()}?mode=ro"
    source_conn = sqlite3.connect(source_uri, uri=True)
    destination_conn = sqlite3.connect(str(temporary))
    try:
        source_conn.backup(destination_conn)
        destination_conn.commit()
        integrity = destination_conn.execute("PRAGMA integrity_check").fetchone()[0]
        if str(integrity).lower() != "ok":
            raise RuntimeError(f"Frozen SQLite snapshot failed integrity_check: {integrity}")
    finally:
        destination_conn.close()
        source_conn.close()
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--database", default=str(DB_PATH))
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--openai-api-path", choices=["responses"], default="responses"
    )
    parser.add_argument("--api-replicates", type=int, default=1)
    parser.add_argument(
        "--memory-family-mode", choices=["neutral", "verified"], default="neutral"
    )
    parser.add_argument(
        "--allow-dirty-development-snapshot",
        action="store_true",
        help="Permit a dirty tree only for a non-public development snapshot",
    )
    args = parser.parse_args()
    if not all(ch.isalnum() or ch in {"-", "_"} for ch in args.run_id):
        raise ValueError("run ID may contain only letters, digits, '-' and '_'")
    if args.api_replicates <= 0:
        raise ValueError("--api-replicates must be positive")
    git_status_porcelain = _git("status", "--porcelain")
    _require_clean_worktree(
        git_status_porcelain,
        allow_dirty=bool(args.allow_dirty_development_snapshot),
    )

    database_path = Path(args.database).expanduser().resolve()
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else PROJECT_ROOT / "results" / "reproducibility" / f"{args.run_id}.json"
    )
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite reproducibility manifest: {output}")
    database_snapshot_path = output.with_suffix(".database.sqlite")
    corpus = []
    for stem, metadata in MNT_PRIMARY_ATTACK_METADATA.items():
        path = MNT_ATTACK_DIR / f"{stem}.pcap"
        if not path.exists():
            raise FileNotFoundError(path)
        observed = _sha256(path)
        expected = str(metadata["pcap_sha256"])
        if observed != expected:
            raise RuntimeError(f"Checksum mismatch for {path}: {observed} != {expected}")
        corpus.append(
            {
                "filename": path.name,
                "bytes": path.stat().st_size,
                "sha256": observed,
                "scenario_id": metadata["scenario_id"],
                "scenario_metadata_name": metadata["family"],
                "infected_ip": metadata["infected_ip"],
                "infection_time": metadata["infection_time"],
                "infection_offset_seconds": metadata["infection_offset_seconds"],
                "infection_boundary_type": metadata["infection_boundary_type"],
                "pcap_timestamp_basis": metadata["pcap_timestamp_basis"],
                "infection_offset_basis": metadata["infection_offset_basis"],
                "source_url": metadata["source_url"],
            }
        )

    source_database_inventory = _database_inventory(database_path)
    source_support_audit = _validate_corrected_database(
        database_path, source_database_inventory
    )
    dependencies = {
        dist.metadata["Name"]: dist.version
        for dist in importlib.metadata.distributions()
        if dist.metadata.get("Name")
    }
    _snapshot_database(database_path, database_snapshot_path)
    snapshot_database_inventory = _database_inventory(database_snapshot_path)
    snapshot_support_audit = _validate_corrected_database(
        database_snapshot_path, snapshot_database_inventory
    )
    if source_support_audit != snapshot_support_audit:
        raise RuntimeError("Source and frozen snapshot support audits differ")
    payload = {
        "schema_version": 2,
        "run_id": args.run_id,
        "code": {
            "git_commit": _git("rev-parse", "HEAD"),
            "git_status_porcelain": git_status_porcelain,
            "dirty_development_override": bool(
                args.allow_dirty_development_snapshot
            ),
            "file_inventory": _code_inventory(),
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "physical_memory_bytes": _memory_bytes(),
        },
        "dependencies": dict(sorted(dependencies.items(), key=lambda item: item[0].lower())),
        "llm_requested_controls": {
            "openai_model": LLM_CONFIG.get("openai_model"),
            "openai_reasoning_effort": LLM_CONFIG.get("openai_reasoning_effort"),
            "openai_text_verbosity": LLM_CONFIG.get("openai_text_verbosity"),
            "anthropic_model": LLM_CONFIG.get("anthropic_model"),
            "anthropic_effort": LLM_CONFIG.get("anthropic_effort"),
            "anthropic_thinking": LLM_CONFIG.get(
                "anthropic_thinking", {"type": "adaptive"}
            ),
            "openrouter_model": LLM_CONFIG.get("openrouter_model"),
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
            "openrouter_free_smoke_model": LLM_CONFIG.get(
                "openrouter_free_smoke_model"
            ),
            "openrouter_free_max_planned_decisions": LLM_CONFIG.get(
                "openrouter_free_max_planned_decisions"
            ),
            "openai_min_completion_tokens": LLM_CONFIG.get(
                "openai_min_completion_tokens"
            ),
            "anthropic_min_completion_tokens": LLM_CONFIG.get(
                "anthropic_min_completion_tokens"
            ),
            "openrouter_min_completion_tokens": LLM_CONFIG.get(
                "openrouter_min_completion_tokens"
            ),
            "response_format": "strict_json_schema",
            "configured_legacy_temperature": LLM_CONFIG.get("temperature"),
            "openai_effective_temperature": None,
            "openai_sampling_parameters": "temperature_omitted",
            "anthropic_effective_temperature": None,
            "anthropic_sampling_parameters": "omitted",
            "openrouter_effective_temperature": None,
            "openrouter_sampling_parameters": "omitted",
            "requests_per_minute": LLM_CONFIG.get("requests_per_minute"),
            "openrouter_requests_per_minute": LLM_CONFIG.get(
                "openrouter_requests_per_minute"
            ),
            "explicit_retry_max": LLM_CONFIG.get("retry_max"),
            "provider_sdk_retries": 0,
            "api_path": args.openai_api_path,
            "api_replicates": int(args.api_replicates),
            "memory_family_mode": args.memory_family_mode,
        },
        "corpus": corpus,
        "database": {
            "source_path": str(database_path),
            "snapshot_path": str(database_snapshot_path),
            "snapshot_bytes": database_snapshot_path.stat().st_size,
            "snapshot_sha256": _sha256(database_snapshot_path),
            "snapshot_method": "sqlite3_backup_includes_committed_wal_rows",
            "datasets": snapshot_database_inventory,
            "support_audit": snapshot_support_audit,
            "support_audit_sha256": hashlib.sha256(
                json.dumps(
                    snapshot_support_audit,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
