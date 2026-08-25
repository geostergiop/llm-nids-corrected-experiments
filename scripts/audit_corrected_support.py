#!/usr/bin/env python3
"""Audit corrected MCFP proxy-label support and fail on unsuitable captures."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import uuid
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import DB_PATH
from src.session_support import audit_source_balanced_support


def _open_read_only(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _write_new_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite support audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(
        path.suffix + f".{uuid.uuid4().hex}.tmp"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    temporary.replace(path)


def _print_table(report: dict) -> None:
    minimum_packets = int(report["thresholds"]["minimum_packets"])
    print(
        "capture\tscenario\tnegative>=2\tpositive>=2\t"
        f"negative>={minimum_packets}\tpositive>={minimum_packets}\t"
        "pos-retention\timbalance\tnatural-eof-edge\tstatus"
    )
    for capture in report["captures"]:
        at_two = capture.get("eligible_support_at_2_packets", {})
        at_primary = capture.get(
            f"eligible_support_at_{minimum_packets}_packets", {}
        )
        ratio = capture.get("majority_to_minority_ratio")
        retention = capture.get("positive_eligibility_retention_from_2_packets")
        print(
            "\t".join(
                [
                    str(capture.get("pcap_stem")),
                    str(capture.get("scenario_metadata_name")),
                    str(at_two.get("0", "-")),
                    str(at_two.get("1", "-")),
                    str(at_primary.get("0", "-")),
                    str(at_primary.get("1", "-")),
                    "-" if retention is None else f"{100.0 * float(retention):.2f}%",
                    "-" if ratio is None else f"{float(ratio):.3f}",
                    str(
                        capture.get("natural_pcap_eof_edge_audit", {}).get(
                            "count", "-"
                        )
                    ),
                    str(capture.get("status")),
                ]
            )
        )
        for reason in capture.get("rejection_reasons", []):
            print(f"  REJECT {capture.get('pcap_stem')}: {reason}")
    for reason in report.get("rejection_reasons", []):
        print(f"  CORPUS REJECT: {reason}")
    print(f"support_audit_status={report['status']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", default=str(DB_PATH), help="Corrected SQLite database"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="New JSON output path (default: results/corrected_support_audit.json)",
    )
    parser.add_argument("--minimum-packets", type=int, default=None)
    parser.add_argument("--minimum-support-per-class", type=int, default=None)
    parser.add_argument("--maximum-imbalance-ratio", type=float, default=None)
    parser.add_argument("--minimum-positive-retention", type=float, default=None)
    parser.add_argument(
        "--allow-capped-database",
        action="store_true",
        help="Sensitivity audit only; primary audits require complete uncapped extraction",
    )
    parser.add_argument(
        "--candidate-screening",
        action="store_true",
        help=(
            "Audit every configured candidate PCAP and preserve measured pass/reject "
            "outcomes; capture rejection is expected and does not make screening fail"
        ),
    )
    args = parser.parse_args()

    database_path = Path(args.database).expanduser().resolve()
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else PROJECT_ROOT / "results" / "corrected_support_audit.json"
    )
    conn = _open_read_only(database_path)
    try:
        integrity = str(conn.execute("PRAGMA integrity_check").fetchone()[0])
        if integrity != "ok":
            raise RuntimeError(f"SQLite integrity_check failed: {integrity}")
        report = audit_source_balanced_support(
            conn,
            minimum_packets=args.minimum_packets,
            minimum_support_per_class=args.minimum_support_per_class,
            maximum_majority_to_minority_ratio=args.maximum_imbalance_ratio,
            minimum_positive_eligibility_retention=args.minimum_positive_retention,
            require_uncapped_complete_extraction=not args.allow_capped_database,
            candidate_screening=args.candidate_screening,
        )
    finally:
        conn.close()
    report["database_path"] = str(database_path)
    report["database_integrity_check"] = "ok"
    _write_new_json(output_path, report)
    _print_table(report)
    print(f"support_audit_json={output_path}")
    return 0 if report["status"] in {"pass", "complete_with_rejections"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
