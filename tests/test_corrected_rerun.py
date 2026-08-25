from __future__ import annotations

import sqlite3
import json
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import numpy as np

from configs.config import (
    LLM_CONFIG,
    MNT_ATTACK_FAMILIES,
    MNT_ATTACK_METADATA,
    MNT_PRIMARY_ATTACK_FAMILIES,
    MNT_PRIMARY_ATTACK_METADATA,
    SESSION_SPLIT_CONFIG,
)
from src.database import (
    get_db,
    init_db,
    insert_packets_batch,
    insert_session,
    register_dataset,
    update_dataset_extraction_metadata,
)
from src.feature_extraction import (
    HAS_SCAPY,
    _host_time_session_label,
    _extraction_config_hash,
    _mark_right_censored_sessions,
    _validate_pcap_timestamp_basis,
    _validated_cached_extraction,
    _verified_pcap_sha256,
    extract_from_pcap,
    sessionize_packet_records,
)
from src.session_experiments import (
    _append_call_journal,
    _call_decision_key,
    _counterbalanced_context_order,
    _build_llm_context_paired_differences,
    _build_llm_memory_context,
    _build_local_paired_differences,
    _estimate_llm_workload,
    _enforce_openrouter_free_workload,
    _load_llm_recovery_journal,
    _llm_recovery_signature,
    _refuse_existing_outputs,
    _difference_statistics,
    _summarise_local_rows,
    _summarise_llm_rows,
    _wire_attempt_key,
    run_llm_session_experiment,
    SessionLLMRunConfig,
)
from src.session_dataset import (
    SessionDatasetSpec,
    _database_extraction_provenance,
    _manifest_path,
    eligibility_for_spec,
    sample_session_ids,
)
from src.llm_experiments import (
    LLMClient,
    ProviderExecutionInterruption,
    _PROVIDER_LAST_HTTP_ATTEMPT,
)
from src.session_support import (
    _configured_identity_rejection_reasons,
    _natural_pcap_eof_edge,
    audit_source_balanced_support,
    require_source_balanced_support,
)
from src.session_prompts import build_system_prompt
from src.session_splits import (
    SOURCE_BALANCED_5FOLD,
    build_session_split_manifest,
    materialize_session_splits,
    load_session_manifest,
    save_session_manifest,
)
from scripts.capture_reproducibility_manifest import (
    _require_clean_worktree,
    _snapshot_database,
)
from scripts.analyze_tuple_common_support import (
    _analyse_rows as analyse_tuple_rows,
    _session_network_inventory,
)
from scripts.compare_paired_local_llm import main as paired_comparison_main
from scripts.validate_and_compare_llm_providers import (
    _canonical_sha256,
    _replicate_consistency,
    _resolve_provider_artifact,
    _validate_journal,
    _validate_provider,
)


EXPECTED_ALL_MAP = {
    "2017-12-18_win2": "CCleanerTrojan",
    "2018-03-27_win23": "TrojanDownloader",
    "2018-04-03_win6": "Ramnit",
    "2018-04-03_win10": "Access_5.8.88.175",
    "2018-04-03_win11": "Cobalt",
    "2018-04-03_win12": "Dridex",
    "2018-04-04_win16": "BitCoinMiner",
    "2021-11-29_win5": "Hancitor",
}
EXPECTED_CURRENT_PRIMARY_MAP = {
    "2017-12-18_win2": "CCleanerTrojan",
    "2018-04-03_win10": "Access_5.8.88.175",
    "2018-04-03_win11": "Cobalt",
    "2018-04-03_win12": "Dridex",
    "2021-11-29_win5": "Hancitor",
}
SYNTHETIC_FIVE_CAPTURE_NAMES = ["ScenarioA", "ScenarioB", "ScenarioC", "ScenarioD", "ScenarioE"]


def _packet(timestamp: float, *, src: str = "192.168.1.134", dst: str = "8.8.8.8") -> dict:
    return {
        "base_key": (src, dst, 40000, 443, "tcp"),
        "src_ip": src,
        "dst_ip": dst,
        "src_port": 40000,
        "dst_port": 443,
        "proto": "tcp",
        "packet_size": 100,
        "payload_size": 20,
        "timestamp": timestamp,
        "is_encrypted": 1,
        "tcp_flags": 0,
    }


class CorrectedCorpusTests(unittest.TestCase):
    def test_cache_validation_distinguishes_retained_from_inserted_packets(self):
        with tempfile.TemporaryDirectory() as directory:
            conn = init_db(Path(directory) / "cache.db")
            dataset_id = register_dataset(
                conn,
                "cache-test",
                "Scenario",
                "mixed_mcfp_capture",
                source_domain="mcfp",
                capture_role="host_time_policy_labeled",
            )
            session_id = insert_session(
                conn,
                dataset_id,
                "192.168.1.2",
                "8.8.8.8",
                40000,
                443,
                "tcp",
                1,
                source_domain="mcfp",
                label_policy="mcfp_infected_host_and_time_boundary_v2",
            )
            insert_packets_batch(
                conn,
                [
                    (session_id, 0, 100, 20, 0.2, 0.0, 0.0, 1.0, "outgoing", 1),
                    (session_id, 1, 110, 30, 0.3, 1.1, 1.0, 2.0, "incoming", 1),
                ],
            )
            update_dataset_extraction_metadata(
                conn,
                dataset_id,
                pcap_sha256="a" * 64,
                extraction_config_hash="b" * 64,
                raw_frame_count=3,
                eligible_packet_count=3,
                retained_packet_count=3,
                extracted_session_count=1,
                inserted_packet_count=2,
                packet_cap=None,
                cap_reached=False,
                pcap_start_timestamp=0.0,
                cutoff_timestamp=2.0,
            )
            conn.commit()
            self.assertTrue(
                _validated_cached_extraction(
                    conn,
                    dataset_id,
                    expected_label_policy="mcfp_infected_host_and_time_boundary_v2",
                    expected_packet_cap=None,
                    expected_pcap_sha256="a" * 64,
                    expected_extraction_config_hash="b" * 64,
                )
            )
            conn.execute("DELETE FROM packets WHERE id=(SELECT MIN(id) FROM packets)")
            conn.commit()
            with self.assertRaisesRegex(RuntimeError, "stored/actual_inserted_packets"):
                _validated_cached_extraction(
                    conn,
                    dataset_id,
                    expected_label_policy="mcfp_infected_host_and_time_boundary_v2",
                    expected_packet_cap=None,
                    expected_pcap_sha256="a" * 64,
                    expected_extraction_config_hash="b" * 64,
                )
            conn.close()

    def test_pinned_pcap_hash_is_checked_even_before_cache_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            pcap = Path(directory) / "capture.pcap"
            pcap.write_bytes(b"first")
            expected = _verified_pcap_sha256(pcap, "")
            self.assertEqual(_verified_pcap_sha256(pcap, expected), expected)
            pcap.write_bytes(b"replacement")
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                _verified_pcap_sha256(pcap, expected)

    def test_extraction_hash_ignores_only_administrative_selection_fields(self):
        metadata = dict(MNT_ATTACK_METADATA["2018-04-03_win11"])
        baseline = _extraction_config_hash(
            pcap_sha256=metadata["pcap_sha256"],
            max_packets=None,
            source_domain="mcfp",
            label_metadata=metadata,
        )
        administrative_change = dict(metadata)
        administrative_change["included_in_primary"] = not bool(
            metadata["included_in_primary"]
        )
        administrative_change["primary_exclusion_reason"] = "selection note changed"
        self.assertEqual(
            baseline,
            _extraction_config_hash(
                pcap_sha256=metadata["pcap_sha256"],
                max_packets=None,
                source_domain="mcfp",
                label_metadata=administrative_change,
            ),
        )
        semantic_change = dict(metadata)
        semantic_change["infection_offset_seconds"] = (
            float(metadata["infection_offset_seconds"]) + 1.0
        )
        self.assertNotEqual(
            baseline,
            _extraction_config_hash(
                pcap_sha256=metadata["pcap_sha256"],
                max_packets=None,
                source_domain="mcfp",
                label_metadata=semantic_change,
            ),
        )

    def test_official_capture_mapping_and_metadata_are_consistent(self):
        self.assertEqual(MNT_ATTACK_FAMILIES, EXPECTED_ALL_MAP)
        self.assertEqual(
            {stem: meta["family"] for stem, meta in MNT_ATTACK_METADATA.items()},
            EXPECTED_ALL_MAP,
        )
        self.assertEqual(MNT_PRIMARY_ATTACK_FAMILIES, EXPECTED_CURRENT_PRIMARY_MAP)
        self.assertEqual(
            set(MNT_PRIMARY_ATTACK_METADATA), set(EXPECTED_CURRENT_PRIMARY_MAP)
        )
        for metadata in MNT_ATTACK_METADATA.values():
            self.assertEqual(len(metadata["pcap_sha256"]), 64)
            self.assertIn("mcfp.felk.cvut.cz", metadata["source_url"])
            self.assertGreaterEqual(float(metadata["infection_offset_seconds"]), 0.0)
            self.assertLess(float(metadata["infection_offset_seconds"]), 1000.0)
            self.assertIn(
                metadata["infection_boundary_type"],
                {"infection_start", "last_preinfection_packet"},
            )
            self.assertEqual(metadata["pcap_timestamp_basis"], "pcap_relative_seconds")

    def test_host_time_policy_labels_and_excludes_boundary_crossing(self):
        metadata = MNT_ATTACK_METADATA["2018-03-27_win23"]
        infection = float(metadata["infection_offset_seconds"])
        pre = {"packets": [_packet(infection - 2), _packet(infection - 1)]}
        crossing = {"packets": [_packet(infection - 1), _packet(infection + 1)]}
        post = {"packets": [_packet(infection + 1), _packet(infection + 2)]}
        background = {
            "packets": [
                _packet(infection + 1, src="10.0.0.1", dst="10.0.0.2"),
                _packet(infection + 2, src="10.0.0.1", dst="10.0.0.2"),
            ]
        }
        self.assertEqual(_host_time_session_label(pre, metadata)["is_malicious"], 0)
        self.assertEqual(
            _host_time_session_label(crossing, metadata)["label_is_eligible"], 0
        )
        self.assertEqual(_host_time_session_label(post, metadata)["is_malicious"], 1)
        self.assertEqual(_host_time_session_label(background, metadata)["is_malicious"], 0)

    def test_infection_boundary_equality_semantics_are_explicit(self):
        start_metadata = MNT_ATTACK_METADATA["2018-03-27_win23"]
        start = float(start_metadata["infection_offset_seconds"])
        starts_at_infection = {
            "packets": [_packet(start), _packet(start + 0.1)]
        }
        ends_at_infection = {
            "packets": [_packet(start - 0.1), _packet(start)]
        }
        self.assertEqual(
            _host_time_session_label(starts_at_infection, start_metadata)[
                "is_malicious"
            ],
            1,
        )
        self.assertEqual(
            _host_time_session_label(ends_at_infection, start_metadata)[
                "label_is_eligible"
            ],
            0,
        )

        last_pre_metadata = MNT_ATTACK_METADATA["2018-04-03_win10"]
        last_pre = float(last_pre_metadata["infection_offset_seconds"])
        infected_ip = str(last_pre_metadata["infected_ip"])
        ends_at_last_pre = {
            "packets": [
                _packet(last_pre - 0.1, src=infected_ip),
                _packet(last_pre, src=infected_ip),
            ]
        }
        crosses_after_last_pre = {
            "packets": [
                _packet(last_pre, src=infected_ip),
                _packet(last_pre + 0.1, src=infected_ip),
            ]
        }
        starts_after_last_pre = {
            "packets": [
                _packet(last_pre + 0.1, src=infected_ip),
                _packet(last_pre + 0.2, src=infected_ip),
            ]
        }
        self.assertEqual(
            _host_time_session_label(ends_at_last_pre, last_pre_metadata)[
                "is_malicious"
            ],
            0,
        )
        self.assertEqual(
            _host_time_session_label(crosses_after_last_pre, last_pre_metadata)[
                "label_is_eligible"
            ],
            0,
        )
        self.assertEqual(
            _host_time_session_label(starts_after_last_pre, last_pre_metadata)[
                "is_malicious"
            ],
            1,
        )

    def test_relative_timestamp_basis_rejects_absolute_replacement(self):
        metadata = MNT_ATTACK_METADATA["2018-03-27_win23"]
        _validate_pcap_timestamp_basis(0.000013, metadata)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            _validate_pcap_timestamp_basis(1_700_000_000.0, metadata)

    def test_only_a_real_post_cap_continuation_is_censored(self):
        prefix = [_packet(1.0), _packet(2.0)]
        sessions = sessionize_packet_records(prefix)
        self.assertEqual(_mark_right_censored_sessions(sessions, {}), 0)
        self.assertEqual(
            _mark_right_censored_sessions(
                sessions, {prefix[0]["base_key"]: _packet(3.0)}
            ),
            1,
        )
        self.assertTrue(sessions[0]["is_right_censored"])

    def test_syn_retransmissions_do_not_rotate_until_connection_activity(self):
        base = _packet(0.0)
        base["tcp_flags"] = 0x02
        retransmissions = []
        for timestamp in (0.0, 0.2, 0.5):
            packet = dict(base)
            packet["timestamp"] = timestamp
            retransmissions.append(packet)
        syn_ack = dict(base)
        syn_ack.update(
            {
                "timestamp": 0.7,
                "src_ip": base["dst_ip"],
                "dst_ip": base["src_ip"],
                "src_port": base["dst_port"],
                "dst_port": base["src_port"],
                "tcp_flags": 0x12,
            }
        )
        ack = dict(base)
        ack.update({"timestamp": 0.8, "tcp_flags": 0x10})
        reused_syn = dict(base)
        reused_syn.update({"timestamp": 1.0, "tcp_flags": 0x02})

        sessions = sessionize_packet_records(
            [*retransmissions, syn_ack, ack, reused_syn]
        )
        self.assertEqual(len(sessions), 2)
        self.assertEqual(len(sessions[0]["packets"]), 5)
        self.assertEqual(len(sessions[1]["packets"]), 1)

    def test_database_migrates_legacy_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.db"
            conn = sqlite3.connect(path)
            conn.executescript(
                """
                CREATE TABLE datasets (
                    id INTEGER PRIMARY KEY, name TEXT UNIQUE, source_url TEXT,
                    malware_family TEXT, malware_type TEXT
                );
                CREATE TABLE sessions (
                    id INTEGER PRIMARY KEY, dataset_id INTEGER,
                    src_ip TEXT, dst_ip TEXT, src_port INTEGER, dst_port INTEGER,
                    protocol TEXT, is_malicious INTEGER NOT NULL DEFAULT 0,
                    label TEXT, malware_family TEXT, is_encrypted INTEGER DEFAULT 0
                );
                """
            )
            conn.close()
            migrated = get_db(path)
            dataset_columns = {
                row[1] for row in migrated.execute("PRAGMA table_info(datasets)")
            }
            session_columns = {
                row[1] for row in migrated.execute("PRAGMA table_info(sessions)")
            }
            migrated.close()
            self.assertIn("pcap_sha256", dataset_columns)
            self.assertIn("pcap_start_timestamp", dataset_columns)
            self.assertIn("extraction_config_hash", dataset_columns)
            self.assertIn("extracted_session_count", dataset_columns)
            self.assertIn("label_is_eligible", session_columns)
            self.assertIn("is_right_censored", session_columns)

    @unittest.skipUnless(HAS_SCAPY, "Scapy is required for PCAP integration")
    def test_capped_extraction_records_exact_continuation_and_provenance(self):
        from scapy.all import IP, TCP, Raw, wrpcap

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pcap = root / "tiny.pcap"
            packets = []
            for index in range(4):
                packet = (
                    IP(src="192.168.1.10", dst="8.8.8.8")
                    / TCP(sport=40000, dport=443, flags="A")
                    / Raw(load=b"x")
                )
                packet.time = float(index)
                packets.append(packet)
            wrpcap(str(pcap), packets)
            conn = init_db(root / "tiny.db")
            dataset_id = register_dataset(
                conn,
                "tiny",
                "Synthetic",
                "test",
                source_domain="mcfp",
                capture_role="test",
            )
            stats = extract_from_pcap(
                pcap,
                conn,
                dataset_id,
                is_malicious=1,
                malware_family="Synthetic",
                max_packets=2,
                source_domain="mcfp",
                label_metadata={
                    "family": "Synthetic",
                    "infected_ip": "192.168.1.10",
                    "infection_time": "1970-01-01T00:00:00+00:00",
                    "infection_offset_seconds": 0.0,
                    "infection_boundary_type": "infection_start",
                    "pcap_timestamp_basis": "pcap_relative_seconds",
                },
            )
            row = conn.execute(
                "SELECT is_malicious, is_right_censored, label_policy FROM sessions"
            ).fetchone()
            dataset = conn.execute(
                "SELECT cap_reached, retained_packet_count, eligible_packet_count, "
                "extraction_config_hash "
                "FROM datasets WHERE id=?",
                (dataset_id,),
            ).fetchone()
            conn.close()
            self.assertEqual(stats["right_censored_sessions"], 1)
            self.assertEqual(tuple(row), (1, 1, "mcfp_infected_host_and_time_boundary_v2"))
            self.assertEqual(tuple(dataset[:3]), (1, 2, 4))
            self.assertEqual(len(dataset[3]), 64)

    @staticmethod
    def _support_audit_database(path: Path, supports: list[tuple[int, int]]):
        conn = init_db(path)
        metadata = {}
        attack_dir = path.parent / "attack"
        attack_dir.mkdir(parents=True, exist_ok=True)
        for capture_index, (negative_support, positive_support) in enumerate(
            supports, start=1
        ):
            stem = f"synthetic-{capture_index}"
            family = f"Scenario{capture_index}"
            pcap_path = attack_dir / f"{stem}.pcap"
            pcap_path.write_bytes(f"synthetic-pcap-{capture_index}".encode("ascii"))
            digest = hashlib.sha256(pcap_path.read_bytes()).hexdigest()
            source_url = f"https://example.invalid/{capture_index}/"
            metadata[stem] = {
                "scenario_id": f"scenario-{capture_index}",
                "family": family,
                "infected_ip": f"192.0.2.{capture_index}",
                "infection_offset_seconds": 1.0,
                "infection_boundary_type": "infection_start",
                "source_url": source_url,
                "pcap_sha256": digest,
                "included_in_primary": True,
            }
            dataset_id = register_dataset(
                conn,
                f"mnt-attack-{stem}",
                family,
                "mixed_mcfp_capture",
                source_url,
                source_domain="mcfp",
                capture_role="host_time_policy_labeled",
            )
            session_count = 0
            packet_count = 0
            for label, count in ((0, negative_support), (1, positive_support)):
                for row_index in range(count):
                    src_ip = (
                        f"192.0.2.{capture_index}"
                        if label
                        else f"203.0.113.{capture_index}"
                    )
                    first_packet_ts = 2.0 if label else 0.0
                    last_packet_ts = first_packet_ts + 0.5
                    session_id = insert_session(
                        conn,
                        dataset_id,
                        src_ip,
                        "198.51.100.1",
                        40000 + row_index,
                        443,
                        "tcp",
                        label,
                        label=(
                            "policy-positive-infected-host-postinfection"
                            if label
                            else "policy-negative-noninfected-host"
                        ),
                        malware_family=family if label else "",
                        source_domain="mcfp",
                        label_source="documented_host_time_policy",
                        label_policy="mcfp_infected_host_and_time_boundary_v2",
                        label_status="included",
                        label_is_eligible=1,
                        first_packet_ts=first_packet_ts,
                        last_packet_ts=last_packet_ts,
                    )
                    insert_packets_batch(
                        conn,
                        [
                            (
                                session_id,
                                packet_index,
                                100,
                                20,
                                0.2,
                                1.0,
                                0.1,
                                first_packet_ts + 0.1 * packet_index,
                                "outgoing",
                                label,
                            )
                            for packet_index in range(6)
                        ],
                    )
                    session_count += 1
                    packet_count += 6
            update_dataset_extraction_metadata(
                conn,
                dataset_id,
                pcap_sha256=digest,
                extraction_config_hash=_extraction_config_hash(
                    pcap_sha256=digest,
                    max_packets=None,
                    source_domain="mcfp",
                    label_metadata=metadata[stem],
                ),
                raw_frame_count=packet_count,
                eligible_packet_count=packet_count,
                retained_packet_count=packet_count,
                extracted_session_count=session_count,
                inserted_packet_count=packet_count,
                packet_cap=None,
                cap_reached=False,
                pcap_start_timestamp=0.0,
                cutoff_timestamp=float(packet_count),
            )
        conn.commit()
        return conn, metadata, attack_dir

    def test_support_audit_accepts_only_well_supported_primary_captures(self):
        with tempfile.TemporaryDirectory() as directory:
            conn, metadata, attack_dir = self._support_audit_database(
                Path(directory) / "support-pass.db", [(4, 4), (4, 4)]
            )
            try:
                with patch("src.session_support.MNT_PRIMARY_ATTACK_METADATA", metadata), patch(
                    "src.session_support.MNT_ATTACK_DIR", attack_dir
                ):
                    with patch.dict(
                        SESSION_SPLIT_CONFIG,
                        {"source_balanced_required_primary_capture_count": 2},
                    ):
                        report = audit_source_balanced_support(
                            conn,
                            minimum_support_per_class=2,
                            maximum_majority_to_minority_ratio=3.0,
                            minimum_positive_eligibility_retention=0.5,
                        )
                self.assertEqual(report["status"], "pass")
                self.assertTrue(
                    all(row["status"] == "pass" for row in report["captures"])
                )
            finally:
                conn.close()

    def test_support_audit_recomputes_and_rejects_corrupted_proxy_label(self):
        with tempfile.TemporaryDirectory() as directory:
            conn, metadata, attack_dir = self._support_audit_database(
                Path(directory) / "support-corrupt.db", [(4, 4), (4, 4)]
            )
            try:
                session_id = int(
                    conn.execute("SELECT MIN(id) FROM sessions").fetchone()[0]
                )
                conn.execute(
                    "UPDATE sessions SET is_malicious=1, malware_family='wrong' "
                    "WHERE id=?",
                    (session_id,),
                )
                conn.commit()
                with patch(
                    "src.session_support.MNT_PRIMARY_ATTACK_METADATA", metadata
                ), patch("src.session_support.MNT_ATTACK_DIR", attack_dir), patch.dict(
                    SESSION_SPLIT_CONFIG,
                    {"source_balanced_required_primary_capture_count": 2},
                ):
                    report = audit_source_balanced_support(
                        conn,
                        minimum_support_per_class=2,
                        maximum_majority_to_minority_ratio=3.0,
                        minimum_positive_eligibility_retention=0.5,
                    )
                self.assertEqual(report["status"], "reject")
                violations = report["captures"][0][
                    "host_time_label_invariant_violations"
                ]
                self.assertEqual(violations["recomputed_is_malicious_mismatch"], 1)
                self.assertEqual(violations["recomputed_malware_family_mismatch"], 1)
                self.assertEqual(violations["packet_session_label_mismatch"], 1)
            finally:
                conn.close()

    def test_support_audit_rejects_sparse_or_imbalanced_capture_before_models(self):
        with tempfile.TemporaryDirectory() as directory:
            conn, metadata, attack_dir = self._support_audit_database(
                Path(directory) / "support-reject.db", [(4, 4), (8, 1)]
            )
            try:
                with patch("src.session_support.MNT_PRIMARY_ATTACK_METADATA", metadata), patch(
                    "src.session_support.MNT_ATTACK_DIR", attack_dir
                ):
                    with patch.dict(
                        SESSION_SPLIT_CONFIG,
                        {"source_balanced_required_primary_capture_count": 2},
                    ):
                        report = audit_source_balanced_support(
                            conn,
                            minimum_support_per_class=2,
                            maximum_majority_to_minority_ratio=3.0,
                            minimum_positive_eligibility_retention=0.5,
                        )
                self.assertEqual(report["status"], "reject")
                rejected = [
                    row for row in report["captures"] if row["status"] == "reject"
                ]
                self.assertEqual([row["pcap_stem"] for row in rejected], ["synthetic-2"])
                reasons = " ".join(rejected[0]["rejection_reasons"])
                self.assertIn("support_1_at_6=1<minimum_2", reasons)
                self.assertIn("majority_to_minority_ratio=8>maximum_3", reasons)
            finally:
                conn.close()

    def test_candidate_screening_records_measured_pass_and_reject_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            conn, metadata, attack_dir = self._support_audit_database(
                Path(directory) / "candidate-screen.db", [(4, 4), (8, 1)]
            )
            try:
                with patch(
                    "src.session_support.MNT_ATTACK_METADATA", metadata
                ), patch("src.session_support.MNT_ATTACK_DIR", attack_dir):
                    report = audit_source_balanced_support(
                        conn,
                        candidate_screening=True,
                        minimum_support_per_class=2,
                        maximum_majority_to_minority_ratio=3.0,
                        minimum_positive_eligibility_retention=0.5,
                    )
                self.assertEqual(report["status"], "complete_with_rejections")
                self.assertEqual(report["screened_pass_count"], 1)
                self.assertEqual(report["screened_reject_count"], 1)
                self.assertEqual(
                    report["screened_rejected_capture_scenarios"], ["synthetic-2"]
                )
                self.assertEqual(
                    len(report["shortcut_baseline_audit"]["folds"]), 2
                )
                self.assertIn(
                    "multicast_or_broadcast",
                    report["shortcut_baseline_audit"]["features"],
                )
                self.assertIn(
                    "protocol_counts_by_label",
                    report["captures"][0]["shortcut_inventory"],
                )
                self.assertEqual(report["schema_version"], 4)
                self.assertEqual(
                    report["captures"][0]["shortcut_inventory_scope"],
                    "post_overlap_exclusion_modeling_rows",
                )
                self.assertIn(
                    "pre_overlap_shortcut_inventory", report["captures"][0]
                )
                self.assertIn(
                    "modeling_exclusion",
                    report["cross_capture_content_overlap_audit"],
                )
            finally:
                conn.close()

    def test_candidate_screening_structurally_rejects_missing_configured_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            conn, metadata, attack_dir = self._support_audit_database(
                Path(directory) / "candidate-missing.db", [(4, 4), (4, 4)]
            )
            missing_metadata = dict(metadata)
            missing_metadata["synthetic-missing"] = {
                **metadata["synthetic-1"],
                "scenario_id": "scenario-missing",
                "family": "ScenarioMissing",
                "pcap_sha256": "f" * 64,
                "source_url": "https://example.invalid/missing/",
                "included_in_primary": False,
            }
            try:
                with patch(
                    "src.session_support.MNT_ATTACK_METADATA", missing_metadata
                ), patch("src.session_support.MNT_ATTACK_DIR", attack_dir):
                    report = audit_source_balanced_support(
                        conn,
                        candidate_screening=True,
                        minimum_support_per_class=2,
                        maximum_majority_to_minority_ratio=3.0,
                        minimum_positive_eligibility_retention=0.5,
                    )
                self.assertEqual(report["status"], "reject")
                self.assertIn(
                    "missing_configured_datasets=['mnt-attack-synthetic-missing']",
                    report["rejection_reasons"],
                )
                missing = next(
                    row
                    for row in report["captures"]
                    if row["pcap_stem"] == "synthetic-missing"
                )
                self.assertEqual(missing["status"], "reject")
                self.assertEqual(
                    missing["cross_capture_overlap_modeling_exclusion"]["status"],
                    "not_computable_for_missing_capture",
                )
            finally:
                conn.close()

    def test_session_sampling_excludes_audited_cross_capture_replays(self):
        with tempfile.TemporaryDirectory() as directory:
            conn, _metadata, _attack_dir = self._support_audit_database(
                Path(directory) / "sampling-exclusion.db", [(4, 4), (4, 4)]
            )
            try:
                excluded = int(
                    conn.execute("SELECT MIN(id) FROM sessions").fetchone()[0]
                )
                selected = sample_session_ids(
                    conn,
                    sample_size=16,
                    min_packets=6,
                    evaluation_mode="balanced",
                    source_domain="mcfp",
                    family_stratified=False,
                    exclude_session_ids={excluded},
                )
                self.assertNotIn(excluded, selected)
            finally:
                conn.close()

    def test_capped_sensitivity_is_explicit_and_bound_into_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            conn, metadata, attack_dir = self._support_audit_database(
                Path(directory) / "capped.db", [(4, 4), (4, 4)]
            )
            try:
                for stem, item in metadata.items():
                    extraction_hash = _extraction_config_hash(
                        pcap_sha256=str(item["pcap_sha256"]),
                        max_packets=500_000,
                        source_domain="mcfp",
                        label_metadata=item,
                    )
                    conn.execute(
                        "UPDATE datasets SET packet_cap=500000, "
                        "extraction_config_hash=? WHERE name=?",
                        (extraction_hash, f"mnt-attack-{stem}"),
                    )
                conn.commit()
                capped_spec = SessionDatasetSpec(
                    sample_unit="session_sequence",
                    feature_set="minimal",
                    group_by="capture",
                    sample_size=8,
                    evaluation_mode="balanced",
                    split_mode=SOURCE_BALANCED_5FOLD,
                    allow_capped_sensitivity=True,
                )
                primary_spec = SessionDatasetSpec(
                    sample_unit="session_sequence",
                    feature_set="minimal",
                    group_by="capture",
                    sample_size=8,
                    evaluation_mode="balanced",
                    split_mode=SOURCE_BALANCED_5FOLD,
                )
                patches = (
                    patch(
                        "src.session_dataset.MNT_PRIMARY_ATTACK_METADATA", metadata
                    ),
                    patch(
                        "src.session_support.MNT_PRIMARY_ATTACK_METADATA", metadata
                    ),
                    patch("src.session_support.MNT_ATTACK_DIR", attack_dir),
                    patch.dict(
                        SESSION_SPLIT_CONFIG,
                        {
                            "source_balanced_required_primary_capture_count": 2,
                            "source_balanced_minimum_support_per_class": 2,
                        },
                    ),
                )
                with patches[0], patches[1], patches[2], patches[3]:
                    capped = _database_extraction_provenance(conn, capped_spec)
                    with self.assertRaisesRegex(
                        RuntimeError, "primary_extraction_is_capped"
                    ):
                        _database_extraction_provenance(conn, primary_spec)
                self.assertFalse(
                    capped["support_audit"]["thresholds"]
                    ["require_uncapped_complete_extraction"]
                )
                self.assertEqual(len(capped["fingerprint"]), 64)
            finally:
                conn.close()

    def test_support_gate_reports_corpus_level_capture_count_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            conn, metadata, attack_dir = self._support_audit_database(
                Path(directory) / "support-count.db", [(4, 4), (4, 4)]
            )
            try:
                with patch("src.session_support.MNT_PRIMARY_ATTACK_METADATA", metadata), patch(
                    "src.session_support.MNT_ATTACK_DIR", attack_dir
                ):
                    with patch.dict(
                        SESSION_SPLIT_CONFIG,
                        {"source_balanced_required_primary_capture_count": 3},
                    ):
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "configured_primary_capture_count=2!=required_3",
                        ):
                            require_source_balanced_support(
                                conn,
                                minimum_support_per_class=2,
                                maximum_majority_to_minority_ratio=3.0,
                                minimum_positive_eligibility_retention=0.5,
                            )
            finally:
                conn.close()


class CorrectedProtocolTests(unittest.TestCase):
    def test_context_blocks_are_counterbalanced_by_api_replicate(self):
        configured = ["blind", "memory"]
        self.assertEqual(_counterbalanced_context_order(configured, 0), configured)
        self.assertEqual(
            _counterbalanced_context_order(configured, 1), ["memory", "blind"]
        )
        self.assertEqual(_counterbalanced_context_order(configured, 2), configured)

    def test_existing_local_run_artifact_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "local.json"
            output.write_text("prior", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "new --session-run-id"):
                _refuse_existing_outputs([output], run_kind="local")
            self.assertEqual(output.read_text(encoding="utf-8"), "prior")

    def test_cross_feature_pairing_uses_partition_identity_not_manifest_identity(self):
        base = {
            "record_type": "repeat",
            "algorithm": "RF",
            "sample_unit": "session_sequence",
            "window_seconds": None,
            "evaluation_mode": "balanced",
            "split_mode": SOURCE_BALANCED_5FOLD,
            "fold_index": 0,
            "partition_identity_hash": "same-partition",
            "cohort_content_hash": "same-cohort",
            "database_extraction_fingerprint": "same-extraction",
            "accuracy": 0.8,
            "f1_1": 0.8,
            "recall_1": 0.8,
            "precision_1": 0.8,
            "pr_auc": 0.8,
            "roc_auc": 0.8,
        }
        minimal = {
            **base,
            "feature_set": "minimal",
            "manifest_hash": "minimal-manifest",
            "model_input_content_hash": "minimal-input",
        }
        combined = {
            **base,
            "feature_set": "combined",
            "manifest_hash": "combined-manifest",
            "model_input_content_hash": "combined-input",
            "accuracy": 0.9,
        }
        output = _build_local_paired_differences([minimal, combined])
        comparison = [
            row
            for row in output
            if row.get("comparison_type") == "feature_set"
            and row.get("candidate") == "combined"
            and row.get("reference") == "minimal"
        ]
        self.assertEqual(len(comparison), 1)
        self.assertAlmostEqual(comparison[0]["delta_accuracy"]["mean"], 0.1)
        self.assertNotIn("ci95_low", comparison[0]["delta_accuracy"])
        self.assertEqual(
            comparison[0]["delta_accuracy"]["inference_status"],
            "not_estimated_correlated_or_fixed_pairs",
        )

    def test_corrected_fold_summaries_are_descriptive_not_inferential(self):
        rows = [
            {
                "record_type": "repeat",
                "algorithm": "RF",
                "repeat_index": fold,
                "fold_index": fold,
                "accuracy": 0.70 + fold / 100.0,
                "tn": 8,
                "fp": 2,
                "fn": 3,
                "tp": 7,
            }
            for fold in range(5)
        ]
        summary = _summarise_local_rows(rows, expected_repeats=5)
        self.assertIsNotNone(summary)
        self.assertNotIn("accuracy_ci95_low", summary)
        self.assertNotIn("accuracy_ci95_high", summary)
        self.assertEqual(
            summary["inference_status"],
            "not_estimated_five_fixed_held_out_captures",
        )
        delta = _difference_statistics([0.1, -0.1, 0.0])
        self.assertNotIn("ci95_low", delta)
        self.assertTrue(delta["descriptive_statistics_only"])

    def test_tuple_balanced_sensitivity_limits_repeated_tuple_dominance(self):
        rows = []
        for index in range(4):
            positive = index < 3
            rows.append(
                {
                    "algorithm": "RF",
                    "requested_provider": "openai",
                    "requested_model": "gpt-5.6-sol",
                    "llm_experiment": "primary",
                    "llm_context_mode": "memory",
                    "api_replicate_index": 0,
                    "fold_index": 0,
                    "session_id": index + 1,
                    "dataset_id": 1,
                    "feature_set": "minimal",
                    "sample_unit": "session_sequence",
                    "window_seconds": None,
                    "evaluation_mode": "balanced",
                    "split_mode": SOURCE_BALANCED_5FOLD,
                    "ground_truth": int(positive),
                    "local_prediction": int(positive),
                    "llm_prediction_for_scoring": 0,
                    "network_tuple_sha256": "repeated" if positive else "negative",
                    "network_sequence_sha256": (
                        "same-sequence" if positive else "negative-sequence"
                    ),
                    "protocol": "tcp",
                    "src_port": 49152,
                    "dst_port": 137,
                    "mercury_service_port": 137,
                    "session_is_encrypted": 0,
                    "natural_pcap_eof_edge": False,
                }
            )
        analysis = analyse_tuple_rows(rows)
        fold = analysis["per_fold_primary"][0]
        self.assertEqual(fold["n_tuple_label_clusters_in_scope"], 2)
        self.assertAlmostEqual(
            fold["row_weighted"]["llm"]["accuracy"], 0.25
        )
        self.assertAlmostEqual(
            fold["global_tuple_label_cluster_equal_weight"]["llm"]["accuracy"], 0.5
        )
        self.assertAlmostEqual(
            fold["global_sequence_only_label_cluster_equal_weight"]["llm"][
                "accuracy"
            ],
            0.5,
        )
        self.assertEqual(
            fold["common_support"]["protocol"]["n_rows"], 4
        )

        wrong_scope = [dict(row) for row in rows]
        wrong_scope[0]["feature_set"] = "combined"
        with self.assertRaisesRegex(RuntimeError, "paper_primary representation"):
            analyse_tuple_rows(wrong_scope)

    def test_tuple_sensitivity_applies_global_cluster_counts_to_each_fold(self):
        rows = []
        specs = [
            (0, "shared", 1, 0),
            (0, "fold0-negative", 0, 0),
            (1, "shared", 1, 1),
            (1, "shared", 1, 1),
            (1, "fold1-negative", 0, 0),
        ]
        for index, (fold, cluster, truth, prediction) in enumerate(specs):
            rows.append(
                {
                    "algorithm": "RF",
                    "requested_provider": "openai",
                    "requested_model": "gpt-5.6-sol",
                    "llm_experiment": "primary",
                    "llm_context_mode": "memory",
                    "api_replicate_index": 0,
                    "fold_index": fold,
                    "session_id": index + 1,
                    "dataset_id": fold + 1,
                    "feature_set": "minimal",
                    "sample_unit": "session_sequence",
                    "window_seconds": None,
                    "evaluation_mode": "balanced",
                    "split_mode": SOURCE_BALANCED_5FOLD,
                    "ground_truth": truth,
                    "local_prediction": truth,
                    "llm_prediction_for_scoring": prediction,
                    "network_tuple_sha256": cluster,
                    "network_sequence_sha256": cluster + "-sequence",
                    "protocol": "tcp",
                    "src_port": 49152,
                    "dst_port": 443,
                    "mercury_service_port": 443,
                    "session_is_encrypted": 1,
                    "natural_pcap_eof_edge": False,
                }
            )
        analysis = analyse_tuple_rows(rows)
        fold_zero = next(
            row for row in analysis["per_fold_primary"] if row["fold_index"] == 0
        )
        self.assertAlmostEqual(
            fold_zero["global_tuple_label_cluster_equal_weight"]["llm"]["accuracy"],
            0.75,
        )

    def test_sequence_only_weighting_collapses_rotating_tuple_identifiers(self):
        rows = []
        for index in range(4):
            positive = index < 3
            rows.append(
                {
                    "algorithm": "RF",
                    "requested_provider": "openai",
                    "requested_model": "gpt-5.6-sol",
                    "llm_experiment": "primary",
                    "llm_context_mode": "memory",
                    "api_replicate_index": 0,
                    "fold_index": 0,
                    "session_id": index + 1,
                    "dataset_id": 1,
                    "feature_set": "minimal",
                    "sample_unit": "session_sequence",
                    "window_seconds": None,
                    "evaluation_mode": "balanced",
                    "split_mode": SOURCE_BALANCED_5FOLD,
                    "ground_truth": int(positive),
                    "local_prediction": int(positive),
                    "llm_prediction_for_scoring": 0,
                    "network_tuple_sha256": f"rotating-tuple-{index}",
                    "network_sequence_sha256": (
                        "shared-positive-sequence"
                        if positive
                        else "negative-sequence"
                    ),
                    "protocol": "tcp",
                    "src_port": 49152,
                    "dst_port": 443,
                    "mercury_service_port": 443,
                    "session_is_encrypted": 1,
                    "natural_pcap_eof_edge": False,
                }
            )
        fold = analyse_tuple_rows(rows)["per_fold_primary"][0]
        self.assertAlmostEqual(
            fold["global_tuple_label_cluster_equal_weight"]["llm"]["accuracy"],
            0.25,
        )
        self.assertAlmostEqual(
            fold["global_sequence_only_label_cluster_equal_weight"]["llm"][
                "accuracy"
            ],
            0.5,
        )
        self.assertEqual(fold["largest_sequence_only_label_cluster_rows"], 3)

    def test_tuple_sensitivity_distinguishes_dst_and_mercury_service_ports(self):
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(
                """
                CREATE TABLE sessions (
                    id INTEGER, dataset_id INTEGER, src_ip TEXT, dst_ip TEXT,
                    src_port INTEGER, dst_port INTEGER, protocol TEXT,
                    is_encrypted INTEGER,
                    last_packet_ts REAL
                )
                """
            )
            conn.execute(
                "CREATE TABLE datasets (id INTEGER, cutoff_timestamp REAL)"
            )
            conn.execute(
                """
                CREATE TABLE packets (
                    session_id INTEGER, packet_idx INTEGER, packet_size INTEGER,
                    payload_size INTEGER, direction TEXT
                )
                """
            )
            conn.execute("INSERT INTO datasets VALUES (7, 100.0)")
            conn.execute(
                "INSERT INTO sessions VALUES "
                "(1, 7, '10.0.0.1', '10.0.0.2', 80, 8443, 'TCP', 1, 90.0)"
            )
            conn.execute("INSERT INTO packets VALUES (1, 0, 100, 20, 'outgoing')")
            inventory = _session_network_inventory(conn, {1})
            self.assertEqual(inventory[1]["src_port"], 80)
            self.assertEqual(inventory[1]["dst_port"], 8443)
            self.assertEqual(inventory[1]["mercury_service_port"], 80)
            self.assertEqual(inventory[1]["session_is_encrypted"], 1)
            self.assertEqual(inventory[1]["protocol"], "tcp")
            self.assertTrue(inventory[1]["natural_pcap_eof_edge"])
            self.assertEqual(len(inventory[1]["network_sequence_sha256"]), 64)
        finally:
            conn.close()

    def test_natural_pcap_eof_edge_uses_protocol_idle_timeout(self):
        tcp_row = {"protocol": "tcp", "last_packet_ts": 880.0}
        udp_row = {"protocol": "udp", "last_packet_ts": 940.0}
        self.assertTrue(_natural_pcap_eof_edge(tcp_row, 1000.0))
        self.assertTrue(_natural_pcap_eof_edge(udp_row, 1000.0))
        self.assertFalse(
            _natural_pcap_eof_edge({"protocol": "udp", "last_packet_ts": 939.9}, 1000.0)
        )

    def test_configured_primary_captures_must_have_unique_source_identity(self):
        metadata = {
            "a": {"pcap_sha256": "same", "scenario_id": "scenario-a"},
            "b": {"pcap_sha256": "same", "scenario_id": "scenario-b"},
            "c": {"pcap_sha256": "different", "scenario_id": "scenario-a"},
        }
        reasons = _configured_identity_rejection_reasons(metadata)
        self.assertTrue(any("duplicate_configured_pcap_sha256" in x for x in reasons))
        self.assertTrue(any("duplicate_configured_scenario_id" in x for x in reasons))
        self.assertEqual(
            _configured_identity_rejection_reasons(MNT_PRIMARY_ATTACK_METADATA), []
        )

    @staticmethod
    def _cohort() -> tuple[pd.DataFrame, list[str]]:
        rows = []
        packet_id = 1
        families = list(SYNTHETIC_FIVE_CAPTURE_NAMES)
        for capture_id, family in enumerate(families, start=1):
            for label in (0, 1):
                for _ in range(10):
                    rows.append(
                        {
                            "packet_id": packet_id,
                            "session_id": packet_id,
                            "dataset_id": capture_id,
                            "is_malicious": label,
                            "malware_family": family if label else "",
                            "source_domain": "mcfp",
                            "label_policy": "mcfp_infected_host_and_time_boundary_v2",
                        }
                    )
                    packet_id += 1
        return pd.DataFrame(rows), families

    def test_source_balanced_folds_use_disjoint_captures_and_both_classes(self):
        cohort, families = self._cohort()
        eligibility = {"include_censored": False, "source_domain": "mcfp"}
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="test",
            evaluation_mode="balanced",
            cohort_filters={},
            eligibility=eligibility,
            expected_families=families,
            random_state=7,
            minimum_test_support_per_class=5,
            minimum_validation_support_per_class=5,
        )
        self.assertEqual(manifest["n_folds"], 5)
        for _meta, train, validation, test in materialize_session_splits(
            cohort, manifest
        ):
            self.assertFalse(set(train.dataset_id) & set(validation.dataset_id))
            self.assertFalse(set(train.dataset_id) & set(test.dataset_id))
            self.assertFalse(set(validation.dataset_id) & set(test.dataset_id))
            self.assertEqual(set(test.is_malicious), {0, 1})
            self.assertEqual(set(test.source_domain), {"mcfp"})

    def test_source_balanced_folds_preserve_duplicate_scenario_names(self):
        cohort, families = self._cohort()
        duplicate_name = families[0]
        cohort.loc[cohort["dataset_id"] == 2, "malware_family"] = np.where(
            cohort.loc[cohort["dataset_id"] == 2, "is_malicious"].astype(int) == 1,
            duplicate_name,
            "",
        )
        expected = [duplicate_name, duplicate_name, *families[2:]]
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="duplicate-scenario-name",
            evaluation_mode="balanced",
            cohort_filters={},
            eligibility={"source_domain": "mcfp"},
            expected_families=expected,
            random_state=7,
            minimum_test_support_per_class=5,
            minimum_validation_support_per_class=5,
        )
        self.assertEqual(
            len(
                {
                    int(fold["test_capture_ids"][0])
                    for fold in manifest["folds"]
                }
            ),
            5,
        )

    def test_manifest_rejects_changed_labels_with_the_same_sample_ids(self):
        cohort, families = self._cohort()
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="test",
            evaluation_mode="balanced",
            cohort_filters={},
            eligibility={"source_domain": "mcfp"},
            expected_families=families,
            random_state=7,
            minimum_test_support_per_class=1,
            minimum_validation_support_per_class=1,
        )
        changed = cohort.copy()
        changed.loc[changed.index[0], "is_malicious"] = 1
        with self.assertRaisesRegex(RuntimeError, "labels or provenance"):
            materialize_session_splits(changed, manifest)

    def test_manifest_rejects_changed_serialized_model_input(self):
        cohort, families = self._cohort()
        cohort["sequence_json"] = '{"segments":[1]}'
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="input-bound",
            evaluation_mode="balanced",
            cohort_filters={},
            eligibility={"source_domain": "mcfp"},
            expected_families=families,
            random_state=7,
            minimum_test_support_per_class=1,
            minimum_validation_support_per_class=1,
            model_input_columns=["packet_id", "sequence_json"],
        )
        changed = cohort.copy()
        changed.loc[changed.index[0], "sequence_json"] = '{"segments":[2]}'
        with self.assertRaisesRegex(RuntimeError, "serialized model input"):
            materialize_session_splits(changed, manifest)

    def test_manifest_cache_is_bound_to_database_extraction_provenance(self):
        spec = SessionDatasetSpec(
            sample_unit="session_sequence",
            feature_set="minimal",
            group_by="malware_type",
            sample_size=100,
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def database(name: str, extraction_hash: str, cap):
                conn = init_db(root / name)
                for index in range(5):
                    conn.execute(
                        """
                        INSERT INTO datasets
                            (name, source_domain, pcap_sha256,
                             extraction_config_hash, raw_frame_count,
                             eligible_packet_count, retained_packet_count,
                             extracted_session_count, inserted_packet_count,
                             packet_cap, cap_reached,
                             extraction_complete)
                        VALUES (?, 'mcfp', ?, ?, 100, 100, ?, 10, ?, ?, ?, ?)
                        """,
                        (
                            f"capture-{index}",
                            f"{index + 1:064x}"[-64:],
                            extraction_hash + str(index),
                            100 if cap is None else int(cap),
                            100 if cap is None else int(cap),
                            cap,
                            int(cap is not None),
                            int(cap is None),
                        ),
                    )
                conn.commit()
                return conn

            uncapped = database("uncapped.db", "uncapped-", None)
            capped = database("capped.db", "capped-", 500000)
            try:
                synthetic_primary = {f"capture-{index}": {} for index in range(5)}
                with patch(
                    "src.session_dataset.MNT_PRIMARY_ATTACK_METADATA",
                    synthetic_primary,
                ):
                    with patch(
                        "src.session_dataset.require_source_balanced_support",
                        return_value={
                            "status": "pass",
                            "synthetic": True,
                            "cross_capture_content_overlap_audit": {
                                "modeling_exclusion": {
                                    "minimum_packets": 50,
                                    "affected_session_ids": [],
                                }
                            },
                        },
                    ):
                        uncapped_provenance = _database_extraction_provenance(
                            uncapped, spec
                        )
                        capped_provenance = _database_extraction_provenance(capped, spec)
                self.assertNotEqual(
                    uncapped_provenance["fingerprint"],
                    capped_provenance["fingerprint"],
                )
                self.assertNotEqual(
                    _manifest_path(spec, uncapped_provenance),
                    _manifest_path(spec, capped_provenance),
                )

                cohort, families = self._cohort()
                eligibility = eligibility_for_spec(spec, uncapped_provenance)
                manifest = build_session_split_manifest(
                    cohort,
                    split_mode=SOURCE_BALANCED_5FOLD,
                    experiment_key="cache-test",
                    evaluation_mode="balanced",
                    cohort_filters={},
                    eligibility=eligibility,
                    expected_families=families,
                    random_state=7,
                    minimum_test_support_per_class=1,
                    minimum_validation_support_per_class=1,
                )
                path = root / "manifest.json"
                save_session_manifest(path, manifest)
                with self.assertRaisesRegex(RuntimeError, "eligibility mismatch"):
                    load_session_manifest(
                        path,
                        expected_split_mode=SOURCE_BALANCED_5FOLD,
                        expected_eligibility=eligibility_for_spec(
                            spec, capped_provenance
                        ),
                    )
            finally:
                uncapped.close()
                capped.close()

    def test_neutral_memory_contains_no_family_or_ground_truth_claim(self):
        train = pd.DataFrame(
            [
                {
                    "packet_id": index,
                    "is_malicious": index % 2,
                    "malware_family": "SECRET_FAMILY" if index % 2 else "",
                    "sequence_json": '{"x":1}',
                }
                for index in range(12)
            ]
        )
        context, metadata = _build_llm_memory_context(
            train,
            feature_set="minimal",
            sample_unit="session_sequence",
            seed=1,
            family_mode="neutral",
        )
        self.assertNotIn("SECRET_FAMILY", context)
        self.assertNotIn("ground-truth", context.lower())
        self.assertEqual(metadata["memory_family_mode"], "neutral")

    def test_responses_request_is_pinned_to_strict_structured_output(self):
        client = object.__new__(LLMClient)
        client.model = "gpt-5.6-sol"
        client.label_vocabulary = "policy"
        kwargs = client._openai_responses_kwargs("system", "user", 2048)
        self.assertEqual(kwargs["instructions"], "system")
        self.assertEqual(kwargs["input"], "user")
        self.assertEqual(kwargs["reasoning"], {"effort": "medium"})
        self.assertEqual(kwargs["text"]["verbosity"], "low")
        self.assertEqual(kwargs["text"]["format"]["type"], "json_schema")
        self.assertTrue(kwargs["text"]["format"]["strict"])
        self.assertEqual(
            kwargs["text"]["format"]["schema"]["properties"]["classification"][
                "enum"
            ],
            ["policy_positive", "policy_negative"],
        )

    def test_provider_artifact_validator_requires_complete_same_input_replicates(self):
        rows = []
        for context in ("blind", "memory"):
            for replicate in (0, 1):
                for packet_id, truth in ((1, 0), (2, 1)):
                    system_prompt = "synthetic system prompt"
                    user_prompt = f"{context}-user-{packet_id}"
                    reasoning = "synthetic provider reasoning"
                    confidence = 0.9
                    raw_response = json.dumps(
                        {
                            "classification": (
                                "policy_positive" if truth else "policy_negative"
                            ),
                            "confidence": confidence,
                            "reasoning": reasoning,
                        },
                        separators=(",", ":"),
                    )
                    rows.append(
                        {
                            "record_type": "test_prediction",
                            "llm_context_mode": context,
                            "api_replicate_index": replicate,
                            "feature_set": "minimal",
                            "sample_unit": "session_sequence",
                            "window_seconds": None,
                            "evaluation_mode": "balanced",
                            "split_mode": SOURCE_BALANCED_5FOLD,
                            "fold_index": 0,
                            "packet_id": packet_id,
                            "session_id": 100 + packet_id,
                            "dataset_id": 1,
                            "ground_truth": truth,
                            "prediction": truth,
                            "raw_prediction": truth,
                            "confidence": confidence,
                            "positive_score": (
                                confidence if truth else 1.0 - confidence
                            ),
                            "selected_threshold": None,
                            "reasoning": reasoning,
                            "requested_provider": "openai",
                            "requested_model": "gpt-5.6-sol",
                            "api_path": "openai_responses",
                            "requested_response_format": "json_schema",
                            "classification_label_vocabulary": "policy",
                            "requested_max_output_tokens": 2048,
                            "requested_requests_per_minute": 50.0,
                            "requested_reasoning_effort": "medium",
                            "requested_text_verbosity": "low",
                            "requested_anthropic_effort": None,
                            "requested_anthropic_thinking": None,
                            "manifest_hash": "manifest",
                            "cohort_content_hash": "cohort",
                            "model_input_content_hash": "input",
                            "database_extraction_fingerprint": "database",
                            "system_prompt": system_prompt,
                            "user_prompt": user_prompt,
                            "system_prompt_hash": hashlib.sha256(
                                system_prompt.encode("utf-8")
                            ).hexdigest(),
                            "user_prompt_hash": hashlib.sha256(
                                user_prompt.encode("utf-8")
                            ).hexdigest(),
                            "raw_response": raw_response,
                            "model": "gpt-5.6-sol",
                            "provider_request_id": f"request-{context}-{replicate}-{packet_id}",
                            "provider_stop_reason": "completed",
                            "http_attempts_for_decision": 1,
                            "attempt_history": [
                                {
                                    "attempt_index": 1,
                                    "status": "valid",
                                    "prediction": truth,
                                    "confidence": confidence,
                                    "reasoning": reasoning,
                                    "input_tokens": 8,
                                    "output_tokens": 2,
                                    "total_tokens": 10,
                                    "total_token_usage_available": True,
                                    "input_output_token_split_available": True,
                                    "request_latency_ms": 1.0,
                                    "throttle_wait_seconds_before_attempt": 0.0,
                                    "retry_backoff_seconds_after_attempt": 0.0,
                                    "raw_response": raw_response,
                                    "api_path": "openai_responses",
                                    "provider_request_id": (
                                        f"request-{context}-{replicate}-{packet_id}"
                                    ),
                                    "provider_model": "gpt-5.6-sol",
                                    "provider_stop_reason": "completed",
                                }
                            ],
                            "tokens": 10,
                            "final_attempt_tokens": 10,
                            "final_attempt_latency_ms": 1.0,
                            "decision_known_input_tokens": 8,
                            "decision_known_output_tokens": 2,
                            "decision_known_total_tokens": 10,
                            "decision_total_token_usage_complete": True,
                            "decision_input_output_token_split_complete": True,
                            "decision_total_request_latency_ms": 1.0,
                            "decision_total_throttle_wait_seconds": 0.0,
                            "decision_total_retry_backoff_seconds": 0.0,
                            "decision_total_wall_latency_ms": 1.0,
                            "run_id": "synthetic",
                        }
                    )
        test_index, validation_index, audit = _validate_provider(
            rows,
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
        )
        self.assertEqual(len(test_index), 8)
        self.assertFalse(validation_index)
        self.assertEqual(audit["test_decisions"], 8)
        self.assertEqual(
            audit["retry_inclusive_accounting_by_stage"]["overall"][
                "logical_decisions"
            ],
            8,
        )
        self.assertEqual(
            audit["retry_inclusive_accounting_by_stage"]["overall"][
                "known_total_tokens"
            ],
            80,
        )
        mercury_rows = json.loads(json.dumps(rows))
        for row in mercury_rows:
            row["feature_set"] = "mercury"
        mercury_test_index, mercury_validation_index, mercury_audit = (
            _validate_provider(
                mercury_rows,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
                expected_feature_set="mercury",
            )
        )
        self.assertEqual(len(mercury_test_index), 8)
        self.assertFalse(mercury_validation_index)
        self.assertEqual(mercury_audit["feature_set"], "mercury")
        self.assertEqual(mercury_audit["budget_profile"], "paper_mercury")
        with self.assertRaisesRegex(RuntimeError, "feature/scope mismatch"):
            _validate_provider(
                mercury_rows,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )
        openrouter_rows = json.loads(json.dumps(rows))
        for row in openrouter_rows:
            row.update(
                {
                    "requested_provider": "openrouter",
                    "requested_model": "z-ai/glm-5.2:free",
                    "model": "z-ai/glm-5.2:free",
                    "api_path": "openrouter_chat_completions",
                    "requested_requests_per_minute": 20.0,
                    "requested_reasoning_effort": None,
                    "requested_text_verbosity": None,
                    "requested_openrouter_reasoning": {"enabled": True},
                    "requested_openrouter_provider_preferences": {
                        "require_parameters": True
                    },
                    "requested_openrouter_base_url": (
                        "https://openrouter.ai/api/v1"
                    ),
                    "requested_openrouter_router_metadata": "enabled",
                    "requested_openrouter_response_cache": "false",
                    "decision_wall_latency_scope": (
                        "single_process_measured_or_component_lower_bound"
                    ),
                    "provider_reasoning": "preserved",
                    "provider_reasoning_details": [
                        {"type": "reasoning.text", "text": "preserved"}
                    ],
                    "provider_refusal": None,
                    "openrouter_routed_provider": "Z.AI",
                    "openrouter_native_finish_reason": "stop",
                    "openrouter_metadata": {
                        "requested": "z-ai/glm-5.2:free",
                        "strategy": "free",
                        "region": "iad",
                        "endpoints": {
                            "total": 1,
                            "available": [
                                {
                                    "provider": "Z.AI",
                                    "model": "z-ai/glm-5.2:free",
                                    "selected": True,
                                }
                            ],
                        },
                        "attempts": [
                            {
                                "provider": "Z.AI",
                                "model": "z-ai/glm-5.2:free",
                                "status": 200,
                            }
                        ],
                    },
                    "openrouter_usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 2,
                        "total_tokens": 10,
                        "cost": 0.0,
                        "completion_tokens_details": {"reasoning_tokens": 1},
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                }
            )
            row["provider_response_envelope"] = {
                "id": row["provider_request_id"],
                "model": "z-ai/glm-5.2:free",
                "provider": "Z.AI",
                "openrouter_metadata": row["openrouter_metadata"],
                "usage": row["openrouter_usage"],
                "choices": [
                    {
                        "finish_reason": row["provider_stop_reason"],
                        "native_finish_reason": "stop",
                        "message": {
                            "content": row["raw_response"],
                            "reasoning": row["provider_reasoning"],
                            "reasoning_details": row[
                                "provider_reasoning_details"
                            ],
                            "refusal": None,
                        },
                    }
                ],
            }
            row["attempt_history"][-1].update(
                {
                    "api_path": "openrouter_chat_completions",
                    "provider_model": "z-ai/glm-5.2:free",
                    "provider_reasoning": row["provider_reasoning"],
                    "provider_reasoning_details": row[
                        "provider_reasoning_details"
                    ],
                    "provider_refusal": None,
                    "openrouter_routed_provider": "Z.AI",
                    "openrouter_native_finish_reason": "stop",
                    "openrouter_metadata": row["openrouter_metadata"],
                    "openrouter_usage": row["openrouter_usage"],
                    "provider_response_envelope": row[
                        "provider_response_envelope"
                    ],
                    "requested_openrouter_response_cache": "false",
                }
            )
        _, _, openrouter_audit = _validate_provider(
            openrouter_rows,
            provider="openrouter",
            requested_model="z-ai/glm-5.2:free",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
            expected_requests_per_minute=20.0,
        )
        self.assertEqual(openrouter_audit["test_decisions"], 8)
        self.assertEqual(
            openrouter_audit["request_controls"][
                "requested_openrouter_reasoning"
            ],
            {"enabled": True},
        )
        self.assertEqual(
            openrouter_audit["openrouter_selected_route_counts"],
            {
                "provider=Z.AI|model=z-ai/glm-5.2:free|strategy=free|"
                "region=iad|is_byok=None": 8
            },
        )
        resumed_rows = json.loads(json.dumps(openrouter_rows))
        resumed_row = resumed_rows[0]
        terminal_attempt = resumed_row["attempt_history"][-1]
        terminal_attempt["attempt_index"] = 2
        resumed_row["attempt_history"].insert(
            0,
            {
                "attempt_index": 1,
                "status": "execution_interruption",
                "error": "Workspace budget temporarily exhausted",
                "raw_response": "",
                "api_path": "openrouter_chat_completions",
                "provider_request_id": None,
                "provider_model": None,
                "provider_stop_reason": "quota_or_rate_limit",
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "total_token_usage_available": False,
                "input_output_token_split_available": False,
                "request_latency_ms": 50.0,
                "throttle_wait_seconds_before_attempt": 0.0,
                "retry_backoff_seconds_after_attempt": 0.0,
            },
        )
        resumed_row.update(
            {
                "http_attempts_for_decision": 2,
                "decision_total_token_usage_complete": False,
                "decision_input_output_token_split_complete": False,
                "decision_total_request_latency_ms": 51.0,
                "decision_total_wall_latency_ms": 51.0,
                "decision_wall_latency_scope": (
                    "active_execution_components_exclude_resume_pause"
                ),
            }
        )
        _validate_provider(
            resumed_rows,
            provider="openrouter",
            requested_model="z-ai/glm-5.2:free",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
            expected_requests_per_minute=20.0,
        )
        understated_latency_rows = json.loads(json.dumps(openrouter_rows))
        understated_latency_rows[0]["attempt_history"][-1][
            "retry_backoff_seconds_after_attempt"
        ] = 5.0
        understated_latency_rows[0][
            "decision_total_retry_backoff_seconds"
        ] = 5.0
        with self.assertRaisesRegex(RuntimeError, "recorded active"):
            _validate_provider(
                understated_latency_rows,
                provider="openrouter",
                requested_model="z-ai/glm-5.2:free",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
                expected_requests_per_minute=20.0,
            )
        pinned_preferences = {
            "require_parameters": True,
            "only": ["z-ai"],
            "allow_fallbacks": False,
        }
        pinned_rows = json.loads(json.dumps(openrouter_rows))
        for row in pinned_rows:
            row["requested_openrouter_provider_preferences"] = pinned_preferences
        _validate_provider(
            pinned_rows,
            provider="openrouter",
            requested_model="z-ai/glm-5.2:free",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
            expected_requests_per_minute=20.0,
            expected_openrouter_provider_preferences=pinned_preferences,
        )
        corrupted_envelope_rows = json.loads(json.dumps(openrouter_rows))
        corrupted_envelope_rows[0]["attempt_history"][-1][
            "provider_response_envelope"
        ]["usage"]["total_tokens"] = 999
        with self.assertRaisesRegex(RuntimeError, "envelope usage mismatch"):
            _validate_provider(
                corrupted_envelope_rows,
                provider="openrouter",
                requested_model="z-ai/glm-5.2:free",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
                expected_requests_per_minute=20.0,
            )
        mixed_route_rows = json.loads(json.dumps(openrouter_rows))
        changed_attempt = mixed_route_rows[0]["attempt_history"][-1]
        changed_attempt["openrouter_metadata"]["region"] = "fra"
        changed_attempt["provider_response_envelope"]["openrouter_metadata"][
            "region"
        ] = "fra"
        mixed_route_rows[0]["openrouter_metadata"]["region"] = "fra"
        mixed_route_rows[0]["provider_response_envelope"]["openrouter_metadata"][
            "region"
        ] = "fra"
        with self.assertRaisesRegex(RuntimeError, "stable selected upstream route"):
            _validate_provider(
                mixed_route_rows,
                provider="openrouter",
                requested_model="z-ai/glm-5.2:free",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
                expected_requests_per_minute=20.0,
            )
        safety_rows = json.loads(json.dumps(openrouter_rows))
        safety_row = safety_rows[0]
        safety_row.update(
            {
                "prediction": -1,
                "raw_prediction": -1,
                "confidence": 0.0,
                "positive_score": None,
                "reasoning": "PROVIDER_SAFETY_STOP:content_filter/safety",
                "invalid_output_reason": (
                    "PROVIDER_SAFETY_STOP:content_filter/safety"
                ),
                "provider_stop_reason": "content_filter",
                "openrouter_native_finish_reason": "safety",
            }
        )
        safety_row["attempt_history"][-1].update(
            {
                "status": "invalid_structured_output",
                "prediction": -1,
                "confidence": 0.0,
                "reasoning": "PROVIDER_SAFETY_STOP:content_filter/safety",
                "provider_stop_reason": "content_filter",
                "openrouter_native_finish_reason": "safety",
            }
        )
        safety_row["provider_response_envelope"]["choices"][0].update(
            {"finish_reason": "content_filter", "native_finish_reason": "safety"}
        )
        safety_row["attempt_history"][-1]["provider_response_envelope"][
            "choices"
        ][0].update(
            {"finish_reason": "content_filter", "native_finish_reason": "safety"}
        )
        _, _, safety_audit = _validate_provider(
            safety_rows,
            provider="openrouter",
            requested_model="z-ai/glm-5.2:free",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
            expected_requests_per_minute=20.0,
        )
        self.assertEqual(safety_audit["terminal_safety_stop_count"], 1)
        self.assertEqual(
            safety_audit["provider_response_attempt_safety_stop_count"], 1
        )
        guardrail_rows = json.loads(json.dumps(openrouter_rows))
        blocked = guardrail_rows[0]
        blocked_metadata = {
            "requested": "z-ai/glm-5.2:free",
            "strategy": "free",
            "region": "iad",
            "endpoints": {
                "available": [
                    {
                        "provider": "Z.AI",
                        "model": "z-ai/glm-5.2:free",
                        "selected": False,
                    }
                ]
            },
            "pipeline": [
                {
                    "type": "guardrail",
                    "summary": "Blocked: content policy",
                    "data": {"action": "blocked", "detected": True},
                }
            ],
        }
        blocked_envelope = {
            "error": {"code": 403, "message": "Request blocked"},
            "openrouter_metadata": blocked_metadata,
        }
        blocked.update(
            {
                "prediction": -1,
                "raw_prediction": -1,
                "confidence": 0.0,
                "positive_score": None,
                "reasoning": "PROVIDER_SAFETY_STOP:content_filter/guardrail",
                "invalid_output_reason": (
                    "PROVIDER_SAFETY_STOP:content_filter/guardrail"
                ),
                "raw_response": "",
                "model": None,
                "provider_request_id": None,
                "provider_stop_reason": "content_filter",
                "openrouter_native_finish_reason": "guardrail",
                "openrouter_routed_provider": None,
                "openrouter_metadata": blocked_metadata,
                "openrouter_usage": None,
                "provider_response_envelope": blocked_envelope,
            }
        )
        blocked["attempt_history"][-1].update(
            {
                "status": "request_error",
                "prediction": -1,
                "confidence": 0.0,
                "reasoning": "PROVIDER_SAFETY_STOP:content_filter/guardrail",
                "error": "Request blocked",
                "raw_response": "",
                "provider_model": None,
                "provider_request_id": None,
                "provider_stop_reason": "content_filter",
                "openrouter_native_finish_reason": "guardrail",
                "openrouter_routed_provider": None,
                "openrouter_metadata": blocked_metadata,
                "openrouter_usage": None,
                "provider_response_envelope": blocked_envelope,
            }
        )
        _, _, guardrail_audit = _validate_provider(
            guardrail_rows,
            provider="openrouter",
            requested_model="z-ai/glm-5.2:free",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
            expected_requests_per_minute=20.0,
        )
        self.assertEqual(guardrail_audit["terminal_safety_stop_count"], 1)
        self.assertEqual(
            guardrail_audit["openrouter_usage_audit"][
                "router_guardrail_block_attempts"
            ],
            1,
        )
        refusal_rows = json.loads(json.dumps(rows))
        refused = refusal_rows[0]
        refused["prediction"] = -1
        refused["raw_prediction"] = -1
        refused["confidence"] = 0.0
        refused["positive_score"] = None
        refused["reasoning"] = "PROVIDER_REFUSAL"
        refused["invalid_output_reason"] = "PROVIDER_REFUSAL"
        refused["raw_response"] = "Request refused by provider safeguards."
        refused["provider_stop_reason"] = "refusal"
        refused_attempt = refused["attempt_history"][-1]
        refused_attempt.update(
            {
                "status": "invalid_structured_output",
                "prediction": -1,
                "confidence": 0.0,
                "reasoning": "PROVIDER_REFUSAL",
                "raw_response": refused["raw_response"],
                "provider_stop_reason": "refusal",
            }
        )
        _, _, refusal_audit = _validate_provider(
            refusal_rows,
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
        )
        self.assertEqual(refusal_audit["terminal_refusal_count"], 1)
        self.assertEqual(refusal_audit["terminal_refusal_rate"], 1 / 8)
        self.assertEqual(
            refusal_audit["terminal_refusal_counts_by_stage"],
            {"test": 1, "validation": 0},
        )
        self.assertEqual(refusal_audit["provider_response_attempt_refusal_count"], 1)
        refusal_cells = [
            cell
            for cell in refusal_audit["terminal_status_counts_by_cell"]
            if cell["terminal_refusal_count"]
        ]
        self.assertEqual(len(refusal_cells), 1)
        self.assertEqual(refusal_cells[0]["terminal_refusal_rate"], 0.5)
        signature_payload = {
            "recovery_schema_version": 2,
            "provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "evaluation_mode": "balanced",
            "split_mode": SOURCE_BALANCED_5FOLD,
            "include_censored": False,
            "specs": [
                {
                    "sample_unit": "session_sequence",
                    "feature_set": "minimal",
                    "sample_size": 10,
                    "evaluation_mode": "balanced",
                    "split_mode": SOURCE_BALANCED_5FOLD,
                    "window_seconds": None,
                    "encrypted_only": False,
                    "include_censored": False,
                    "allow_capped_sensitivity": False,
                }
            ],
            "context_modes": ["blind", "memory"],
            "allowed_repeat_indices": [0],
            "budget_profile": "paper_primary",
            "balanced_samples_per_repeat": 2,
            "deployment_validation_samples_per_repeat": 2,
            "deployment_test_samples_per_repeat": 2,
            "api_replicates": 2,
            "family_stratified_balanced": True,
            "memory_family_mode": "neutral",
            "openai_api_path": "responses",
            "context_execution_order": (
                "counterbalanced_by_api_replicate: even=configured_order, "
                "odd=reversed_order"
            ),
            "invalid_output_policy": {
                "test": "count_as_wrong",
                "validation": "exclude_from_threshold_fit",
                "insufficient_calibration": "fixed_0.5_fallback",
                "fallback_threshold": 0.5,
            },
            "provider_retry_max": 3,
            "provider_requests_per_minute": 50.0,
            "request_semantics": {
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
                "requests_per_minute": 50.0,
                "sdk_automatic_retries": 0,
                "retry_max": 3,
                "retry_delay_seconds": 5.0,
            },
            "llm_config_sha256": "config",
            "provider_sdk_versions": {"openai": "test", "anthropic": "test"},
            "code_sha256": {"source.py": "hash"},
        }
        journal_rows = json.loads(json.dumps(rows))
        interrupted_row = journal_rows[0]
        interrupted_terminal = interrupted_row["attempt_history"][-1]
        interrupted_terminal["attempt_index"] = 2
        interruption_attempt = {
            "attempt_index": 1,
            "status": "execution_interruption",
            "error": "quota",
            "raw_response": "",
            "api_path": "openai_responses",
            "provider_model": None,
            "provider_request_id": None,
            "provider_stop_reason": "quota_or_rate_limit",
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "total_token_usage_available": False,
            "input_output_token_split_available": False,
            "request_latency_ms": 2.0,
            "throttle_wait_seconds_before_attempt": 0.0,
            "retry_backoff_seconds_after_attempt": 0.0,
        }
        interrupted_row["attempt_history"].insert(0, interruption_attempt)
        interrupted_row.update(
            {
                "http_attempts_for_decision": 2,
                "decision_total_token_usage_complete": False,
                "decision_input_output_token_split_complete": False,
                "decision_total_request_latency_ms": 3.0,
                "decision_total_wall_latency_ms": 3.0,
            }
        )
        journal_test_index, journal_validation_index, _ = _validate_provider(
            journal_rows,
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
        )
        journal = [
            {
                "record_type": "run_start",
                "run_id": "synthetic",
                "run_signature": _canonical_sha256(signature_payload),
                "run_signature_payload": signature_payload,
            }
        ]
        journal.append(
            {
                **interrupted_row,
                "record_type": "execution_interruption",
                "interrupted_record_type": "test_api_attempt",
                "run_id": "synthetic",
                "requested_provider": "openai",
                "requested_model": "gpt-5.6-sol",
                "attempt_history": [interruption_attempt],
            }
        )
        for row in journal_rows:
            journal.append({**row, "record_type": "test_api_attempt", "raw_prediction": row["prediction"]})
        journal_audit = _validate_journal(
            journal,
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            test_index=journal_test_index,
            validation_index=journal_validation_index,
            expected_run_id="synthetic",
        )
        self.assertEqual(journal_audit["terminal_decision_count"], 8)
        self.assertEqual(journal_audit["execution_interruption_event_count"], 1)
        self.assertEqual(
            journal_audit["execution_interruption_http_attempt_count"], 1
        )
        mercury_journal_rows = json.loads(json.dumps(journal_rows))
        for row in mercury_journal_rows:
            row["feature_set"] = "mercury"
        mercury_journal_test, mercury_journal_validation, _ = _validate_provider(
            mercury_journal_rows,
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
            expected_feature_set="mercury",
        )
        mercury_signature_payload = json.loads(json.dumps(signature_payload))
        mercury_signature_payload["budget_profile"] = "paper_mercury"
        mercury_signature_payload["specs"][0]["feature_set"] = "mercury"
        mercury_journal = json.loads(json.dumps(journal))
        mercury_journal[0]["run_signature_payload"] = mercury_signature_payload
        mercury_journal[0]["run_signature"] = _canonical_sha256(
            mercury_signature_payload
        )
        for event in mercury_journal[1:]:
            event["feature_set"] = "mercury"
        mercury_journal_audit = _validate_journal(
            mercury_journal,
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            test_index=mercury_journal_test,
            validation_index=mercury_journal_validation,
            expected_run_id="synthetic",
            expected_feature_set="mercury",
        )
        self.assertEqual(mercury_journal_audit["terminal_decision_count"], 8)
        missing_interruption_event = [journal[0], *journal[2:]]
        with self.assertRaisesRegex(RuntimeError, "interruption-event coverage"):
            _validate_journal(
                missing_interruption_event,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                test_index=journal_test_index,
                validation_index=journal_validation_index,
                expected_run_id="synthetic",
            )
        stray_interruption = json.loads(json.dumps(journal))
        stray_interruption[1]["packet_id"] = 9999
        with self.assertRaisesRegex(RuntimeError, "not bound to a final decision"):
            _validate_journal(
                stray_interruption,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                test_index=journal_test_index,
                validation_index=journal_validation_index,
                expected_run_id="synthetic",
            )
        duplicate_interruption = json.loads(json.dumps(journal))
        duplicate_interruption.insert(2, duplicate_interruption[1])
        with self.assertRaisesRegex(RuntimeError, "strictly extend"):
            _validate_journal(
                duplicate_interruption,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                test_index=journal_test_index,
                validation_index=journal_validation_index,
                expected_run_id="synthetic",
            )
        nonprefix_interruption = json.loads(json.dumps(journal))
        nonprefix_interruption[1]["attempt_history"][0]["error"] = "different"
        with self.assertRaisesRegex(RuntimeError, "does not preserve"):
            _validate_journal(
                nonprefix_interruption,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                test_index=journal_test_index,
                validation_index=journal_validation_index,
                expected_run_id="synthetic",
            )
        request_errors = json.loads(json.dumps(rows))
        for row in request_errors:
            row["prediction"] = -1
            row["raw_prediction"] = -1
            row["model"] = None
            row["provider_request_id"] = None
            row["provider_stop_reason"] = "request_error"
            row["raw_response"] = ""
            row["positive_score"] = None
            row["invalid_output_reason"] = "ERROR: model unavailable"
            attempt = row["attempt_history"][-1]
            attempt["status"] = "request_error"
            attempt["input_tokens"] = None
            attempt["output_tokens"] = None
            attempt["total_tokens"] = None
            attempt["total_token_usage_available"] = False
            attempt["input_output_token_split_available"] = False
            attempt["provider_model"] = None
            attempt["provider_request_id"] = None
            attempt["provider_stop_reason"] = "request_error"
            attempt["raw_response"] = ""
            attempt["error"] = "model unavailable"
            row["tokens"] = 0
            row["final_attempt_tokens"] = 0
            row["decision_known_input_tokens"] = 0
            row["decision_known_output_tokens"] = 0
            row["decision_known_total_tokens"] = 0
            row["decision_total_token_usage_complete"] = False
            row["decision_input_output_token_split_complete"] = False
        with self.assertRaisesRegex(RuntimeError, "no valid provider response"):
            _validate_provider(
                request_errors,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )

        one_request_error = json.loads(json.dumps(rows))
        row = one_request_error[-1]
        row["prediction"] = -1
        row["raw_prediction"] = -1
        row["model"] = None
        row["provider_request_id"] = None
        row["provider_stop_reason"] = "request_error"
        row["raw_response"] = ""
        row["positive_score"] = None
        row["invalid_output_reason"] = "ERROR: transient failure"
        attempt = row["attempt_history"][-1]
        attempt["status"] = "request_error"
        attempt["input_tokens"] = None
        attempt["output_tokens"] = None
        attempt["total_tokens"] = None
        attempt["total_token_usage_available"] = False
        attempt["input_output_token_split_available"] = False
        attempt["provider_model"] = None
        attempt["provider_request_id"] = None
        attempt["provider_stop_reason"] = "request_error"
        attempt["raw_response"] = ""
        attempt["error"] = "transient failure"
        row["tokens"] = 0
        row["final_attempt_tokens"] = 0
        row["decision_known_input_tokens"] = 0
        row["decision_known_output_tokens"] = 0
        row["decision_known_total_tokens"] = 0
        row["decision_total_token_usage_complete"] = False
        row["decision_input_output_token_split_complete"] = False
        _, _, under_threshold_audit = _validate_provider(
            one_request_error,
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
            max_terminal_invalid_rate=0.5,
        )
        self.assertEqual(
            under_threshold_audit["terminal_status_counts"]["request_error"], 1
        )
        thinking_only_invalid = json.loads(json.dumps(rows))
        row = thinking_only_invalid[-1]
        row["prediction"] = -1
        row["raw_prediction"] = -1
        row["raw_response"] = ""
        row["positive_score"] = None
        row["provider_stop_reason"] = "max_tokens"
        row["invalid_output_reason"] = "INVALID_STRUCTURED_RESPONSE"
        attempt = row["attempt_history"][-1]
        attempt["status"] = "invalid_structured_output"
        attempt["prediction"] = -1
        attempt["confidence"] = 0.0
        attempt["reasoning"] = "INVALID_STRUCTURED_RESPONSE"
        attempt["raw_response"] = ""
        attempt["provider_stop_reason"] = "max_tokens"
        _, _, thinking_only_audit = _validate_provider(
            thinking_only_invalid,
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=0,
            max_terminal_invalid_rate=0.5,
        )
        self.assertEqual(
            thinking_only_audit["terminal_status_counts"][
                "invalid_structured_output"
            ],
            1,
        )
        corrupted_decision = json.loads(json.dumps(rows))
        row = corrupted_decision[-1]
        altered_raw = json.dumps(
            {
                "classification": "policy_negative",
                "confidence": row["confidence"],
                "reasoning": row["reasoning"],
            },
            separators=(",", ":"),
        )
        row["raw_response"] = altered_raw
        row["attempt_history"][-1]["raw_response"] = altered_raw
        with self.assertRaisesRegex(RuntimeError, "raw JSON for prediction"):
            _validate_provider(
                corrupted_decision,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )
        tampered_final = json.loads(json.dumps(rows))
        tampered_final[-1]["prediction"] = 1 - tampered_final[-1]["prediction"]
        with self.assertRaisesRegex(RuntimeError, "balanced prediction"):
            _validate_provider(
                tampered_final,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )
        tampered_score = json.loads(json.dumps(rows))
        tampered_score[-1]["positive_score"] = 0.123
        with self.assertRaisesRegex(RuntimeError, "positive score"):
            _validate_provider(
                tampered_score,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )
        deployment_test = json.loads(json.dumps(rows))
        deployment_validation = json.loads(json.dumps(rows))
        for row in [*deployment_test, *deployment_validation]:
            row["evaluation_mode"] = "deployment"
            row["raw_prediction"] = row["prediction"]
            row["selected_threshold"] = 0.9
            row["threshold_strategy"] = "max_recall_at_fpr"
            row["validation_fpr"] = 0.0
            row["validation_max_fpr_constraint"] = 0.05
            row["validation_negative_count"] = 1
            row["validation_valid_count"] = 2
            row["validation_invalid_count"] = 0
            row["validation_invalid_rate"] = 0.0
            row["validation_valid_support_0"] = 1
            row["validation_valid_support_1"] = 1
            row["calibration_status"] = "fit_on_all_validation_rows"
            row["minimum_resolvable_validation_fpr"] = 1.0
        for row in deployment_test:
            row["threshold_metric"] = "validation_recall_at_fpr_constraint"
            row["threshold_metric_score"] = 1.0
        for row in deployment_validation:
            row["record_type"] = "validation_prediction"
            row["calibration_included"] = True
        _validate_provider(
            [*deployment_test, *deployment_validation],
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="deployment",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=1,
            test_per_fold=2,
            validation_per_fold=2,
        )
        tampered_threshold = json.loads(
            json.dumps([*deployment_test, *deployment_validation])
        )
        tampered_threshold[-1]["selected_threshold"] = 0.8
        with self.assertRaisesRegex(RuntimeError, "calibration mismatch"):
            _validate_provider(
                tampered_threshold,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="deployment",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=2,
            )
        unapproved_retry = json.loads(json.dumps(rows))
        row = unapproved_retry[0]
        valid_attempt = row["attempt_history"][0]
        valid_attempt["attempt_index"] = 2
        bad_attempt = {
            **valid_attempt,
            "attempt_index": 1,
            "status": "invalid_structured_output",
            "prediction": -1,
            "confidence": 0.0,
            "reasoning": "INVALID_STRUCTURED_RESPONSE",
            "raw_response": "not-json",
            "provider_model": "unapproved-backend",
            "provider_request_id": "bad-attempt-id",
            "retry_backoff_seconds_after_attempt": 5.0,
        }
        row["attempt_history"] = [bad_attempt, valid_attempt]
        row["http_attempts_for_decision"] = 2
        with self.assertRaisesRegex(RuntimeError, "attempt returned unapproved model"):
            _validate_provider(
                unapproved_retry,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )
        with self.assertRaisesRegex(RuntimeError, "terminal-invalid rate"):
            _validate_provider(
                one_request_error,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
                max_terminal_invalid_rate=0.0,
            )
        corrupted = [dict(row) for row in rows]
        corrupted[-1]["user_prompt"] = "changed"
        corrupted[-1]["user_prompt_hash"] = hashlib.sha256(b"changed").hexdigest()
        with self.assertRaisesRegex(RuntimeError, "different frozen inputs"):
            _validate_provider(
                corrupted,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )
        tampered_prompt = [dict(row) for row in rows]
        tampered_prompt[-1]["user_prompt"] = "tampered without updating the hash"
        with self.assertRaisesRegex(RuntimeError, "user_prompt hash mismatch"):
            _validate_provider(
                tampered_prompt,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )
        missing_raw = [dict(row) for row in rows]
        missing_raw[-1].pop("raw_response")
        with self.assertRaisesRegex(RuntimeError, "lacks preserved raw_response"):
            _validate_provider(
                missing_raw,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )
        cross_context_corrupted = [dict(row) for row in rows]
        cross_context_corrupted[-1]["session_id"] = 999
        with self.assertRaisesRegex(RuntimeError, "blind/memory"):
            _validate_provider(
                cross_context_corrupted,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=1,
                test_per_fold=2,
                validation_per_fold=0,
            )

    def test_provider_artifact_resolver_supports_blind_smoke_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            results_dir = Path(directory)
            expected = results_dir / (
                "session_llm_results_source_balanced_5fold_balanced_"
                "paper_primary_openai_blind_smoke-v1.json"
            )
            expected.touch()
            resolved = _resolve_provider_artifact(
                explicit_path=None,
                run_id="smoke-v1",
                provider="openai",
                evaluation_mode="balanced",
                context_artifact_label="blind",
                results_dir=results_dir,
            )
            self.assertEqual(resolved, expected.resolve())

    def test_publication_provenance_rejects_dirty_worktree_by_default(self):
        with self.assertRaisesRegex(RuntimeError, "dirty worktree"):
            _require_clean_worktree(" M src/example.py", allow_dirty=False)
        _require_clean_worktree("", allow_dirty=False)
        _require_clean_worktree(" M src/example.py", allow_dirty=True)

    def test_context_pairing_keeps_asymmetric_request_error_as_an_outcome(self):
        common = {
            "record_type": "test_prediction",
            "feature_set": "minimal",
            "sample_unit": "session_sequence",
            "window_seconds": None,
            "evaluation_mode": "balanced",
            "split_mode": SOURCE_BALANCED_5FOLD,
            "requested_provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "run_id": "paired-request-error",
            "api_replicate_index": 0,
            "fold_index": 0,
            "packet_id": 1,
            "session_id": 10,
            "dataset_id": 20,
            "ground_truth": 1,
            "manifest_hash": "manifest",
            "cohort_content_hash": "cohort",
            "model_input_content_hash": "input",
            "database_extraction_fingerprint": "database",
        }
        rows = [
            {
                **common,
                "llm_context_mode": "blind",
                "model": "gpt-5.6-sol",
                "prediction": 1,
            },
            {
                **common,
                "llm_context_mode": "memory",
                "model": None,
                "prediction": -1,
            },
        ]
        paired = _build_llm_context_paired_differences(rows)
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0]["n_pairs"], 1)
        self.assertEqual(paired[0]["mcnemar_memory_only_correct"], 0)
        self.assertEqual(paired[0]["mcnemar_blind_only_correct"], 1)

    def test_replicate_consistency_separates_raw_from_thresholded_output(self):
        rows = [
            {
                "llm_context_mode": "memory",
                "feature_set": "minimal",
                "sample_unit": "session_sequence",
                "window_seconds": None,
                "fold_index": 0,
                "packet_id": 1,
                "api_replicate_index": 0,
                "raw_prediction": 1,
                "prediction": 0,
            },
            {
                "llm_context_mode": "memory",
                "feature_set": "minimal",
                "sample_unit": "session_sequence",
                "window_seconds": None,
                "fold_index": 0,
                "packet_id": 1,
                "api_replicate_index": 1,
                "raw_prediction": 1,
                "prediction": 1,
            },
        ]
        audit = _replicate_consistency(rows, api_replicates=2)["overall"]
        self.assertEqual(audit["unanimous_raw_rate"], 1.0)
        self.assertEqual(
            audit["final_pipeline_output"]["any_raw_disagreement_rate"], 1.0
        )

    def test_sonnet5_request_omits_sampling_and_parses_text_after_thinking(self):
        self.assertEqual(LLM_CONFIG["anthropic_model"], "claude-sonnet-5")
        client = object.__new__(LLMClient)
        client.model = "claude-sonnet-5"
        client.label_vocabulary = "policy"
        kwargs = client._anthropic_messages_kwargs("system", "user", 2048)
        self.assertNotIn("temperature", kwargs)
        self.assertEqual(kwargs["thinking"], {"type": "adaptive"})
        self.assertEqual(kwargs["output_config"]["effort"], "medium")
        self.assertEqual(kwargs["output_config"]["format"]["type"], "json_schema")
        confidence_schema = kwargs["output_config"]["format"]["schema"][
            "properties"
        ]["confidence"]
        self.assertNotIn("minimum", confidence_schema)
        self.assertNotIn("maximum", confidence_schema)
        response = SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking="private"),
                SimpleNamespace(
                    type="text", text='{"classification":"policy_negative"}'
                ),
            ]
        )
        self.assertEqual(
            client._anthropic_text(response),
            '{"classification":"policy_negative"}',
        )

    def test_openrouter_client_uses_environment_key_and_pinned_base_url(self):
        with patch.dict(
            os.environ, {"OPENROUTER_API_KEY": "unit-test-key"}, clear=False
        ), patch("openai.OpenAI") as factory:
            client = LLMClient(provider="openrouter", label_vocabulary="policy")
        self.assertEqual(client.model, "z-ai/glm-5.2")
        kwargs = factory.call_args.kwargs
        self.assertEqual(kwargs["api_key"], "unit-test-key")
        self.assertEqual(kwargs["base_url"], "https://openrouter.ai/api/v1")
        self.assertEqual(kwargs["max_retries"], 0)
        self.assertEqual(
            kwargs["default_headers"]["X-OpenRouter-Title"],
            "MCFP host-time proxy pipeline study",
        )
        self.assertEqual(
            kwargs["default_headers"]["X-OpenRouter-Metadata"], "enabled"
        )
        self.assertEqual(
            kwargs["default_headers"]["X-OpenRouter-Cache"], "false"
        )

    def test_openrouter_glm_request_is_strict_and_preserves_reasoning_details(self):
        captured = {}

        class FakeCompletions:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    id="or-request-1",
                    model="z-ai/glm-5.2:free",
                    provider="Z.AI",
                    usage=SimpleNamespace(
                        prompt_tokens=12,
                        completion_tokens=24,
                        total_tokens=36,
                        model_dump=lambda: {
                            "prompt_tokens": 12,
                            "completion_tokens": 24,
                            "total_tokens": 36,
                            "cost": 0.001,
                            "completion_tokens_details": {"reasoning_tokens": 9},
                            "prompt_tokens_details": {"cached_tokens": 0},
                        },
                    ),
                    openrouter_metadata={
                        "requested": "z-ai/glm-5.2:free",
                        "strategy": "free",
                        "endpoints": {
                            "total": 1,
                            "available": [
                                {
                                    "provider": "Z.AI",
                                    "model": "z-ai/glm-5.2:free",
                                    "selected": True,
                                }
                            ],
                        },
                    },
                    model_dump=lambda: {
                        "id": "or-request-1",
                        "model": "z-ai/glm-5.2:free",
                        "provider": "Z.AI",
                        "openrouter_metadata": {
                            "requested": "z-ai/glm-5.2:free",
                            "strategy": "free",
                            "endpoints": {
                                "total": 1,
                                "available": [
                                    {
                                        "provider": "Z.AI",
                                        "model": "z-ai/glm-5.2:free",
                                        "selected": True,
                                    }
                                ],
                            },
                        },
                        "usage": {
                            "prompt_tokens": 12,
                            "completion_tokens": 24,
                            "total_tokens": 36,
                            "cost": 0.001,
                            "completion_tokens_details": {
                                "reasoning_tokens": 9
                            },
                            "prompt_tokens_details": {"cached_tokens": 0},
                        },
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "native_finish_reason": "stop",
                                "message": {
                                    "content": (
                                        '{"classification":"policy_positive",'
                                        '"confidence":0.75,'
                                        '"reasoning":"proxy pattern"}'
                                    ),
                                    "reasoning": "internal summary",
                                    "reasoning_details": [
                                        {
                                            "type": "reasoning.text",
                                            "text": "detail",
                                        }
                                    ],
                                    "refusal": None,
                                },
                            }
                        ],
                    },
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            native_finish_reason="stop",
                            message=SimpleNamespace(
                                content=(
                                    '{"classification":"policy_positive",'
                                    '"confidence":0.75,"reasoning":"proxy pattern"}'
                                ),
                                reasoning="internal summary",
                                reasoning_details=[
                                    {"type": "reasoning.text", "text": "detail"}
                                ],
                                refusal=None,
                            ),
                        )
                    ],
                )

        client = object.__new__(LLMClient)
        client.provider = "openrouter"
        client.openai_api_path = "responses"
        client.model = "z-ai/glm-5.2:free"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0

        result = client.classify("system", "user", max_retries=1, max_tokens=256)
        self.assertNotIn("temperature", captured)
        self.assertEqual(captured["max_tokens"], 2048)
        self.assertEqual(captured["extra_body"]["reasoning"], {"enabled": True})
        self.assertEqual(
            captured["extra_body"]["provider"], {"require_parameters": True}
        )
        self.assertTrue(captured["response_format"]["json_schema"]["strict"])
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["api_path"], "openrouter_chat_completions")
        self.assertEqual(result["provider_request_id"], "or-request-1")
        self.assertEqual(result["openrouter_routed_provider"], "Z.AI")
        self.assertEqual(
            result["provider_reasoning_details"],
            [{"type": "reasoning.text", "text": "detail"}],
        )
        self.assertEqual(result["requested_requests_per_minute"], 20.0)
        self.assertEqual(result["requested_openrouter_router_metadata"], "enabled")
        self.assertEqual(result["requested_openrouter_response_cache"], "false")
        self.assertEqual(result["openrouter_metadata"]["strategy"], "free")
        self.assertEqual(result["openrouter_usage"]["cost"], 0.001)
        self.assertEqual(result["provider_response_envelope"]["id"], "or-request-1")
        self.assertEqual(
            result["requested_openrouter_provider_preferences"],
            {"require_parameters": True},
        )
        self.assertEqual(
            result["attempt_history"][-1]["provider_reasoning_details"],
            result["provider_reasoning_details"],
        )

    def test_openrouter_safety_stop_cannot_become_a_valid_decision(self):
        class FakeCompletions:
            @staticmethod
            def create(**_kwargs):
                return SimpleNamespace(
                    id="or-safety-1",
                    model="z-ai/glm-5.2",
                    provider="route-a",
                    usage=SimpleNamespace(
                        prompt_tokens=1,
                        completion_tokens=1,
                        total_tokens=2,
                        model_dump=lambda: {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "total_tokens": 2,
                        },
                    ),
                    openrouter_metadata={
                        "requested": "z-ai/glm-5.2",
                        "strategy": "direct",
                        "endpoints": {
                            "available": [
                                {
                                    "provider": "route-a",
                                    "model": "z-ai/glm-5.2",
                                    "selected": True,
                                }
                            ]
                        },
                    },
                    model_dump=lambda: {"id": "or-safety-1"},
                    choices=[
                        SimpleNamespace(
                            finish_reason="content_filter",
                            native_finish_reason="safety",
                            message=SimpleNamespace(
                                content=(
                                    '{"classification":"policy_positive",'
                                    '"confidence":0.9,"reasoning":"looks valid"}'
                                ),
                                reasoning=None,
                                reasoning_details=None,
                            ),
                        )
                    ],
                )

        client = object.__new__(LLMClient)
        client.provider = "openrouter"
        client.openai_api_path = "responses"
        client.model = "z-ai/glm-5.2"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0
        result = client.classify("system", "user", max_retries=1)
        self.assertEqual(result["prediction"], -1)
        self.assertIn("content_filter/safety", result["reasoning"])
        self.assertEqual(
            result["attempt_history"][-1]["status"],
            "invalid_structured_output",
        )

    def test_openrouter_message_refusal_cannot_become_a_valid_decision(self):
        class FakeCompletions:
            @staticmethod
            def create(**_kwargs):
                return SimpleNamespace(
                    id="or-refusal-1",
                    model="z-ai/glm-5.2",
                    provider="route-a",
                    usage=SimpleNamespace(
                        prompt_tokens=1,
                        completion_tokens=1,
                        total_tokens=2,
                        model_dump=lambda: {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "total_tokens": 2,
                        },
                    ),
                    openrouter_metadata={
                        "requested": "z-ai/glm-5.2",
                        "strategy": "direct",
                        "endpoints": {
                            "available": [
                                {
                                    "provider": "route-a",
                                    "model": "z-ai/glm-5.2",
                                    "selected": True,
                                }
                            ]
                        },
                    },
                    model_dump=lambda: {"id": "or-refusal-1"},
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            native_finish_reason="stop",
                            message=SimpleNamespace(
                                content=(
                                    '{"classification":"policy_positive",'
                                    '"confidence":0.9,"reasoning":"looks valid"}'
                                ),
                                refusal="I cannot process this request.",
                                reasoning=None,
                                reasoning_details=None,
                            ),
                        )
                    ],
                )

        client = object.__new__(LLMClient)
        client.provider = "openrouter"
        client.openai_api_path = "responses"
        client.model = "z-ai/glm-5.2"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0
        result = client.classify("system", "user", max_retries=1)
        self.assertEqual(result["prediction"], -1)
        self.assertEqual(
            result["provider_refusal"], "I cannot process this request."
        )
        self.assertIn("refusal", result["reasoning"])

    def test_openai_responses_refusal_block_is_preserved_and_invalid(self):
        refusal_block = SimpleNamespace(
            type="refusal", refusal="Policy refusal from provider."
        )
        response = SimpleNamespace(
            id="resp-refusal-1",
            model="gpt-5.6-sol",
            status="completed",
            output_text=(
                '{"classification":"policy_positive","confidence":0.9,'
                '"reasoning":"looks valid"}'
            ),
            output=[SimpleNamespace(content=[refusal_block])],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )
        client = object.__new__(LLMClient)
        client.provider = "openai"
        client.openai_api_path = "responses"
        client.model = "gpt-5.6-sol"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(
            responses=SimpleNamespace(create=lambda **_kwargs: response)
        )
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0
        result = client.classify("system", "user", max_retries=1)
        self.assertEqual(result["prediction"], -1)
        self.assertEqual(result["provider_refusal"], refusal_block.refusal)
        self.assertIn("refusal", result["reasoning"])

    def test_openrouter_quota_interrupts_instead_of_creating_a_prediction(self):
        class RateLimitError(Exception):
            status_code = 429

        class FakeCompletions:
            @staticmethod
            def create(**_kwargs):
                raise RateLimitError("quota exceeded")

        client = object.__new__(LLMClient)
        client.provider = "openrouter"
        client.openai_api_path = "responses"
        client.model = "z-ai/glm-5.2:free"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0
        with self.assertRaisesRegex(
            ProviderExecutionInterruption, "quota, rate, or access policy"
        ) as interrupted:
            client.classify("system", "user", max_retries=3)
        self.assertEqual(client.total_http_attempts, 1)
        self.assertEqual(
            interrupted.exception.attempt_history[-1]["status"],
            "execution_interruption",
        )

        class WorkspaceBudgetError(Exception):
            status_code = 403
            body = {
                "error": {
                    "code": 403,
                    "message": "Workspace monthly budget of $20.00 exceeded.",
                }
            }

        self.assertTrue(
            LLMClient._openrouter_quota_or_rate_limit_error(
                WorkspaceBudgetError("forbidden"), WorkspaceBudgetError.body
            )
        )

    def test_openrouter_guardrail_403_is_counted_as_a_safety_invalid(self):
        metadata = {
            "requested": "z-ai/glm-5.2",
            "strategy": "direct",
            "region": "iad",
            "endpoints": {
                "available": [
                    {
                        "provider": "Z.AI",
                        "model": "z-ai/glm-5.2",
                        "selected": False,
                    }
                ]
            },
            "pipeline": [
                {
                    "type": "guardrail",
                    "name": "prompt_injection",
                    "summary": "Blocked: prompt injection detected",
                    "data": {"action": "blocked", "detected": True},
                }
            ],
        }

        class GuardrailError(Exception):
            status_code = 403
            body = {
                "error": {"code": 403, "message": "Request blocked"},
                "openrouter_metadata": metadata,
            }

        class FakeCompletions:
            @staticmethod
            def create(**_kwargs):
                raise GuardrailError("Request blocked")

        client = object.__new__(LLMClient)
        client.provider = "openrouter"
        client.openai_api_path = "responses"
        client.model = "z-ai/glm-5.2"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0
        result = client.classify("system", "user", max_retries=1)
        self.assertEqual(result["prediction"], -1)
        self.assertEqual(result["provider_stop_reason"], "content_filter")
        self.assertEqual(result["openrouter_native_finish_reason"], "guardrail")
        self.assertEqual(result["openrouter_metadata"], metadata)
        self.assertEqual(result["attempt_history"][-1]["status"], "request_error")

    def test_openrouter_resume_continues_the_frozen_attempt_budget(self):
        prior = [
            {
                "attempt_index": 1,
                "status": "invalid_structured_output",
                "prediction": -1,
                "confidence": 0.0,
                "reasoning": "INVALID_STRUCTURED_RESPONSE",
                "raw_response": "not-json",
                "api_path": "openrouter_chat_completions",
                "provider_request_id": "gen-invalid",
                "provider_model": "z-ai/glm-5.2",
                "provider_stop_reason": "stop",
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "total_token_usage_available": True,
                "input_output_token_split_available": True,
                "request_latency_ms": 1.0,
                "throttle_wait_seconds_before_attempt": 0.0,
                "retry_backoff_seconds_after_attempt": 5.0,
            },
            {
                "attempt_index": 2,
                "status": "execution_interruption",
                "error": "Workspace budget exceeded",
                "raw_response": "",
                "api_path": "openrouter_chat_completions",
                "provider_request_id": None,
                "provider_model": None,
                "provider_stop_reason": "quota_or_rate_limit",
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "total_token_usage_available": False,
                "input_output_token_split_available": False,
                "request_latency_ms": 1.0,
                "throttle_wait_seconds_before_attempt": 0.0,
                "retry_backoff_seconds_after_attempt": 0.0,
            },
        ]

        class FakeCompletions:
            calls = 0

            @classmethod
            def create(cls, **_kwargs):
                cls.calls += 1
                return SimpleNamespace(
                    id="gen-valid",
                    model="z-ai/glm-5.2",
                    provider="Z.AI",
                    usage=SimpleNamespace(
                        prompt_tokens=1,
                        completion_tokens=1,
                        total_tokens=2,
                        model_dump=lambda: {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "total_tokens": 2,
                        },
                    ),
                    openrouter_metadata={
                        "requested": "z-ai/glm-5.2",
                        "strategy": "direct",
                        "endpoints": {
                            "available": [
                                {
                                    "provider": "Z.AI",
                                    "model": "z-ai/glm-5.2",
                                    "selected": True,
                                }
                            ]
                        },
                    },
                    model_dump=lambda: {"id": "gen-valid"},
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            native_finish_reason="stop",
                            message=SimpleNamespace(
                                content=(
                                    '{"classification":"policy_negative",'
                                    '"confidence":0.8,"reasoning":"valid"}'
                                ),
                                refusal=None,
                                reasoning=None,
                                reasoning_details=None,
                            ),
                        )
                    ],
                )

        client = object.__new__(LLMClient)
        client.provider = "openrouter"
        client.openai_api_path = "responses"
        client.model = "z-ai/glm-5.2"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0
        result = client.classify(
            "system", "user", max_retries=3, prior_attempt_history=prior
        )
        self.assertEqual(FakeCompletions.calls, 1)
        self.assertEqual(result["prediction"], 0)
        self.assertEqual(
            [attempt["attempt_index"] for attempt in result["attempt_history"]],
            [1, 2, 3],
        )
        self.assertEqual(result["http_attempts_for_decision"], 3)
        self.assertEqual(
            result["decision_wall_latency_scope"],
            "active_execution_components_exclude_resume_pause",
        )
        self.assertGreaterEqual(
            result["decision_total_wall_latency_ms"],
            result["decision_total_request_latency_ms"],
        )
        self.assertGreaterEqual(result["decision_total_wall_latency_ms"], 5002.0)
        with self.assertRaisesRegex(RuntimeError, "attempt budget was exhausted"):
            client.classify(
                "system",
                "user",
                max_retries=3,
                prior_attempt_history=result["attempt_history"],
            )

    def test_openrouter_free_route_is_smoke_only(self):
        _enforce_openrouter_free_workload(
            provider="openrouter",
            model="z-ai/glm-5.2:free",
            planned_decisions=2,
            dry_run=False,
        )
        with self.assertRaisesRegex(RuntimeError, "publication-scale"):
            _enforce_openrouter_free_workload(
                provider="openrouter",
                model="z-ai/glm-5.2:free",
                planned_decisions=3,
                dry_run=False,
            )
        _enforce_openrouter_free_workload(
            provider="openrouter",
            model="z-ai/glm-5.2",
            planned_decisions=20000,
            dry_run=False,
        )

    def test_sonnet5_classification_records_exact_request_controls(self):
        captured = {}

        class FakeMessages:
            @staticmethod
            def create(**kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    id="msg-1",
                    model="claude-sonnet-5",
                    stop_reason="end_turn",
                    usage=SimpleNamespace(input_tokens=10, output_tokens=20),
                    content=[
                        SimpleNamespace(type="thinking", thinking="private"),
                        SimpleNamespace(
                            type="text",
                            text=(
                                '{"classification":"policy_positive","confidence":0.8,'
                                '"reasoning":"policy-positive pattern"}'
                            ),
                        ),
                    ],
                )

        client = object.__new__(LLMClient)
        client.provider = "anthropic"
        client.openai_api_path = "responses"
        client.model = "claude-sonnet-5"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(messages=FakeMessages())
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        result = client.classify("system", "user", max_retries=1, max_tokens=256)
        self.assertNotIn("temperature", captured)
        self.assertEqual(captured["max_tokens"], 2048)
        self.assertEqual(captured["output_config"]["effort"], "medium")
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["provider_stop_reason"], "end_turn")
        self.assertEqual(
            result["requested_anthropic_thinking"], {"type": "adaptive"}
        )
        self.assertEqual(result["requested_max_output_tokens"], 2048)

    def test_sonnet5_empty_text_is_a_provenanced_schema_invalid_response(self):
        class ThinkingOnlyMessages:
            @staticmethod
            def create(**_kwargs):
                return SimpleNamespace(
                    id="msg-thinking-only",
                    model="claude-sonnet-5",
                    stop_reason="max_tokens",
                    usage=SimpleNamespace(input_tokens=11, output_tokens=2048),
                    content=[SimpleNamespace(type="thinking", thinking="private")],
                )

        client = object.__new__(LLMClient)
        client.provider = "anthropic"
        client.openai_api_path = "responses"
        client.model = "claude-sonnet-5"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(messages=ThinkingOnlyMessages())
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        result = client.classify("system", "user", max_retries=1, max_tokens=256)
        self.assertEqual(result["prediction"], -1)
        self.assertEqual(result["provider_request_id"], "msg-thinking-only")
        self.assertEqual(result["provider_model"], "claude-sonnet-5")
        self.assertEqual(result["tokens"], 2059)
        self.assertEqual(
            result["attempt_history"][-1]["status"], "invalid_structured_output"
        )

    def test_sonnet5_refusal_is_provenanced_and_never_accepted_as_valid(self):
        class RefusingMessages:
            @staticmethod
            def create(**_kwargs):
                return SimpleNamespace(
                    id="msg-refusal",
                    model="claude-sonnet-5",
                    stop_reason="refusal",
                    usage=SimpleNamespace(input_tokens=12, output_tokens=9),
                    # Fail closed on the provider stop reason even if the text
                    # happens to satisfy the requested JSON schema.
                    content=[
                        SimpleNamespace(
                            type="text",
                            text=(
                                '{"classification":"policy_negative",'
                                '"confidence":0.9,"reasoning":"declined"}'
                            ),
                        )
                    ],
                )

        client = object.__new__(LLMClient)
        client.provider = "anthropic"
        client.openai_api_path = "responses"
        client.model = "claude-sonnet-5"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(messages=RefusingMessages())
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0

        result = client.classify("system", "user", max_retries=1, max_tokens=256)
        self.assertEqual(result["prediction"], -1)
        self.assertEqual(result["reasoning"], "PROVIDER_SAFETY_STOP:refusal")
        self.assertEqual(
            result["invalid_output_reason"], "PROVIDER_SAFETY_STOP:refusal"
        )
        self.assertEqual(result["provider_stop_reason"], "refusal")
        self.assertEqual(result["provider_request_id"], "msg-refusal")
        self.assertEqual(
            result["attempt_history"][-1]["status"], "invalid_structured_output"
        )

    def test_provider_sdk_retries_are_disabled(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}, clear=False):
            with patch("openai.OpenAI") as constructor:
                LLMClient(provider="openai")
                constructor.assert_called_once_with(api_key="test", max_retries=0)
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test"}, clear=False):
            with patch("anthropic.Anthropic") as constructor:
                LLMClient(provider="anthropic")
                constructor.assert_called_once_with(api_key="test", max_retries=0)

    def test_structured_parser_fails_closed_on_refusal_or_malformed_json(self):
        client = object.__new__(LLMClient)
        client.label_vocabulary = "policy"
        refusal = client._parse_response(
            "I cannot determine whether this is malicious or normal.",
            require_schema=True,
        )
        malformed = client._parse_response(
            '{"classification":"policy_positive","confidence":"high",'
            '"reasoning":"x"}',
            require_schema=True,
        )
        extra = client._parse_response(
            '{"classification":"policy_negative","confidence":0.8,'
            '"reasoning":"x","extra":1}',
            require_schema=True,
        )
        boolean_confidence = client._parse_response(
            '{"classification":"policy_negative","confidence":true,'
            '"reasoning":"x"}',
            require_schema=True,
        )
        self.assertEqual(refusal["prediction"], -1)
        self.assertEqual(malformed["prediction"], -1)
        self.assertEqual(extra["prediction"], -1)
        self.assertEqual(boolean_confidence["prediction"], -1)

    def test_schema_invalid_response_is_retried_and_attempts_are_retained(self):
        responses = [
            SimpleNamespace(
                id="response-invalid",
                model="gpt-5.6-sol",
                status="completed",
                output_text="not-json",
                usage=SimpleNamespace(input_tokens=2, output_tokens=1),
            ),
            SimpleNamespace(
                id="response-valid",
                model="gpt-5.6-sol",
                status="completed",
                output_text=(
                    '{"classification":"policy_positive","confidence":0.8,'
                    '"reasoning":"proxy-positive pattern"}'
                ),
                usage=SimpleNamespace(input_tokens=2, output_tokens=3),
            ),
        ]

        class FakeResponses:
            @staticmethod
            def create(**_kwargs):
                return responses.pop(0)

        client = object.__new__(LLMClient)
        client.provider = "openai"
        client.openai_api_path = "responses"
        client.model = "gpt-5.6-sol"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(responses=FakeResponses())
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        with patch.object(client, "_throttle_http_attempt", return_value=0.0):
            with patch("src.llm_experiments.time.sleep"):
                result = client.classify("system", "user", max_retries=2)
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["http_attempts_for_decision"], 2)
        self.assertEqual(client.total_calls, 2)
        self.assertEqual(client.total_http_attempts, 2)
        self.assertEqual(
            [row["status"] for row in result["attempt_history"]],
            ["invalid_structured_output", "valid"],
        )
        self.assertEqual(
            [row["input_tokens"] for row in result["attempt_history"]], [2, 2]
        )
        self.assertEqual(
            [row["output_tokens"] for row in result["attempt_history"]], [1, 3]
        )
        self.assertEqual(result["decision_known_input_tokens"], 4)
        self.assertEqual(result["decision_known_output_tokens"], 4)
        self.assertEqual(result["decision_known_total_tokens"], 8)
        self.assertEqual(result["tokens"], 8)
        self.assertTrue(result["decision_total_token_usage_complete"])
        self.assertTrue(result["decision_input_output_token_split_complete"])
        self.assertEqual(result["decision_total_retry_backoff_seconds"], 5.0)

    def test_terminal_request_error_does_not_claim_a_returned_model(self):
        class FailingResponses:
            @staticmethod
            def create(**_kwargs):
                raise RuntimeError("model unavailable")

        client = object.__new__(LLMClient)
        client.provider = "openai"
        client.openai_api_path = "responses"
        client.model = "gpt-5.6-sol"
        client.label_vocabulary = "policy"
        client.client = SimpleNamespace(responses=FailingResponses())
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        with patch.object(client, "_throttle_http_attempt", return_value=0.0):
            result = client.classify("system", "user", max_retries=1)
        self.assertEqual(result["prediction"], -1)
        self.assertIsNone(result["provider_model"])
        self.assertIsNone(result["attempt_history"][-1]["provider_model"])
        self.assertEqual(result["attempt_history"][-1]["status"], "request_error")

    def test_phase7_client_throttle_enforces_configured_rpm(self):
        _PROVIDER_LAST_HTTP_ATTEMPT.clear()
        client = object.__new__(LLMClient)
        client.provider = "openai"
        client._last_http_attempt_monotonic = None
        with patch(
            "src.llm_experiments.time.monotonic", side_effect=[0.0, 0.5, 1.2]
        ):
            with patch("src.llm_experiments.time.sleep") as sleeper:
                self.assertEqual(client._throttle_http_attempt(), 0.0)
                waited = client._throttle_http_attempt()
        self.assertAlmostEqual(waited, 0.7)
        sleeper.assert_called_once_with(waited)

    def test_phase7_throttle_survives_client_variant_boundaries(self):
        _PROVIDER_LAST_HTTP_ATTEMPT.clear()
        first = object.__new__(LLMClient)
        first.provider = "openai"
        second = object.__new__(LLMClient)
        second.provider = "openai"
        with patch(
            "src.llm_experiments.time.monotonic", side_effect=[10.0, 10.5, 11.2]
        ):
            with patch("src.llm_experiments.time.sleep") as sleeper:
                self.assertEqual(first._throttle_http_attempt(), 0.0)
                waited = second._throttle_http_attempt()
        self.assertAlmostEqual(waited, 0.7)
        sleeper.assert_called_once_with(waited)

    def test_llm_workload_estimator_uses_configured_retry_and_rate_controls(self):
        spec = SessionDatasetSpec(
            sample_unit="session_sequence",
            feature_set="minimal",
            group_by="capture",
            sample_size=100,
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
        )
        config = SimpleNamespace(
            repeat_indices=[0],
            repeat_limit=None,
            balanced_samples_per_repeat=10,
            deployment_validation_samples_per_repeat=5,
            deployment_test_samples_per_repeat=5,
            api_replicates=5,
        )
        workload = _estimate_llm_workload(
            [spec], ["memory"], "balanced", config, SOURCE_BALANCED_5FOLD
        )
        self.assertEqual(workload["estimated_calls"], 50)
        self.assertGreaterEqual(workload["worst_case_http_attempts"], 50)
        self.assertGreater(workload["requests_per_minute"], 0)

    def test_prompt_defines_policy_labels_without_forensic_claim(self):
        prompt = build_system_prompt("minimal", "session_sequence")
        self.assertIn("policy_positive", prompt)
        self.assertIn("policy_negative", prompt)
        self.assertIn("not forensic flow ground truth", prompt)
        self.assertIn("all packets retained for the extracted record", prompt)
        self.assertNotIn("whole session", prompt.lower())
        self.assertNotIn("complete session", prompt.lower())

    def test_summary_separates_api_replicates_from_folds(self):
        rows = []
        for replicate in (0, 1):
            for packet_id, truth in ((1, 0), (2, 1)):
                rows.append(
                    {
                        "record_type": "test_prediction",
                        "experiment": "x",
                        "suite": "session_llm",
                        "feature_set": "minimal",
                        "sample_unit": "session_sequence",
                        "window_seconds": None,
                        "evaluation_mode": "balanced",
                        "split_mode": SOURCE_BALANCED_5FOLD,
                        "llm_context_mode": "memory",
                        "memory_n_examples": 2,
                        "memory_context_hash": "abc",
                        "memory_family_mode": "neutral",
                        "model": "fake",
                        "requested_model": "fake",
                        "run_id": "test",
                        "api_replicate_index": replicate,
                        "repeat_index": 0,
                        "fold_index": 0,
                        "packet_id": packet_id,
                        "ground_truth": truth,
                        "prediction": truth,
                        "positive_score": float(truth),
                        "malware_family": "X" if truth else "",
                        "latency_ms": 1.0,
                        "tokens": 1,
                        "test_support": {"support_0": 1, "support_1": 1},
                    }
                )
        rows[0]["model"] = None
        summarised = _summarise_llm_rows(rows, "x")
        summary = [
            row for row in summarised
            if row["record_type"] == "summary"
        ][0]
        self.assertEqual(summary["n_folds"], 1)
        self.assertEqual(summary["n_api_replicates"], 2)
        self.assertEqual(summary["n_fold_evaluations"], 2)
        self.assertEqual(summary["model"], "fake")
        self.assertEqual(summary["returned_model_ids"], ["fake"])
        self.assertNotIn("accuracy_ci95_low", summary)
        self.assertEqual(
            len(
                [
                    row
                    for row in summarised
                    if row["record_type"] == "api_replicate_metrics"
                ]
            ),
            2,
        )

    def test_api_replicates_reuse_inputs_but_have_distinct_indices(self):
        cohort, families = self._cohort()
        cohort["feature_set"] = "minimal"
        cohort["sample_unit"] = "session_sequence"
        cohort["window_seconds"] = None
        cohort["sequence_json"] = '{"feature_names":[],"segments":[]}'
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="test",
            evaluation_mode="balanced",
            cohort_filters={},
            eligibility={
                "source_domain": "mcfp",
                "database_extraction": {"fingerprint": "test-extraction"},
            },
            expected_families=families,
            random_state=7,
            minimum_test_support_per_class=1,
            minimum_validation_support_per_class=1,
        )

        class FakeClient:
            def __init__(
                self,
                provider="openai",
                openai_api_path="responses",
                label_vocabulary="legacy",
            ):
                self.label_vocabulary = label_vocabulary
                self.model = "fake-model"
                self.total_tokens = 0
                self.total_calls = 0
                self.total_http_attempts = 0

            def classify(self, _system, _user, max_tokens=256):
                self.total_calls += 1
                self.total_http_attempts += 1
                self.total_tokens += 1
                return {
                    "prediction": self.total_calls % 2,
                    "confidence": 0.75,
                    "reasoning": "test",
                    "tokens": 1,
                    "latency_ms": 1.0,
                    "raw_response": "{}",
                    "api_path": "fake",
                    "provider_request_id": f"request-{self.total_calls}",
                    "provider_model": self.model,
                    "queried_at_utc": "2026-01-01T00:00:00Z",
                }

        outputs = []
        with patch("src.session_experiments.LLMClient", FakeClient):
            for replicate in (0, 1):
                outputs.extend(
                    run_llm_session_experiment(
                        cohort,
                        manifest,
                        experiment_name="replicate_test",
                        provider="openai",
                        dry_run=False,
                        evaluation_mode="balanced",
                        allowed_repeat_indices={0},
                        balanced_samples_per_repeat=2,
                        api_replicate_index=replicate,
                        run_id="test",
                        summarise_results=False,
                    )
                )
        test_rows = [row for row in outputs if row["record_type"] == "test_prediction"]
        by_replicate = {
            replicate: sorted(
                row["packet_id"]
                for row in test_rows
                if row["api_replicate_index"] == replicate
            )
            for replicate in (0, 1)
        }
        self.assertEqual(by_replicate[0], by_replicate[1])
        self.assertTrue(by_replicate[0])

    def test_recovery_signature_binds_provider_request_semantics(self):
        spec = SessionDatasetSpec(
            sample_unit="session_sequence",
            feature_set="minimal",
            group_by="malware_type",
            sample_size=100,
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
        )
        run_config = SessionLLMRunConfig(
            budget_profile="test",
            result_label="test",
            feature_sets=["minimal"],
            sample_units=["session_sequence"],
            behavior_window_seconds=None,
            repeat_indices=[0],
            repeat_limit=None,
            balanced_samples_per_repeat=2,
            deployment_validation_samples_per_repeat=2,
            deployment_test_samples_per_repeat=2,
            max_calls=10,
            family_stratified_balanced=True,
            api_replicates=1,
            run_id="signature-test",
            memory_family_mode="neutral",
            openai_api_path="responses",
            provider_model="gpt-5.6-sol",
        )
        kwargs = {
            "provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "evaluation_mode": "balanced",
            "split_mode": SOURCE_BALANCED_5FOLD,
            "include_censored": False,
            "specs": [spec],
            "context_modes": ["memory"],
            "allowed_repeats": {0},
            "run_config": run_config,
        }
        signature, payload = _llm_recovery_signature(**kwargs)
        self.assertEqual(payload["recovery_schema_version"], 2)
        self.assertIn("configs/config.py", payload["code_sha256"])
        self.assertEqual(
            payload["request_semantics"]["openai_reasoning_effort"],
            LLM_CONFIG["openai_reasoning_effort"],
        )
        self.assertEqual(
            payload["request_semantics"]["anthropic_thinking"],
            {"type": "adaptive"},
        )
        with patch.dict(LLM_CONFIG, {"openai_reasoning_effort": "high"}):
            changed_signature, changed_payload = _llm_recovery_signature(**kwargs)
        self.assertNotEqual(signature, changed_signature)
        self.assertNotEqual(
            payload["llm_config_sha256"], changed_payload["llm_config_sha256"]
        )
        openrouter_config = SessionLLMRunConfig(
            **{
                **run_config.__dict__,
                "provider_model": "z-ai/glm-5.2:free",
            }
        )
        openrouter_kwargs = {
            **kwargs,
            "provider": "openrouter",
            "requested_model": "z-ai/glm-5.2:free",
            "run_config": openrouter_config,
        }
        _, openrouter_payload = _llm_recovery_signature(**openrouter_kwargs)
        self.assertEqual(
            openrouter_payload["request_semantics"]["openrouter_reasoning"],
            {"enabled": True},
        )
        self.assertEqual(openrouter_payload["provider_requests_per_minute"], 20.0)
        self.assertEqual(openrouter_payload["openrouter_transport_sdk"], "openai")
        self.assertEqual(
            openrouter_payload["request_semantics"][
                "openrouter_router_metadata"
            ],
            "enabled",
        )
        self.assertEqual(
            openrouter_payload["request_semantics"][
                "openrouter_response_cache"
            ],
            "false",
        )
        self.assertEqual(
            openrouter_payload["request_semantics"][
                "openrouter_free_max_planned_decisions"
            ],
            2,
        )

    def test_recovery_reuses_journaled_terminal_decisions_without_new_calls(self):
        cohort, families = self._cohort()
        cohort["feature_set"] = "minimal"
        cohort["sample_unit"] = "session_sequence"
        cohort["window_seconds"] = None
        cohort["sequence_json"] = '{"feature_names":[],"segments":[]}'
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="recovery-test",
            evaluation_mode="balanced",
            cohort_filters={},
            eligibility={
                "source_domain": "mcfp",
                "database_extraction": {"fingerprint": "test-extraction"},
            },
            expected_families=families,
            random_state=7,
            minimum_test_support_per_class=1,
            minimum_validation_support_per_class=1,
        )

        class RecordingClient:
            calls = 0

            def __init__(
                self,
                provider="openai",
                openai_api_path="responses",
                label_vocabulary="legacy",
            ):
                self.label_vocabulary = label_vocabulary
                self.model = "fake-model"
                self.total_tokens = 0
                self.total_calls = 0
                self.total_http_attempts = 0

            def classify(self, _system, _user, max_tokens=256):
                type(self).calls += 1
                self.total_calls += 1
                self.total_http_attempts += 1
                return {
                    "prediction": 0,
                    "confidence": 0.7,
                    "reasoning": "recorded",
                    "tokens": 1,
                    "latency_ms": 1.0,
                    "raw_response": "{}",
                    "api_path": "fake",
                    "provider_request_id": f"request-{type(self).calls}",
                    "provider_model": self.model,
                    "queried_at_utc": "2026-01-01T00:00:00Z",
                }

        class NoCallClient(RecordingClient):
            def classify(self, _system, _user, max_tokens=256):
                raise AssertionError("a recovered logical decision was re-queried")

        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "recovery.jsonl"
            _append_call_journal(
                journal,
                {
                    "record_type": "run_start",
                    "run_id": "recovery-run",
                    "run_signature": "fixed-signature",
                },
            )
            with patch("src.session_experiments.LLMClient", RecordingClient):
                first = run_llm_session_experiment(
                    cohort,
                    manifest,
                    experiment_name="recovery_experiment",
                    provider="openai",
                    dry_run=False,
                    evaluation_mode="balanced",
                    allowed_repeat_indices={0},
                    balanced_samples_per_repeat=2,
                    run_id="recovery-run",
                    call_journal_path=journal,
                    summarise_results=False,
                )
            self.assertEqual(RecordingClient.calls, 2)
            recovery = _load_llm_recovery_journal(
                journal,
                expected_run_id="recovery-run",
                expected_run_signature="fixed-signature",
            )
            event_count_before = len(journal.read_text(encoding="utf-8").splitlines())
            with patch("src.session_experiments.LLMClient", NoCallClient):
                second = run_llm_session_experiment(
                    cohort,
                    manifest,
                    experiment_name="recovery_experiment",
                    provider="openai",
                    dry_run=False,
                    evaluation_mode="balanced",
                    allowed_repeat_indices={0},
                    balanced_samples_per_repeat=2,
                    run_id="recovery-run",
                    call_journal_path=journal,
                    recovery_events=recovery,
                    summarise_results=False,
                )
            self.assertFalse(recovery)
            self.assertEqual(
                len(journal.read_text(encoding="utf-8").splitlines()),
                event_count_before,
            )
            first_test = [row for row in first if row["record_type"] == "test_prediction"]
            second_test = [row for row in second if row["record_type"] == "test_prediction"]
            self.assertEqual(
                [(row["packet_id"], row["prediction"]) for row in first_test],
                [(row["packet_id"], row["prediction"]) for row in second_test],
            )

    def test_recovery_removes_torn_tail_before_future_append(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "torn.jsonl"
            _append_call_journal(
                journal,
                {
                    "record_type": "run_start",
                    "run_id": "torn-run",
                    "run_signature": "torn-signature",
                },
            )
            with journal.open("a", encoding="utf-8") as handle:
                handle.write('{"record_type":"test_api_attempt"')
            recovered = _load_llm_recovery_journal(
                journal,
                expected_run_id="torn-run",
                expected_run_signature="torn-signature",
            )
            self.assertEqual(recovered, {})
            _append_call_journal(
                journal,
                {
                    "record_type": "test_api_attempt",
                    "run_id": "torn-run",
                    "experiment": "x",
                    "llm_context_mode": "memory",
                    "api_replicate_index": 0,
                    "fold_index": 0,
                    "packet_id": 1,
                },
            )
            recovered = _load_llm_recovery_journal(
                journal,
                expected_run_id="torn-run",
                expected_run_signature="torn-signature",
            )
            self.assertEqual(len(recovered), 1)

    def test_recovery_rejects_tampered_event_and_decision_digests(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "tampered.jsonl"

            def write_valid_journal() -> list[dict]:
                if journal.exists():
                    journal.unlink()
                _append_call_journal(
                    journal,
                    {
                        "record_type": "run_start",
                        "run_id": "tamper-run",
                        "run_signature": "tamper-signature",
                    },
                )
                _append_call_journal(
                    journal,
                    {
                        "record_type": "test_api_attempt",
                        "run_id": "tamper-run",
                        "experiment": "tamper-experiment",
                        "llm_context_mode": "blind",
                        "api_replicate_index": 0,
                        "fold_index": 0,
                        "packet_id": 101,
                    },
                )
                return [
                    json.loads(line)
                    for line in journal.read_text(encoding="utf-8").splitlines()
                ]

            events = write_valid_journal()
            events[-1]["journal_event_id"] = "corrupt"
            journal.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "identity digest"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="tamper-run",
                    expected_run_signature="tamper-signature",
                )

            events = write_valid_journal()
            # decision_key is intentionally outside journal_event_id so this
            # mutation reaches the independent logical-decision integrity gate.
            events[-1]["decision_key"] = "corrupt"
            journal.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "decision_key"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="tamper-run",
                    expected_run_signature="tamper-signature",
                )

    def test_recovery_requires_exact_write_ahead_wire_attempt_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "wire.jsonl"
            logical = {
                "record_type": "test_api_attempt",
                "run_id": "wire-run",
                "experiment": "wire-experiment",
                "llm_context_mode": "blind",
                "api_replicate_index": 0,
                "fold_index": 0,
                "packet_id": 101,
                "session_id": 101,
                "dataset_id": 1,
                "ground_truth": 0,
                "requested_provider": "openai",
                "requested_model": "gpt-test",
            }
            decision_key = _call_decision_key(logical)
            attempt_key = _wire_attempt_key(decision_key, 1)
            queried_at = "2026-01-01T00:00:00Z"
            started_wire = {
                "attempt_index": 1,
                "api_path": "openai_responses",
                "requested_provider": "openai",
                "requested_model": "gpt-test",
                "requested_max_output_tokens": 2048,
                "throttle_wait_seconds_before_attempt": 0.0,
                "queried_at_utc": queried_at,
            }
            completed_wire = {
                "attempt_index": 1,
                "status": "valid",
                "prediction": 0,
                "api_path": "openai_responses",
                "provider_request_id": "request-1",
                "provider_model": "gpt-test",
                "throttle_wait_seconds_before_attempt": 0.0,
                "queried_at_utc": queried_at,
            }

            def write_valid_journal() -> list[dict]:
                if journal.exists():
                    journal.unlink()
                _append_call_journal(
                    journal,
                    {
                        "record_type": "run_start",
                        "run_id": "wire-run",
                        "run_signature": "wire-signature",
                        "run_signature_payload": {
                            "wire_attempt_journal_schema_version": 1,
                        },
                    },
                )
                common = {
                    **logical,
                    "record_type": "wire_attempt_started",
                    "interrupted_record_type": "test_api_attempt",
                    "wire_attempt_schema_version": 1,
                    "decision_key": decision_key,
                    "attempt_index": 1,
                    "attempt_key": attempt_key,
                    "provider_request_id": None,
                    "queried_at_utc": queried_at,
                    "wire_attempt": started_wire,
                }
                _append_call_journal(journal, common)
                _append_call_journal(
                    journal,
                    {
                        **common,
                        "record_type": "wire_attempt_completed",
                        "provider_request_id": "request-1",
                        "wire_attempt": completed_wire,
                    },
                )
                _append_call_journal(
                    journal,
                    {**logical, "attempt_history": [completed_wire]},
                )
                return [
                    json.loads(line)
                    for line in journal.read_text(encoding="utf-8").splitlines()
                ]

            events = write_valid_journal()
            recovered = _load_llm_recovery_journal(
                journal,
                expected_run_id="wire-run",
                expected_run_signature="wire-signature",
            )
            self.assertEqual(set(recovered), {decision_key})

            # A durable start without completion is ambiguous: the provider may
            # have accepted the request before the process died.
            journal.write_text(
                "\n".join(json.dumps(event) for event in events[:2]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "unmatched wire attempt"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="wire-run",
                    expected_run_signature="wire-signature",
                )

            events = write_valid_journal()
            journal.write_text(
                "\n".join(json.dumps(event) for event in [events[0], *events[2:]])
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "completion without its start"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="wire-run",
                    expected_run_signature="wire-signature",
                )

            events = write_valid_journal()
            events[-1]["attempt_history"][0]["provider_request_id"] = "changed"
            journal.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "attempt_history"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="wire-run",
                    expected_run_signature="wire-signature",
                )

            events = write_valid_journal()
            journal.write_text(
                "\n".join(
                    json.dumps(event)
                    for event in [events[0], events[1], events[3], events[2]]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "precedes its wire completion"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="wire-run",
                    expected_run_signature="wire-signature",
                )

            interrupted_wire = {
                **completed_wire,
                "status": "execution_interruption",
                "prediction": -1,
                "provider_request_id": None,
                "provider_model": None,
                "provider_stop_reason": "quota_or_rate_limit",
            }

            def write_interrupted_journal() -> list[dict]:
                if journal.exists():
                    journal.unlink()
                _append_call_journal(
                    journal,
                    {
                        "record_type": "run_start",
                        "run_id": "wire-run",
                        "run_signature": "wire-signature",
                        "run_signature_payload": {
                            "wire_attempt_journal_schema_version": 1,
                        },
                    },
                )
                common = {
                    **logical,
                    "record_type": "wire_attempt_started",
                    "interrupted_record_type": "test_api_attempt",
                    "wire_attempt_schema_version": 1,
                    "decision_key": decision_key,
                    "attempt_index": 1,
                    "attempt_key": attempt_key,
                    "provider_request_id": None,
                    "queried_at_utc": queried_at,
                    "wire_attempt": started_wire,
                }
                _append_call_journal(journal, common)
                _append_call_journal(
                    journal,
                    {
                        **common,
                        "record_type": "wire_attempt_completed",
                        "wire_attempt": interrupted_wire,
                    },
                )
                _append_call_journal(
                    journal,
                    {
                        **logical,
                        "record_type": "execution_interruption",
                        "interrupted_record_type": "test_api_attempt",
                        "attempt_history": [interrupted_wire],
                    },
                )
                return [
                    json.loads(line)
                    for line in journal.read_text(encoding="utf-8").splitlines()
                ]

            interrupted_events = write_interrupted_journal()
            recovered = _load_llm_recovery_journal(
                journal,
                expected_run_id="wire-run",
                expected_run_signature="wire-signature",
            )
            self.assertEqual(set(recovered.interruptions), {decision_key})

            duplicate_interruption = [*interrupted_events, interrupted_events[-1]]
            journal.write_text(
                "\n".join(json.dumps(event) for event in duplicate_interruption)
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "strictly extend"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="wire-run",
                    expected_run_signature="wire-signature",
                )

            invalid_interruption = write_interrupted_journal()
            invalid_interruption[-1]["attempt_history"][-1]["status"] = "valid"
            journal.write_text(
                "\n".join(json.dumps(event) for event in invalid_interruption)
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "must end"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="wire-run",
                    expected_run_signature="wire-signature",
                )

            interrupted_events = write_interrupted_journal()
            journal.write_text(
                "\n".join(
                    json.dumps(event)
                    for event in [
                        interrupted_events[0],
                        interrupted_events[1],
                        interrupted_events[3],
                        interrupted_events[2],
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "precedes its wire completion"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="wire-run",
                    expected_run_signature="wire-signature",
                )

    def test_execution_interruption_is_durably_journaled_not_recovered(self):
        cohort, families = self._cohort()
        cohort["feature_set"] = "minimal"
        cohort["sample_unit"] = "session_sequence"
        cohort["window_seconds"] = None
        cohort["sequence_json"] = '{"feature_names":[],"segments":[]}'
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="interruption-test",
            evaluation_mode="balanced",
            cohort_filters={},
            eligibility={
                "source_domain": "mcfp",
                "database_extraction": {"fingerprint": "test-extraction"},
            },
            expected_families=families,
            random_state=7,
            minimum_test_support_per_class=1,
            minimum_validation_support_per_class=1,
        )

        class InterruptingClient:
            def __init__(
                self,
                provider="openrouter",
                openai_api_path="responses",
                label_vocabulary="legacy",
            ):
                self.label_vocabulary = label_vocabulary
                self.model = "z-ai/glm-5.2"
                self.total_tokens = 0
                self.total_calls = 0
                self.total_http_attempts = 1

            def classify(self, _system, _user, max_tokens=256):
                raise ProviderExecutionInterruption(
                    "OpenRouter quota, rate, or access policy interrupted the run",
                    attempt_history=[
                        {
                            "attempt_index": 1,
                            "status": "execution_interruption",
                            "error": "Workspace monthly budget exceeded",
                            "api_path": "openrouter_chat_completions",
                            "provider_model": None,
                            "provider_request_id": None,
                            "provider_stop_reason": "quota_or_rate_limit",
                            "raw_response": "",
                            "input_tokens": None,
                            "output_tokens": None,
                            "total_tokens": None,
                            "total_token_usage_available": False,
                            "input_output_token_split_available": False,
                            "request_latency_ms": 1.0,
                            "throttle_wait_seconds_before_attempt": 0.0,
                            "retry_backoff_seconds_after_attempt": 0.0,
                            "queried_at_utc": "2026-01-01T00:00:00Z",
                        }
                    ],
                )

        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "interrupted.jsonl"
            _append_call_journal(
                journal,
                {
                    "record_type": "run_start",
                    "run_id": "interrupted-run",
                    "run_signature": "interrupted-signature",
                },
            )
            with patch("src.session_experiments.LLMClient", InterruptingClient):
                with self.assertRaises(ProviderExecutionInterruption):
                    run_llm_session_experiment(
                        cohort,
                        manifest,
                        experiment_name="interruption_experiment",
                        provider="openrouter",
                        dry_run=False,
                        evaluation_mode="balanced",
                        allowed_repeat_indices={0},
                        balanced_samples_per_repeat=2,
                        run_id="interrupted-run",
                        call_journal_path=journal,
                        summarise_results=False,
                    )
            events = [
                json.loads(line)
                for line in journal.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(events), 2)
            interruption = events[-1]
            self.assertEqual(interruption["record_type"], "execution_interruption")
            self.assertEqual(
                interruption["interrupted_record_type"], "test_api_attempt"
            )
            self.assertEqual(
                interruption["attempt_history"][-1]["status"],
                "execution_interruption",
            )
            recovery = _load_llm_recovery_journal(
                journal,
                expected_run_id="interrupted-run",
                expected_run_signature="interrupted-signature",
            )
            self.assertEqual(recovery, {})
            self.assertEqual(len(recovery.interruptions), 1)

    def test_recovery_removes_torn_multibyte_utf8_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "torn-utf8.jsonl"
            _append_call_journal(
                journal,
                {
                    "record_type": "run_start",
                    "run_id": "utf8-run",
                    "run_signature": "utf8-signature",
                },
            )
            with journal.open("ab") as handle:
                handle.write(
                    b'{"record_type":"test_api_attempt","reasoning":"price '
                    b'\xe2\x82'
                )
            recovered = _load_llm_recovery_journal(
                journal,
                expected_run_id="utf8-run",
                expected_run_signature="utf8-signature",
            )
            self.assertEqual(recovered, {})
            self.assertTrue(journal.read_bytes().endswith(b"\n"))

    def test_invalid_deployment_calibration_uses_declared_fallback_and_journals(self):
        cohort, families = self._cohort()
        cohort["feature_set"] = "minimal"
        cohort["sample_unit"] = "session_sequence"
        cohort["window_seconds"] = None
        cohort["sequence_json"] = '{"feature_names":[],"segments":[]}'
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="journal-test",
            evaluation_mode="deployment",
            cohort_filters={},
            eligibility={
                "source_domain": "mcfp",
                "include_censored": False,
                "database_extraction": {"fingerprint": "test-extraction"},
            },
            expected_families=families,
            random_state=7,
            minimum_test_support_per_class=1,
            minimum_validation_support_per_class=1,
        )

        class InvalidSecondClient:
            def __init__(
                self,
                provider="openai",
                openai_api_path="responses",
                label_vocabulary="legacy",
            ):
                self.label_vocabulary = label_vocabulary
                self.model = "fake-model"
                self.total_tokens = 0
                self.total_calls = 0
                self.total_http_attempts = 0

            def classify(self, _system, _user, max_tokens=256):
                self.total_calls += 1
                self.total_http_attempts += 1
                valid = self.total_calls == 1
                return {
                    "prediction": 0 if valid else -1,
                    "confidence": 0.8 if valid else 0.0,
                    "reasoning": "test" if valid else "INVALID_STRUCTURED_RESPONSE",
                    "tokens": 1,
                    "latency_ms": 1.0,
                    "raw_response": "{}",
                    "api_path": "fake",
                    "provider_request_id": f"request-{self.total_calls}",
                    "provider_model": self.model,
                    "queried_at_utc": "2026-01-01T00:00:00Z",
                }

        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "calls.jsonl"
            with patch("src.session_experiments.LLMClient", InvalidSecondClient):
                rows = run_llm_session_experiment(
                    cohort,
                    manifest,
                    experiment_name="journal_failure",
                    provider="openai",
                    dry_run=False,
                    evaluation_mode="deployment",
                    allowed_repeat_indices={0},
                    deployment_validation_samples_per_repeat=2,
                    deployment_test_samples_per_repeat=2,
                    run_id="journal-test",
                    call_journal_path=journal,
                    summarise_results=False,
                )
            events = [
                json.loads(line)
                for line in journal.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(events), 4)
            self.assertEqual(
                {event["record_type"] for event in events},
                {"validation_api_attempt", "test_api_attempt"},
            )
            self.assertEqual(len({event["journal_event_id"] for event in events}), 4)
            validation_rows = [
                row for row in rows if row["record_type"] == "validation_prediction"
            ]
            self.assertEqual(len(validation_rows), 2)
            self.assertTrue(
                all(row["validation_invalid_count"] == 1 for row in validation_rows)
            )
            self.assertTrue(
                all(
                    row["calibration_status"]
                    == "fallback_insufficient_valid_calibration_classes"
                    for row in validation_rows
                )
            )

    def test_sqlite_snapshot_includes_committed_wal_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.db"
            snapshot = root / "snapshot.db"
            conn = sqlite3.connect(source)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE evidence (value INTEGER)")
            conn.execute("INSERT INTO evidence VALUES (7)")
            conn.commit()
            _snapshot_database(source, snapshot)
            frozen = sqlite3.connect(snapshot)
            try:
                self.assertEqual(
                    frozen.execute("SELECT value FROM evidence").fetchone()[0], 7
                )
                self.assertEqual(
                    frozen.execute("PRAGMA integrity_check").fetchone()[0], "ok"
                )
            finally:
                frozen.close()
                conn.close()

    def test_phase7_database_connection_can_be_frozen_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.db"
            writable = init_db(path)
            writable.close()
            frozen = get_db(path, read_only=True)
            try:
                with self.assertRaises(sqlite3.OperationalError):
                    frozen.execute(
                        "INSERT INTO datasets(name) VALUES (?)", ("forbidden",)
                    )
                frozen.execute("CREATE TEMP TABLE scratch(value INTEGER)")
                frozen.execute("INSERT INTO scratch VALUES (1)")
                self.assertEqual(
                    frozen.execute("SELECT value FROM scratch").fetchone()[0], 1
                )
            finally:
                frozen.close()

    def test_deployment_pairing_recalibrates_on_exact_llm_validation_ids(self):
        def row(packet_id, truth, score, record_type, *, algorithm=None):
            payload = {
                "record_type": record_type,
                "experiment": "variant_memory",
                "llm_context_mode": "memory",
                "api_replicate_index": 0,
                "feature_set": "minimal",
                "sample_unit": "session_sequence",
                "window_seconds": None,
                "evaluation_mode": "deployment",
                "split_mode": SOURCE_BALANCED_5FOLD,
                "fold_index": 0,
                "repeat_index": 0,
                "packet_id": packet_id,
                "session_id": packet_id + 100,
                "dataset_id": 1,
                "ground_truth": truth,
                "prediction": int(score >= 0.5),
                "positive_score": score,
                "manifest_hash": "manifest-1",
                "cohort_content_hash": "content-1",
                "database_extraction_fingerprint": "extraction-1",
                "model_input_content_hash": "input-1",
                "include_censored": False,
                "run_id": "llm-run",
            }
            if algorithm is not None:
                payload["algorithm"] = algorithm
            return payload

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local_path = root / "local.json"
            llm_path = root / "llm.json"
            output_path = root / "paired.json"
            local_rows = [
                row(1, 0, 0.1, "validation_prediction", algorithm="RF"),
                row(2, 1, 0.6, "validation_prediction", algorithm="RF"),
                row(3, 0, 0.2, "sample_prediction", algorithm="RF"),
                row(4, 1, 0.55, "sample_prediction", algorithm="RF"),
            ]
            llm_rows = [
                row(1, 0, 0.2, "validation_prediction"),
                row(2, 1, 0.8, "validation_prediction"),
                row(3, 0, 0.1, "test_prediction"),
                row(4, 1, 0.9, "test_prediction"),
            ]
            # An invalid LLM validation output must not change the primary
            # local threshold. It affects only the explicitly named
            # common-valid sensitivity calibration.
            llm_rows[0]["prediction"] = -1
            llm_rows[0]["calibration_included"] = False
            llm_rows[1]["calibration_included"] = True
            local_path.write_text(json.dumps(local_rows), encoding="utf-8")
            llm_path.write_text(json.dumps(llm_rows), encoding="utf-8")
            argv = [
                "compare_paired_local_llm.py",
                "--local",
                str(local_path),
                "--llm",
                str(llm_path),
                "--split-mode",
                SOURCE_BALANCED_5FOLD,
                "--evaluation-mode",
                "deployment",
                "--output",
                str(output_path),
            ]
            with patch.object(sys, "argv", argv), patch(
                "scripts.compare_paired_local_llm._required_local_algorithms",
                return_value={"RF"},
            ):
                paired_comparison_main()
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            decisions = payload["paired_decisions"]
            self.assertEqual(len(decisions), 2)
            self.assertTrue(
                all(
                    decision[
                        "local_selected_threshold_on_exact_llm_validation_subset"
                    ]
                    == 0.6
                    for decision in decisions
                )
            )
            positive = [d for d in decisions if d["ground_truth"] == 1][0]
            self.assertEqual(positive["local_prediction"], 0)
            self.assertEqual(
                positive["local_common_valid_validation_sensitivity_threshold"],
                0.5,
            )
            self.assertEqual(
                positive["local_common_valid_validation_sensitivity_prediction"],
                1,
            )
            self.assertEqual(
                positive["local_calibration_counts"],
                {
                    "planned_validation_count": 2,
                    "llm_valid_validation_count": 1,
                    "llm_invalid_validation_count": 1,
                },
            )

    def test_pairing_rejects_incomplete_algorithm_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def local_row(packet_id: int, algorithm: str) -> dict:
                return {
                    "record_type": "sample_prediction",
                    "experiment": "x",
                    "algorithm": algorithm,
                    "feature_set": "minimal",
                    "sample_unit": "session_sequence",
                    "window_seconds": None,
                    "evaluation_mode": "balanced",
                    "split_mode": SOURCE_BALANCED_5FOLD,
                    "fold_index": 0,
                    "packet_id": packet_id,
                    "session_id": packet_id,
                    "dataset_id": 1,
                    "ground_truth": 0,
                    "prediction": 0,
                    "positive_score": 0.1,
                    "manifest_hash": "m",
                    "cohort_content_hash": "c",
                    "database_extraction_fingerprint": "e",
                    "model_input_content_hash": "i",
                    "include_censored": False,
                }

            local_rows = [local_row(1, "RF"), local_row(2, "CART")]
            llm = dict(local_rows[0])
            llm.pop("algorithm")
            llm.update(
                {
                    "record_type": "test_prediction",
                    "llm_context_mode": "memory",
                    "api_replicate_index": 0,
                    "run_id": "r",
                }
            )
            local_path = root / "local.json"
            llm_path = root / "llm.json"
            local_path.write_text(json.dumps(local_rows), encoding="utf-8")
            llm_path.write_text(json.dumps([llm]), encoding="utf-8")
            argv = [
                "compare_paired_local_llm.py",
                "--local",
                str(local_path),
                "--llm",
                str(llm_path),
            ]
            with patch.object(sys, "argv", argv), patch(
                "scripts.compare_paired_local_llm._required_local_algorithms",
                return_value={"RF", "CART"},
            ):
                with self.assertRaisesRegex(RuntimeError, "complete local algorithm set"):
                    paired_comparison_main()

            with patch.object(sys, "argv", argv), patch(
                "scripts.compare_paired_local_llm._required_local_algorithms",
                return_value={"RF", "CART", "XGB"},
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "complete predeclared algorithm set"
                ):
                    paired_comparison_main()

    def test_pairing_retains_terminal_invalid_output_and_counts_it_wrong(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local_rows = []
            llm_rows = []
            for packet_id, truth in ((1, 0), (2, 1)):
                common = {
                    "experiment": "paired-invalid",
                    "feature_set": "minimal",
                    "sample_unit": "session_sequence",
                    "window_seconds": None,
                    "evaluation_mode": "balanced",
                    "split_mode": SOURCE_BALANCED_5FOLD,
                    "fold_index": 0,
                    "packet_id": packet_id,
                    "session_id": 100 + packet_id,
                    "dataset_id": 1,
                    "ground_truth": truth,
                    "manifest_hash": "manifest",
                    "cohort_content_hash": "cohort",
                    "database_extraction_fingerprint": "extraction",
                    "model_input_content_hash": "input",
                    "include_censored": False,
                }
                local_rows.append(
                    {
                        **common,
                        "record_type": "sample_prediction",
                        "algorithm": "RF",
                        "prediction": truth,
                        "positive_score": float(truth),
                    }
                )
                llm_rows.append(
                    {
                        **common,
                        "record_type": "test_prediction",
                        "prediction": -1 if packet_id == 1 else 1,
                        "positive_score": 0.0 if packet_id == 1 else 0.9,
                        "invalid_output_reason": (
                            "terminal schema failure" if packet_id == 1 else None
                        ),
                        "llm_context_mode": "memory",
                        "api_replicate_index": 0,
                        "run_id": "invalid-run",
                    }
                )
            local_path = root / "local.json"
            llm_path = root / "llm.json"
            output_path = root / "paired.json"
            local_path.write_text(json.dumps(local_rows), encoding="utf-8")
            llm_path.write_text(json.dumps(llm_rows), encoding="utf-8")
            argv = [
                "compare_paired_local_llm.py",
                "--local",
                str(local_path),
                "--llm",
                str(llm_path),
                "--output",
                str(output_path),
            ]
            with patch.object(sys, "argv", argv), patch(
                "scripts.compare_paired_local_llm._required_local_algorithms",
                return_value={"RF"},
            ):
                paired_comparison_main()
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            comparison = payload["comparisons"][0]
            self.assertEqual(comparison["llm_invalid_count"], 1)
            self.assertEqual(comparison["llm"]["accuracy"], 0.5)
            invalid = [
                row for row in payload["paired_decisions"] if not row["llm_output_valid"]
            ]
            self.assertEqual(len(invalid), 1)
            self.assertNotEqual(
                invalid[0]["llm_prediction_for_scoring"], invalid[0]["ground_truth"]
            )

    def test_pairing_rejects_cli_scope_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {
                "record_type": "sample_prediction",
                "experiment": "x",
                "algorithm": "RF",
                "feature_set": "minimal",
                "sample_unit": "session_sequence",
                "window_seconds": None,
                "evaluation_mode": "deployment",
                "split_mode": SOURCE_BALANCED_5FOLD,
                "fold_index": 0,
                "packet_id": 1,
                "session_id": 1,
                "dataset_id": 1,
                "ground_truth": 0,
                "prediction": 0,
                "positive_score": 0.1,
                "manifest_hash": "m",
                "cohort_content_hash": "c",
                "database_extraction_fingerprint": "e",
                "model_input_content_hash": "i",
                "include_censored": False,
            }
            local_path = root / "local.json"
            llm_path = root / "llm.json"
            local_path.write_text(json.dumps([base]), encoding="utf-8")
            llm = dict(base)
            llm.pop("algorithm")
            llm["record_type"] = "test_prediction"
            llm["llm_context_mode"] = "memory"
            llm["api_replicate_index"] = 0
            llm_path.write_text(json.dumps([llm]), encoding="utf-8")
            argv = [
                "compare_paired_local_llm.py",
                "--local",
                str(local_path),
                "--llm",
                str(llm_path),
                "--evaluation-mode",
                "balanced",
            ]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(RuntimeError, "comparison scope"):
                    paired_comparison_main()


if __name__ == "__main__":
    unittest.main()
