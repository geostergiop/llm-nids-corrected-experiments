#!/usr/bin/env python3
"""Crash-safe wire-journal tests for the Mercury three-replicate profile."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.session_dataset import SessionDatasetSpec
from src.session_experiments import (
    SessionLLMRunConfig,
    _append_call_journal,
    _llm_recovery_signature,
    _load_llm_recovery_journal,
    _manifest_recovery_binding,
    _requires_write_ahead_wire_journal,
    run_llm_session_experiment,
)
from src.session_splits import SOURCE_BALANCED_5FOLD, build_session_split_manifest


class _WireClientBase:
    calls = 0

    def __init__(
        self,
        provider: str = "openai",
        openai_api_path: str = "responses",
        label_vocabulary: str = "legacy",
    ) -> None:
        self.provider = provider
        self.openai_api_path = openai_api_path
        self.label_vocabulary = label_vocabulary
        self.model = "gpt-5.6-sol"
        self.total_tokens = 0
        self.total_calls = 0
        self.total_http_attempts = 0

    def _started_attempt(self, attempt_index: int) -> dict:
        return {
            "attempt_index": int(attempt_index),
            "api_path": "openai_responses",
            "requested_provider": "openai",
            "requested_model": self.model,
            "requested_max_output_tokens": 2048,
            "throttle_wait_seconds_before_attempt": 0.0,
            "queried_at_utc": "2026-08-23T00:00:00Z",
        }


class _CrashAfterStartClient(_WireClientBase):
    def classify(
        self,
        _system: str,
        _user: str,
        *,
        max_tokens: int = 256,
        wire_attempt_callback=None,
        prior_attempt_history=None,
    ) -> dict:
        del max_tokens, prior_attempt_history
        type(self).calls += 1
        self.total_http_attempts += 1
        wire_attempt_callback(
            "wire_attempt_started",
            self._started_attempt(1),
        )
        raise KeyboardInterrupt("synthetic crash after durable wire start")


class _CompletedWireClient(_WireClientBase):
    def classify(
        self,
        _system: str,
        _user: str,
        *,
        max_tokens: int = 256,
        wire_attempt_callback=None,
        prior_attempt_history=None,
    ) -> dict:
        del max_tokens
        prior = list(prior_attempt_history or [])
        type(self).calls += 1
        self.total_calls += 1
        self.total_http_attempts += 1
        attempt_index = len(prior) + 1
        started = self._started_attempt(attempt_index)
        wire_attempt_callback("wire_attempt_started", started)
        completed = {
            **started,
            "status": "valid",
            "prediction": 0,
            "confidence": 0.8,
            "reasoning": "synthetic valid response",
            "invalid_output_reason": None,
            "provider_request_id": f"request-{type(self).calls}",
            "provider_model": self.model,
            "provider_stop_reason": "completed",
            "input_tokens": 1,
            "output_tokens": 1,
            "total_tokens": 2,
            "request_latency_ms": 1.0,
            "retry_backoff_seconds_after_attempt": 0.0,
            "total_token_usage_available": True,
            "input_output_token_split_available": True,
            "raw_response": "{}",
        }
        wire_attempt_callback("wire_attempt_completed", completed)
        history = [*prior, completed]
        return {
            "prediction": 0,
            "confidence": 0.8,
            "reasoning": "synthetic valid response",
            "invalid_output_reason": None,
            "attempt_history": history,
            "tokens": 2,
            "latency_ms": 1.0,
            "raw_response": "{}",
            "api_path": "openai_responses",
            "provider_request_id": completed["provider_request_id"],
            "provider_model": self.model,
            "provider_stop_reason": "completed",
            "http_attempts_for_decision": len(history),
            "requested_max_output_tokens": 2048,
            "queried_at_utc": completed["queried_at_utc"],
        }


class _NoDuplicateCallClient(_WireClientBase):
    def classify(self, *_args, **_kwargs) -> dict:
        type(self).calls += 1
        raise AssertionError("a recovered Mercury decision was re-queried")


class MercuryThreeReplicateWireRecoveryTests(unittest.TestCase):
    @staticmethod
    def _cohort_and_manifest() -> tuple[pd.DataFrame, dict]:
        rows = []
        packet_id = 1
        families = [f"scenario-{index}" for index in range(1, 6)]
        for dataset_id, family in enumerate(families, start=1):
            for label in (0, 1):
                for _ in range(3):
                    rows.append(
                        {
                            "packet_id": packet_id,
                            "session_id": packet_id,
                            "dataset_id": dataset_id,
                            "is_malicious": label,
                            "malware_family": family if label else "",
                            "source_domain": "mcfp",
                            "label_policy": (
                                "mcfp_infected_host_and_time_boundary_v2"
                            ),
                            "feature_set": "mercury",
                            "sample_unit": "session_sequence",
                            "window_seconds": None,
                            "sequence_json": (
                                '{"feature_set":"mercury",'
                                '"feature_names":[],"segments":[]}'
                            ),
                        }
                    )
                    packet_id += 1
        cohort = pd.DataFrame(rows)
        manifest = build_session_split_manifest(
            cohort,
            split_mode=SOURCE_BALANCED_5FOLD,
            experiment_key="mercury-3rep-wire-test",
            evaluation_mode="balanced",
            cohort_filters={},
            eligibility={
                "source_domain": "mcfp",
                "database_extraction": {"fingerprint": "mercury3-test-db"},
            },
            expected_families=families,
            random_state=7,
            minimum_test_support_per_class=1,
            minimum_validation_support_per_class=1,
        )
        return cohort, manifest

    @staticmethod
    def _write_start(journal: Path, signature: str) -> None:
        _append_call_journal(
            journal,
            {
                "record_type": "run_start",
                "run_id": "mercury3-wire-run",
                "run_signature": signature,
                "run_signature_payload": {
                    "wire_attempt_journal_schema_version": 1,
                },
            },
        )

    @staticmethod
    def _run(
        cohort: pd.DataFrame,
        manifest: dict,
        journal: Path,
        *,
        recovery_events=None,
    ) -> list[dict]:
        return run_llm_session_experiment(
            cohort,
            manifest,
            experiment_name="mercury3_wire_experiment_blind",
            provider="openai",
            dry_run=False,
            evaluation_mode="balanced",
            llm_context_mode="blind",
            allowed_repeat_indices={0},
            balanced_samples_per_repeat=2,
            api_replicate_index=0,
            run_id="mercury3-wire-run",
            call_journal_path=journal,
            recovery_events=recovery_events,
            summarise_results=False,
            write_ahead_wire_journal=True,
        )

    def test_mercury_profile_declares_existing_wire_schema(self):
        self.assertTrue(
            _requires_write_ahead_wire_journal("paper_mercury_3rep")
        )
        self.assertTrue(_requires_write_ahead_wire_journal("corrected_4e"))
        self.assertFalse(_requires_write_ahead_wire_journal("paper_mercury"))

        spec = SessionDatasetSpec(
            sample_unit="session_sequence",
            feature_set="mercury",
            group_by="capture",
            sample_size=6000,
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
        )
        config = SessionLLMRunConfig(
            budget_profile="paper_mercury_3rep",
            result_label="paper_mercury_3rep",
            feature_sets=["mercury"],
            sample_units=["session_sequence"],
            behavior_window_seconds=[],
            repeat_indices=[0, 1, 2, 3, 4],
            repeat_limit=None,
            balanced_samples_per_repeat=200,
            deployment_validation_samples_per_repeat=0,
            deployment_test_samples_per_repeat=0,
            max_calls=6000,
            family_stratified_balanced=True,
            api_replicates=3,
            run_id="mercury3-signature-test",
            memory_family_mode="neutral",
            openai_api_path="responses",
            provider_model="gpt-5.6-sol",
        )
        binding = {
            "sample_unit": "session_sequence",
            "feature_set": "mercury",
            "prefix_packets": None,
            "prefix_observation_policy": None,
            "manifest_hash": "mercury-manifest",
            "cohort_content_hash": "mercury-cohort",
            "model_input_content_hash": "mercury-model-input",
            "database_extraction_fingerprint": "mercury-database",
        }
        signature, payload = _llm_recovery_signature(
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
            include_censored=False,
            specs=[spec],
            context_modes=["blind", "memory"],
            allowed_repeats={0, 1, 2, 3, 4},
            run_config=config,
            manifest_bindings=[binding],
        )
        self.assertEqual(payload["wire_attempt_journal_schema_version"], 1)
        self.assertEqual(payload["manifest_bindings"], [binding])

        drifted_binding = {
            **binding,
            "model_input_content_hash": "drifted-model-input",
        }
        drifted_signature, _drifted_payload = _llm_recovery_signature(
            provider="openai",
            requested_model="gpt-5.6-sol",
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
            include_censored=False,
            specs=[spec],
            context_modes=["blind", "memory"],
            allowed_repeats={0, 1, 2, 3, 4},
            run_config=config,
            manifest_bindings=[drifted_binding],
        )
        self.assertNotEqual(signature, drifted_signature)
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "run-start-only.jsonl"
            _append_call_journal(
                journal,
                {
                    "record_type": "run_start",
                    "run_id": config.run_id,
                    "run_signature": signature,
                    "run_signature_payload": payload,
                },
            )
            with self.assertRaisesRegex(RuntimeError, "Recovery configuration differs"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id=config.run_id,
                    expected_run_signature=drifted_signature,
                    expected_wire_attempt_journal_schema_version=1,
                )

            downgraded = Path(directory) / "downgraded-schema.jsonl"
            _append_call_journal(
                downgraded,
                {
                    "record_type": "run_start",
                    "run_id": config.run_id,
                    "run_signature": signature,
                    "run_signature_payload": {
                        **payload,
                        "wire_attempt_journal_schema_version": None,
                    },
                },
            )
            with self.assertRaisesRegex(RuntimeError, "required by the current"):
                _load_llm_recovery_journal(
                    downgraded,
                    expected_run_id=config.run_id,
                    expected_run_signature=signature,
                    expected_wire_attempt_journal_schema_version=1,
                )

        derived_binding = _manifest_recovery_binding(
            spec,
            {
                "manifest_hash": "mercury-manifest",
                "cohort_content_hash": "mercury-cohort",
                "model_input_content_hash": "mercury-model-input",
                "eligibility": {
                    "database_extraction": {"fingerprint": "mercury-database"}
                },
            },
        )
        self.assertEqual(derived_binding, binding)

    def test_crash_after_durable_start_blocks_resume_before_new_call(self):
        cohort, manifest = self._cohort_and_manifest()
        _CrashAfterStartClient.calls = 0
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "crash.jsonl"
            self._write_start(journal, "mercury3-wire-signature")
            with patch(
                "src.session_experiments.LLMClient", _CrashAfterStartClient
            ):
                with self.assertRaises(KeyboardInterrupt):
                    self._run(cohort, manifest, journal)
            self.assertEqual(_CrashAfterStartClient.calls, 1)

            with self.assertRaisesRegex(RuntimeError, "unmatched wire attempt"):
                _load_llm_recovery_journal(
                    journal,
                    expected_run_id="mercury3-wire-run",
                    expected_run_signature="mercury3-wire-signature",
                    expected_wire_attempt_journal_schema_version=1,
                )
            # Recovery validation failed before a replacement client could be
            # invoked; the ambiguous paid call is never duplicated.
            self.assertEqual(_CrashAfterStartClient.calls, 1)

    def test_complete_wire_journal_resumes_with_zero_duplicate_calls(self):
        cohort, manifest = self._cohort_and_manifest()
        _CompletedWireClient.calls = 0
        _NoDuplicateCallClient.calls = 0
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "complete.jsonl"
            self._write_start(journal, "mercury3-wire-signature")
            with patch(
                "src.session_experiments.LLMClient", _CompletedWireClient
            ):
                first = self._run(cohort, manifest, journal)
            self.assertEqual(_CompletedWireClient.calls, 2)

            recovery = _load_llm_recovery_journal(
                journal,
                expected_run_id="mercury3-wire-run",
                expected_run_signature="mercury3-wire-signature",
                expected_wire_attempt_journal_schema_version=1,
            )
            line_count = len(journal.read_text(encoding="utf-8").splitlines())
            with patch(
                "src.session_experiments.LLMClient", _NoDuplicateCallClient
            ):
                second = self._run(
                    cohort,
                    manifest,
                    journal,
                    recovery_events=recovery,
                )

            self.assertEqual(_NoDuplicateCallClient.calls, 0)
            self.assertFalse(recovery)
            self.assertEqual(
                len(journal.read_text(encoding="utf-8").splitlines()),
                line_count,
            )
            first_rows = [
                row for row in first if row.get("record_type") == "test_prediction"
            ]
            second_rows = [
                row for row in second if row.get("record_type") == "test_prediction"
            ]
            self.assertEqual(
                [(row["packet_id"], row["prediction"]) for row in first_rows],
                [(row["packet_id"], row["prediction"]) for row in second_rows],
            )


if __name__ == "__main__":
    unittest.main()
