#!/usr/bin/env python3
"""Provider-validator gates for the three-replicate Mercury protocol."""

from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from scripts.validate_and_compare_llm_providers import (
    _canonical_sha256,
    _journal_decision_key,
    _journal_event_id,
    _journal_wire_attempt_key,
    _require_expected_budget_profile_protocol,
    _resolve_expected_budget_profile,
    _validate_journal,
    _validate_provider,
    _validate_write_ahead_journal,
    _validate_write_ahead_manifest_binding,
    main,
)


class MercuryThreeReplicateProviderValidatorTests(unittest.TestCase):
    @staticmethod
    def _write_ahead_fixture() -> tuple[list[dict], dict[tuple, dict]]:
        frozen = {
            "run_id": "synthetic",
            "experiment": "session_sequence_mercury_balanced_memory",
            "llm_context_mode": "memory",
            "api_replicate_index": 0,
            "repeat_index": 0,
            "fold_index": 0,
            "split_mode": "source_balanced_5fold",
            "packet_id": 101,
            "session_id": 101,
            "dataset_id": 7,
            "ground_truth": 1,
            "manifest_hash": "manifest",
            "cohort_content_hash": "cohort",
            "model_input_content_hash": "model-input",
            "database_extraction_fingerprint": "database",
            "feature_set": "mercury",
            "sample_unit": "session_sequence",
            "evaluation_mode": "balanced",
            "memory_n_examples": 8,
            "memory_context_hash": "memory-hash",
            "memory_family_mode": "neutral",
            "system_prompt": "system",
            "user_prompt": "user",
            "system_prompt_hash": "system-hash",
            "user_prompt_hash": "user-hash",
            "requested_provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "study": "corrected_phase7",
            "prefix_packets": None,
            "prefix_observation_policy": None,
            "observed_packet_count": None,
            "source_session_packet_count": None,
            "extracted_record_ended_before_budget": None,
            "prefix_content_hash": None,
            "balanced_parent_subset_hash": None,
            "prefix_execution_order": None,
            "prefix_execution_position": None,
            "decision_order_index": None,
            "decision_order_sha256": None,
            "window_seconds": None,
        }
        first_attempt = {
            "attempt_index": 1,
            "api_path": "openai_responses",
            "requested_provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "requested_max_output_tokens": 2048,
            "throttle_wait_seconds_before_attempt": 0.0,
            "queried_at_utc": "2026-08-23T00:00:00Z",
            "status": "execution_interruption",
            "provider_request_id": None,
            "provider_model": None,
            "provider_stop_reason": "quota_or_rate_limit",
        }
        second_attempt = {
            "attempt_index": 2,
            "api_path": "openai_responses",
            "requested_provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "requested_max_output_tokens": 2048,
            "throttle_wait_seconds_before_attempt": 0.0,
            "queried_at_utc": "2026-08-23T00:01:00Z",
            "status": "valid",
            "provider_request_id": "request-2",
            "provider_model": "gpt-5.6-sol",
            "provider_stop_reason": "completed",
        }
        final = {
            **frozen,
            "record_type": "test_prediction",
            "attempt_history": [first_attempt, second_attempt],
            "requested_max_output_tokens": 2048,
            "prediction": 1,
        }
        terminal = {**final, "record_type": "test_api_attempt"}
        decision_key = _journal_decision_key(terminal)
        terminal["decision_key"] = decision_key
        events = [{"record_type": "run_start", "run_id": "synthetic"}]
        for attempt in (first_attempt, second_attempt):
            attempt_index = int(attempt["attempt_index"])
            common = {
                **frozen,
                "interrupted_record_type": "test_api_attempt",
                "wire_attempt_schema_version": 1,
                "decision_key": decision_key,
                "attempt_index": attempt_index,
                "attempt_key": _journal_wire_attempt_key(
                    decision_key, attempt_index
                ),
            }
            started_attempt = {
                field: attempt[field]
                for field in (
                    "attempt_index",
                    "api_path",
                    "requested_provider",
                    "requested_model",
                    "requested_max_output_tokens",
                    "throttle_wait_seconds_before_attempt",
                    "queried_at_utc",
                )
            }
            events.extend(
                [
                    {
                        **common,
                        "record_type": "wire_attempt_started",
                        "provider_request_id": None,
                        "wire_attempt": started_attempt,
                        "queried_at_utc": attempt["queried_at_utc"],
                    },
                    {
                        **common,
                        "record_type": "wire_attempt_completed",
                        "provider_request_id": attempt["provider_request_id"],
                        "wire_attempt": attempt,
                        "queried_at_utc": attempt["queried_at_utc"],
                    },
                ]
            )
            if attempt["status"] == "execution_interruption":
                events.append(
                    {
                        **frozen,
                        "record_type": "execution_interruption",
                        "interrupted_record_type": "test_api_attempt",
                        "attempt_history": [first_attempt],
                    }
                )
        events.append(terminal)
        for event in events:
            event["journal_event_id"] = _journal_event_id(event)
        key = (
            "test",
            "memory",
            0,
            "mercury",
            "session_sequence",
            None,
            "balanced",
            "source_balanced_5fold",
            0,
            101,
        )
        return events, {key: final}

    def test_profile_resolution_preserves_existing_defaults(self):
        self.assertEqual(
            _resolve_expected_budget_profile("minimal"),
            ("minimal", "paper_primary"),
        )
        self.assertEqual(
            _resolve_expected_budget_profile("mercury"),
            ("mercury", "paper_mercury"),
        )
        self.assertEqual(
            _resolve_expected_budget_profile(
                "mercury", "paper_mercury_3rep"
            ),
            ("mercury", "paper_mercury_3rep"),
        )
        with self.assertRaisesRegex(ValueError, "feature/profile mismatch"):
            _resolve_expected_budget_profile(
                "minimal", "paper_mercury_3rep"
            )

    def test_three_replicate_profile_requires_exact_matrix(self):
        exact = {
            "expected_feature_set": "mercury",
            "expected_budget_profile": "paper_mercury_3rep",
            "evaluation_mode": "balanced",
            "contexts": {"blind", "memory"},
            "api_replicates": 3,
            "folds": 5,
            "test_per_fold": 200,
            "validation_per_fold": 0,
        }
        _require_expected_budget_profile_protocol(**exact)
        rejected = {
            "expected_feature_set": "minimal",
            "evaluation_mode": "deployment",
            "contexts": {"blind"},
            "api_replicates": 5,
            "folds": 4,
            "test_per_fold": 199,
            "validation_per_fold": 1,
        }
        for field, value in rejected.items():
            with self.subTest(field=field):
                changed = dict(exact)
                changed[field] = value
                with self.assertRaisesRegex(ValueError, "exact balanced Mercury"):
                    _require_expected_budget_profile_protocol(**changed)

    def test_final_artifact_gate_cannot_relax_profile_dimensions(self):
        arguments = {
            "provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "evaluation_mode": "balanced",
            "contexts": {"blind", "memory"},
            "api_replicates": 3,
            "folds": 5,
            "test_per_fold": 200,
            "validation_per_fold": 0,
            "expected_feature_set": "mercury",
            "expected_budget_profile": "paper_mercury_3rep",
        }
        with self.assertRaisesRegex(RuntimeError, "no test predictions"):
            _validate_provider([], **arguments)
        arguments["api_replicates"] = 5
        with self.assertRaisesRegex(ValueError, "paper_mercury_3rep"):
            _validate_provider([], **arguments)

        # The established Mercury name remains bound to its five-replicate
        # publication matrix rather than accepting a truncated artifact.
        arguments.update(
            api_replicates=5,
            folds=5,
            test_per_fold=200,
            expected_budget_profile="paper_mercury",
        )
        with self.assertRaisesRegex(RuntimeError, "no test predictions"):
            _validate_provider([], **arguments)
        arguments["api_replicates"] = 2
        with self.assertRaisesRegex(ValueError, "paper_mercury validator"):
            _validate_provider([], **arguments)

    def test_journal_must_claim_three_replicate_budget_profile(self):
        signature_payload = {
            "recovery_schema_version": 2,
            "provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "evaluation_mode": "balanced",
            "budget_profile": "paper_mercury",
            "api_replicates": 3,
            "family_stratified_balanced": True,
            "memory_family_mode": "neutral",
            "openai_api_path": "responses",
            "context_execution_order": (
                "counterbalanced_by_api_replicate: even=configured_order, "
                "odd=reversed_order"
            ),
        }
        events = [
            {
                "record_type": "run_start",
                "run_id": "synthetic",
                "run_signature_payload": signature_payload,
                "run_signature": _canonical_sha256(signature_payload),
            }
        ]
        with self.assertRaisesRegex(
            RuntimeError, "signature mismatch for budget_profile"
        ):
            _validate_journal(
                events,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=3,
                test_index={},
                validation_index={},
                expected_run_id="synthetic",
                expected_feature_set="mercury",
                expected_budget_profile="paper_mercury_3rep",
                expected_folds=5,
                expected_test_per_fold=200,
                expected_validation_per_fold=0,
            )

    def test_three_replicate_journal_requires_signed_write_ahead_schema(self):
        signature_payload = {
            "recovery_schema_version": 2,
            "provider": "openai",
            "requested_model": "gpt-5.6-sol",
            "evaluation_mode": "balanced",
            "budget_profile": "paper_mercury_3rep",
            "api_replicates": 3,
            "family_stratified_balanced": True,
            "memory_family_mode": "neutral",
            "openai_api_path": "responses",
            "context_execution_order": (
                "counterbalanced_by_api_replicate: even=configured_order, "
                "odd=reversed_order"
            ),
        }
        events = [
            {
                "record_type": "run_start",
                "run_id": "synthetic",
                "run_signature_payload": signature_payload,
                "run_signature": _canonical_sha256(signature_payload),
            }
        ]
        with self.assertRaisesRegex(RuntimeError, "signed write-ahead"):
            _validate_journal(
                events,
                provider="openai",
                requested_model="gpt-5.6-sol",
                evaluation_mode="balanced",
                contexts={"blind", "memory"},
                api_replicates=3,
                test_index={},
                validation_index={},
                expected_run_id="synthetic",
                expected_feature_set="mercury",
                expected_budget_profile="paper_mercury_3rep",
                expected_folds=5,
                expected_test_per_fold=200,
                expected_validation_per_fold=0,
            )

    def test_write_ahead_audit_covers_resume_and_rejects_tampering(self):
        events, final_by_stage = self._write_ahead_fixture()
        audit = _validate_write_ahead_journal(
            events,
            final_by_stage=final_by_stage,
            provider="openai",
            requested_model="gpt-5.6-sol",
            expected_run_id="synthetic",
        )
        self.assertEqual(audit["terminal_decision_count"], 1)
        self.assertEqual(audit["wire_attempt_start_count"], 2)
        self.assertEqual(audit["wire_attempt_completion_count"], 2)
        self.assertEqual(audit["execution_interruption_event_count"], 1)

        missing_start, final_by_stage = self._write_ahead_fixture()
        del missing_start[1]
        with self.assertRaisesRegex(RuntimeError, "completion lacks"):
            _validate_write_ahead_journal(
                missing_start,
                final_by_stage=final_by_stage,
                provider="openai",
                requested_model="gpt-5.6-sol",
                expected_run_id="synthetic",
            )

        reordered, final_by_stage = self._write_ahead_fixture()
        terminal = reordered.pop()
        reordered.insert(-1, terminal)
        with self.assertRaisesRegex(RuntimeError, "precedes its wire completion"):
            _validate_write_ahead_journal(
                reordered,
                final_by_stage=final_by_stage,
                provider="openai",
                requested_model="gpt-5.6-sol",
                expected_run_id="synthetic",
            )

        tampered, final_by_stage = self._write_ahead_fixture()
        interruption = next(
            event
            for event in tampered
            if event["record_type"] == "execution_interruption"
        )
        interruption["dataset_id"] = 99
        interruption["journal_event_id"] = _journal_event_id(interruption)
        with self.assertRaisesRegex(RuntimeError, "interruption/final mismatch"):
            _validate_write_ahead_journal(
                tampered,
                final_by_stage=final_by_stage,
                provider="openai",
                requested_model="gpt-5.6-sol",
                expected_run_id="synthetic",
            )

    def test_write_ahead_manifest_binding_matches_final_provenance(self):
        _events, final_by_stage = self._write_ahead_fixture()
        binding = {
            "sample_unit": "session_sequence",
            "feature_set": "mercury",
            "prefix_packets": None,
            "prefix_observation_policy": None,
            "manifest_hash": "manifest",
            "cohort_content_hash": "cohort",
            "model_input_content_hash": "model-input",
            "database_extraction_fingerprint": "database",
        }
        self.assertEqual(
            _validate_write_ahead_manifest_binding(
                {"manifest_bindings": [binding]},
                final_by_stage=final_by_stage,
                provider="openai",
            ),
            binding,
        )
        tampered = {**binding, "cohort_content_hash": "foreign"}
        with self.assertRaisesRegex(RuntimeError, "differs from the final"):
            _validate_write_ahead_manifest_binding(
                {"manifest_bindings": [tampered]},
                final_by_stage=final_by_stage,
                provider="openai",
            )

    def test_cli_rejects_relaxed_three_replicate_profile_before_loading(self):
        argv = [
            "validate_and_compare_llm_providers.py",
            "--openai",
            "/does/not/exist.json",
            "--evaluation-mode",
            "balanced",
            "--expected-feature-set",
            "mercury",
            "--expected-budget-profile",
            "paper_mercury_3rep",
            "--expected-api-replicates",
            "5",
            "--output",
            "/does/not/matter.json",
        ]
        with patch.object(sys, "argv", argv):
            with self.assertRaisesRegex(ValueError, "paper_mercury_3rep"):
                main()

    def test_cli_default_mercury_profile_is_still_immutable(self):
        argv = [
            "validate_and_compare_llm_providers.py",
            "--openai",
            "/does/not/exist.json",
            "--evaluation-mode",
            "balanced",
            "--expected-feature-set",
            "mercury",
            "--expected-api-replicates",
            "2",
            "--output",
            "/does/not/matter.json",
        ]
        with patch.object(sys, "argv", argv):
            with self.assertRaisesRegex(ValueError, "paper_mercury validator"):
                main()


if __name__ == "__main__":
    unittest.main()
