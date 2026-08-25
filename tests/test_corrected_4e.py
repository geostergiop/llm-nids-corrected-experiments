import json
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

import run_all
from src.llm_experiments import (
    LLMClient,
    ProviderExecutionInterruption,
    WireAttemptJournalError,
)
from scripts.analyze_corrected_4e import (
    _canonical_sha256,
    _journal_decision_digest,
    _journal_event_digest,
    _local_subset_metrics,
    _metrics,
    _validate_journal,
    _validate_provider,
    _validate_terminal_provenance,
    _wire_attempt_digest,
)
from src.session_dataset import (
    build_packet_prefix_samples,
    serialize_packet_prefix,
)
from src.session_experiments import (
    _build_llm_context_paired_differences,
    _build_local_paired_differences,
    _counterbalanced_prefix_order,
    _corrected_4e_specs,
    _deterministic_llm_decision_order,
    _estimate_llm_workload,
    _llm_recovery_signature,
    _resolve_llm_run_config,
)
from src.session_prompts import build_system_prompt, build_user_prompt
from src.session_splits import SOURCE_BALANCED_5FOLD


def _packet_frame(session_id: int = 10, n_packets: int = 6) -> pd.DataFrame:
    rows = []
    for index in range(n_packets):
        rows.append(
            {
                "packet_id": 1000 + index,
                "session_id": session_id,
                "dataset_id": 2,
                "packet_idx": index,
                "timestamp": 100.0 + index,
                "is_malicious": 1,
                "malware_family": "must_not_leak",
                "source_domain": "mcfp",
                "label_source": "test",
                "label_policy": "test",
                "is_right_censored": 0,
                "packet_size": float(50 + index),
                "payload_size": float(index),
                "payload_ratio": float(index / (50 + index)),
                "ratio_to_prev": 0.0 if index == 0 else float((50 + index) / (49 + index)),
                "time_diff": 0.0 if index == 0 else 1.0,
                "time_since_session_start": float(index),
            }
        )
    return pd.DataFrame(rows)


class Corrected4ETests(unittest.TestCase):
    @staticmethod
    def _bare_client(provider: str, transport, model: str) -> LLMClient:
        client = object.__new__(LLMClient)
        client.provider = provider
        client.openai_api_path = "responses"
        client.model = model
        client.label_vocabulary = "policy"
        client.client = transport
        client.total_tokens = 0
        client.total_calls = 0
        client.total_http_attempts = 0
        client._throttle_http_attempt = lambda: 0.0
        return client

    def test_wire_attempt_start_is_durable_before_call_and_completion_follows(self):
        events = []

        class Responses:
            calls = 0

            @classmethod
            def create(cls, **_kwargs):
                cls.calls += 1
                self.assertEqual([event[0] for event in events], ["wire_attempt_started"])
                return SimpleNamespace(
                    output_text=(
                        '{"classification":"policy_negative","confidence":0.8,'
                        '"reasoning":"valid"}'
                    ),
                    output=[],
                    usage=SimpleNamespace(input_tokens=2, output_tokens=3),
                    _request_id="req-1",
                    id="resp-1",
                    model="gpt-5.6-sol",
                    status="completed",
                )

        client = self._bare_client(
            "openai", SimpleNamespace(responses=Responses()), "gpt-5.6-sol"
        )
        result = client.classify(
            "system",
            "user",
            max_retries=1,
            wire_attempt_callback=lambda kind, record: events.append(
                (kind, dict(record))
            ),
        )
        self.assertEqual(result["prediction"], 0)
        self.assertEqual(
            [event[0] for event in events],
            ["wire_attempt_started", "wire_attempt_completed"],
        )
        self.assertEqual(events[1][1]["status"], "valid")
        self.assertEqual(events[1][1]["provider_request_id"], "req-1")

    def test_wire_start_fsync_failure_prevents_provider_call(self):
        class Responses:
            calls = 0

            @classmethod
            def create(cls, **_kwargs):
                cls.calls += 1
                raise AssertionError("provider call must not happen")

        client = self._bare_client(
            "openai", SimpleNamespace(responses=Responses()), "gpt-5.6-sol"
        )

        def fail_journal(_kind, _record):
            raise OSError("fsync failed")

        with self.assertRaisesRegex(WireAttemptJournalError, "fsync failed"):
            client.classify(
                "system",
                "user",
                max_retries=1,
                wire_attempt_callback=fail_journal,
            )
        self.assertEqual(Responses.calls, 0)
        self.assertEqual(client.total_http_attempts, 0)

    def test_direct_provider_limits_interrupt_without_detector_decision(self):
        class ProviderLimit(Exception):
            status_code = 429

        for provider, model in (
            ("openai", "gpt-5.6-sol"),
            ("anthropic", "claude-sonnet-5"),
        ):
            with self.subTest(provider=provider):
                class Endpoint:
                    @staticmethod
                    def create(**_kwargs):
                        raise ProviderLimit("rate limit: quota exhausted")

                transport = (
                    SimpleNamespace(responses=Endpoint())
                    if provider == "openai"
                    else SimpleNamespace(messages=Endpoint())
                )
                client = self._bare_client(provider, transport, model)
                events = []
                with self.assertRaises(ProviderExecutionInterruption) as caught:
                    client.classify(
                        "system",
                        "user",
                        max_retries=3,
                        wire_attempt_callback=lambda kind, record: events.append(
                            (kind, dict(record))
                        ),
                    )
                self.assertEqual(client.total_http_attempts, 1)
                self.assertEqual(
                    [event[0] for event in events],
                    ["wire_attempt_started", "wire_attempt_completed"],
                )
                self.assertEqual(events[-1][1]["status"], "execution_interruption")
                self.assertEqual(
                    caught.exception.attempt_history[-1]["status"],
                    "execution_interruption",
                )

    def test_raw_prefix_is_ordered_causal_and_omits_provenance(self):
        packets = _packet_frame(n_packets=6).sample(frac=1.0, random_state=7)
        encoded = serialize_packet_prefix(
            packets.iloc[:0].copy(),
            feature_set="minimal",
        )
        self.assertEqual(json.loads(encoded)["packets"], [])

        built = build_packet_prefix_samples(
            _packet_frame(n_packets=6),
            "minimal",
            prefix_packets=5,
            observation_policy="up_to_n_or_extracted_record_end",
        )
        row = built.iloc[0].to_dict()
        payload = json.loads(row["sequence_json"])
        self.assertEqual(payload["observed_packet_count"], 5)
        self.assertEqual([values[0] for values in payload["packets"]], [50, 51, 52, 53, 54])
        self.assertNotIn("extracted_record_ended_before_budget", payload)
        serialized = row["sequence_json"]
        for forbidden in (
            "must_not_leak",
            "dataset_id",
            "session_id",
            "is_malicious",
            "source_session_packet_count",
            "prefix_packets",
        ):
            self.assertNotIn(forbidden, serialized)

    def test_up_to_policy_records_saturation_without_padding(self):
        built = build_packet_prefix_samples(
            _packet_frame(n_packets=6),
            "minimal",
            prefix_packets=50,
            observation_policy="up_to_n_or_extracted_record_end",
        )
        row = built.iloc[0]
        self.assertEqual(int(row["observed_packet_count"]), 6)
        self.assertEqual(int(row["source_session_packet_count"]), 6)
        self.assertTrue(bool(row["extracted_record_ended_before_budget"]))
        self.assertEqual(len(json.loads(row["sequence_json"])["packets"]), 6)

    def test_strict_policy_does_not_masquerade_short_record_as_exact_n(self):
        built = build_packet_prefix_samples(
            _packet_frame(n_packets=6),
            "minimal",
            prefix_packets=10,
            observation_policy="first_n_packets",
        )
        self.assertTrue(built.empty)

    def test_prefix_prompt_is_neutral_and_not_complete_session_claim(self):
        row = build_packet_prefix_samples(
            _packet_frame(n_packets=6),
            "minimal",
            prefix_packets=10,
            observation_policy="up_to_n_or_extracted_record_end",
        ).iloc[0].to_dict()
        system_prompt = build_system_prompt("minimal", "packet_prefix")
        user_prompt = build_user_prompt(row)
        combined = (system_prompt + "\n" + user_prompt).lower()
        self.assertIn("earliest observed packet rows", combined)
        self.assertNotIn("complete session", combined)
        self.assertNotIn("must_not_leak", combined)
        self.assertNotIn("10-packet", combined)

    def test_corrected_profile_estimates_2400_logical_decisions(self):
        config = _resolve_llm_run_config(
            budget_profile="corrected_4e",
            feature_set=None,
            sample_unit=None,
            window_seconds=None,
            prefix_packets=None,
            prefix_observation_policy=None,
            repeat_indices=None,
            repeat_limit=None,
            samples_per_repeat=None,
            validation_samples_per_repeat=None,
            test_samples_per_repeat=None,
            max_calls=None,
            api_replicates=None,
            run_id="unit-test",
            memory_family_mode="neutral",
            openai_api_path="responses",
            provider="openai",
        )
        specs = _corrected_4e_specs("balanced", SOURCE_BALANCED_5FOLD, config)
        self.assertEqual([spec.prefix_packets for spec in specs], [5, 10, 20, 50])
        workload = _estimate_llm_workload(
            specs, ["blind"], "balanced", config, SOURCE_BALANCED_5FOLD
        )
        self.assertEqual(config.api_replicates, 3)
        self.assertEqual(config.balanced_parent_samples_per_repeat, 200)
        self.assertEqual(workload["estimated_calls"], 2400)

        bindings = [
            {
                "sample_unit": spec.sample_unit,
                "feature_set": spec.feature_set,
                "prefix_packets": spec.prefix_packets,
                "prefix_observation_policy": spec.prefix_observation_policy,
                "manifest_hash": f"manifest-{spec.prefix_packets}",
                "cohort_content_hash": "cohort",
                "model_input_content_hash": f"input-{spec.prefix_packets}",
                "database_extraction_fingerprint": "database",
            }
            for spec in specs
        ]
        signature, payload = _llm_recovery_signature(
            provider="openai",
            requested_model=config.provider_model,
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
            include_censored=False,
            specs=specs,
            context_modes=["blind"],
            allowed_repeats={0, 1, 2, 3, 4},
            run_config=config,
            manifest_bindings=bindings,
        )
        changed = [dict(binding) for binding in bindings]
        changed[0]["model_input_content_hash"] = "changed-input"
        changed_signature, changed_payload = _llm_recovery_signature(
            provider="openai",
            requested_model=config.provider_model,
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
            include_censored=False,
            specs=specs,
            context_modes=["blind"],
            allowed_repeats={0, 1, 2, 3, 4},
            run_config=config,
            manifest_bindings=changed,
        )
        self.assertNotEqual(signature, changed_signature)
        self.assertNotEqual(
            payload["manifest_bindings"], changed_payload["manifest_bindings"]
        )
        self.assertEqual(
            [
                row["prefix_packets"]
                for row in payload["prefix_execution_order_schedule"]
            ],
            [[5, 10, 50, 20], [10, 20, 5, 50], [20, 50, 10, 5]],
        )

        one_replicate = _resolve_llm_run_config(
            budget_profile="corrected_4e",
            feature_set=None,
            sample_unit=None,
            window_seconds=None,
            prefix_packets=None,
            prefix_observation_policy=None,
            repeat_indices=None,
            repeat_limit=None,
            samples_per_repeat=None,
            validation_samples_per_repeat=None,
            test_samples_per_repeat=None,
            max_calls=None,
            api_replicates=1,
            run_id="unit-test-one-replicate",
            memory_family_mode="neutral",
            openai_api_path="responses",
            provider="openai",
        )
        self.assertTrue(one_replicate.result_label.startswith("corrected_4e_custom_"))

    def test_prefix_and_decision_execution_orders_are_counterbalanced(self):
        config = _resolve_llm_run_config(
            budget_profile="corrected_4e",
            feature_set=None,
            sample_unit=None,
            window_seconds=None,
            prefix_packets=None,
            prefix_observation_policy=None,
            repeat_indices=None,
            repeat_limit=None,
            samples_per_repeat=None,
            validation_samples_per_repeat=None,
            test_samples_per_repeat=None,
            max_calls=None,
            api_replicates=None,
            run_id="order-test",
            memory_family_mode="neutral",
            openai_api_path="responses",
            provider="openai",
        )
        specs = _corrected_4e_specs("balanced", SOURCE_BALANCED_5FOLD, config)
        observed_orders = [
            [int(spec.prefix_packets) for spec in _counterbalanced_prefix_order(specs, rep)]
            for rep in range(3)
        ]
        self.assertEqual(
            observed_orders,
            [[5, 10, 50, 20], [10, 20, 5, 50], [20, 50, 10, 5]],
        )
        for prefix in (5, 10, 20, 50):
            self.assertEqual(
                len({order.index(prefix) for order in observed_orders}), 3
            )

        frame = pd.DataFrame(
            {
                "packet_id": list(range(100, 140)),
                "is_malicious": [0] * 20 + [1] * 20,
            }
        )
        ordered = _deterministic_llm_decision_order(
            frame, repeat_index=2, api_replicate_index=0
        )
        relabeled = frame.copy()
        relabeled["is_malicious"] = 1 - relabeled["is_malicious"]
        ordered_relabeled = _deterministic_llm_decision_order(
            relabeled, repeat_index=2, api_replicate_index=0
        )
        self.assertEqual(
            ordered["packet_id"].tolist(), ordered_relabeled["packet_id"].tolist()
        )
        self.assertEqual(ordered["decision_order_index"].tolist(), list(range(40)))
        self.assertEqual(ordered["decision_order_sha256"].nunique(), 1)

    def test_phase8_forces_isolated_corrected_protocol(self):
        with mock.patch.object(run_all, "run_phase_7") as phase7:
            run_all.run_phase_8(
                session_mode="llm",
                provider="openai",
                dry_run=True,
                session_run_id="test",
            )
        kwargs = phase7.call_args.kwargs
        self.assertEqual(kwargs["session_budget_profile"], "corrected_4e")
        self.assertEqual(kwargs["session_eval_mode"], "balanced")
        self.assertEqual(kwargs["session_llm_context"], "blind")
        self.assertEqual(kwargs["session_split_mode"], SOURCE_BALANCED_5FOLD)

    def test_invalid_outputs_remain_wrong_in_analysis_metrics(self):
        metrics = _metrics(
            [
                {"ground_truth": 0, "prediction": 0},
                {"ground_truth": 1, "prediction": -1},
            ]
        )
        self.assertEqual(metrics["invalid_count"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["policy_positive_recall"], 0.0)

    def test_single_class_changed_subset_does_not_invent_balanced_accuracy(self):
        negative_only = _metrics(
            [
                {"ground_truth": 0, "prediction": 0},
                {"ground_truth": 0, "prediction": 1},
            ]
        )
        self.assertEqual(negative_only["support_negative"], 2)
        self.assertEqual(negative_only["support_positive"], 0)
        self.assertEqual(negative_only["specificity"], 0.5)
        self.assertIsNone(negative_only["policy_positive_recall"])
        self.assertIsNone(negative_only["balanced_accuracy"])

        positive_only = _metrics(
            [{"ground_truth": 1, "prediction": 1}]
        )
        self.assertEqual(positive_only["support_negative"], 0)
        self.assertEqual(positive_only["support_positive"], 1)
        self.assertIsNone(positive_only["specificity"])
        self.assertEqual(positive_only["policy_positive_recall"], 1.0)
        self.assertIsNone(positive_only["balanced_accuracy"])

    def test_blind_prefix_cells_do_not_collide_in_context_summary(self):
        common = {
            "record_type": "test_prediction",
            "study": "corrected_4e_bounded_packet_observation",
            "feature_set": "minimal",
            "sample_unit": "packet_prefix",
            "window_seconds": None,
            "prefix_observation_policy": "up_to_n_or_extracted_record_end",
            "evaluation_mode": "balanced",
            "split_mode": SOURCE_BALANCED_5FOLD,
            "requested_provider": "openai",
            "requested_model": "gpt-test",
            "run_id": "prefix-context-test",
            "api_replicate_index": 0,
            "fold_index": 0,
            "packet_id": 101,
            "session_id": 101,
            "dataset_id": 1,
            "ground_truth": 1,
            "llm_context_mode": "blind",
            "prediction": 1,
        }
        rows = [
            {**common, "prefix_packets": 5},
            {**common, "prefix_packets": 10},
        ]
        self.assertEqual(_build_llm_context_paired_differences(rows), [])

    def test_local_algorithm_pairing_keeps_prefix_cells_separate(self):
        common = {
            "record_type": "repeat",
            "study": "corrected_4e_bounded_packet_observation",
            "feature_set": "minimal",
            "sample_unit": "packet_prefix",
            "window_seconds": None,
            "prefix_observation_policy": "up_to_n_or_extracted_record_end",
            "evaluation_mode": "balanced",
            "split_mode": SOURCE_BALANCED_5FOLD,
            "fold_index": 0,
            "accuracy": 0.75,
            "manifest_hash": "placeholder",
        }
        rows = []
        for prefix in (5, 10):
            manifest_hash = f"manifest-{prefix}"
            rows.extend(
                [
                    {
                        **common,
                        "prefix_packets": prefix,
                        "manifest_hash": manifest_hash,
                        "algorithm": "RF",
                    },
                    {
                        **common,
                        "prefix_packets": prefix,
                        "manifest_hash": manifest_hash,
                        "algorithm": "KNN",
                        "accuracy": 0.70,
                    },
                ]
            )
        paired = _build_local_paired_differences(rows)
        algorithm_rows = [
            row for row in paired if row.get("comparison_type") == "algorithm"
        ]
        self.assertEqual(len(algorithm_rows), 2)
        self.assertEqual(
            {int(row["prefix_packets"]) for row in algorithm_rows}, {5, 10}
        )

    def test_dedicated_analyzer_validates_complete_nested_prefix_matrix(self):
        rows = []
        system_prompt = "neutral system"
        execution_order = [5, 10, 50, 20]
        decision_ids = [101, 202]
        decision_order_hash = hashlib.sha256(
            json.dumps(decision_ids, separators=(",", ":")).encode()
        ).hexdigest()
        for prefix in (5, 10, 20, 50):
            for packet_id, truth, source_count in ((101, 0, 6), (202, 1, 60)):
                observed = min(prefix, source_count)
                payload = {
                    "observation": "ordered_initial_packet_rows",
                    "feature_set": "minimal",
                    "feature_names": [
                        "packet_size", "payload_size", "payload_ratio",
                        "ratio_to_prev", "time_diff",
                    ],
                    "observed_packet_count": observed,
                    "packets": [[float(index), 0.0, 0.0, 0.0, 0.0] for index in range(observed)],
                }
                encoded = json.dumps(payload, separators=(",", ":"))
                user_prompt = "header\nObserved packet rows: " + encoded + "\n"
                raw_response = json.dumps(
                    {
                        "classification": (
                            "policy_positive" if truth else "policy_negative"
                        ),
                        "confidence": 0.8,
                        "reasoning": "synthetic valid decision",
                    },
                    separators=(",", ":"),
                )
                attempt_history = [
                    {
                        "attempt_index": 1,
                        "status": "valid",
                        "prediction": truth,
                        "confidence": 0.8,
                        "reasoning": "synthetic valid decision",
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15,
                        "total_token_usage_available": True,
                        "input_output_token_split_available": True,
                        "request_latency_ms": 1.0,
                        "throttle_wait_seconds_before_attempt": 0.0,
                        "retry_backoff_seconds_after_attempt": 0.0,
                        "raw_response": raw_response,
                        "api_path": "openai_responses",
                        "provider_request_id": f"request-{prefix}-{packet_id}",
                        "provider_model": "gpt-test",
                        "provider_stop_reason": "completed",
                    }
                ]
                rows.append(
                    {
                        "record_type": "test_prediction",
                        "study": "corrected_4e_bounded_packet_observation",
                        "phase": 8,
                        "pipeline_phase": 8,
                        "engine_phase": 7,
                        "sample_unit": "packet_prefix",
                        "feature_set": "minimal",
                        "evaluation_mode": "balanced",
                        "split_mode": SOURCE_BALANCED_5FOLD,
                        "llm_context_mode": "blind",
                        "prefix_packets": prefix,
                        "prefix_observation_policy": "up_to_n_or_extracted_record_end",
                        "api_replicate_index": 0,
                        "prefix_execution_order": execution_order,
                        "prefix_execution_position": execution_order.index(prefix),
                        "decision_order_index": decision_ids.index(packet_id),
                        "decision_order_sha256": decision_order_hash,
                        "fold_index": 0,
                        "packet_id": packet_id,
                        "session_id": packet_id,
                        "dataset_id": 1,
                        "ground_truth": truth,
                        "prediction": truth,
                        "raw_prediction": truth,
                        "positive_score": 0.8 if truth else 0.2,
                        "selected_threshold": None,
                        "confidence": 0.8,
                        "reasoning": "synthetic valid decision",
                        "raw_response": raw_response,
                        "attempt_history": attempt_history,
                        "http_attempts_for_decision": 1,
                        "api_path": "openai_responses",
                        "provider_request_id": f"request-{prefix}-{packet_id}",
                        "model": "gpt-test",
                        "provider_stop_reason": "completed",
                        "requested_response_format": "json_schema",
                        "classification_label_vocabulary": "policy",
                        "requested_max_output_tokens": 2048,
                        "requested_requests_per_minute": 50.0,
                        "requested_reasoning_effort": "medium",
                        "requested_text_verbosity": "low",
                        "requested_anthropic_effort": None,
                        "requested_anthropic_thinking": None,
                        "requested_openrouter_reasoning": None,
                        "requested_openrouter_provider_preferences": None,
                        "requested_openrouter_base_url": None,
                        "requested_openrouter_router_metadata": None,
                        "requested_openrouter_response_cache": None,
                        "decision_known_input_tokens": 10,
                        "decision_known_output_tokens": 5,
                        "decision_known_total_tokens": 15,
                        "decision_total_token_usage_complete": True,
                        "decision_input_output_token_split_complete": True,
                        "decision_total_request_latency_ms": 1.0,
                        "decision_total_throttle_wait_seconds": 0.0,
                        "decision_total_retry_backoff_seconds": 0.0,
                        "decision_total_wall_latency_ms": 1.0,
                        "final_attempt_tokens": 15,
                        "final_attempt_latency_ms": 1.0,
                        "tokens": 15,
                        "decision_wall_latency_scope": (
                            "single_process_measured_or_component_lower_bound"
                        ),
                        "observed_packet_count": observed,
                        "source_session_packet_count": source_count,
                        "extracted_record_ended_before_budget": source_count < prefix,
                        "prefix_content_hash": hashlib.sha256(encoded.encode()).hexdigest(),
                        "system_prompt": system_prompt,
                        "system_prompt_hash": hashlib.sha256(system_prompt.encode()).hexdigest(),
                        "user_prompt": user_prompt,
                        "user_prompt_hash": hashlib.sha256(user_prompt.encode()).hexdigest(),
                        "manifest_hash": f"manifest-{prefix}",
                        "cohort_content_hash": "cohort",
                        "model_input_content_hash": f"input-{prefix}",
                        "partition_identity_hash": "partition-fold-0",
                        "database_extraction_fingerprint": "db-fingerprint",
                        "balanced_parent_subset_hash": "parent-fold-0",
                        "requested_provider": "openai",
                        "requested_model": "gpt-test",
                        "run_id": "run-test",
                    }
                )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            audit = _validate_provider(
                path,
                prefixes=(5, 10, 20, 50),
                expected_replicates=1,
                expected_per_fold=2,
                expected_folds=1,
            )
            malformed = [dict(row) for row in rows]
            malformed[0]["extracted_record_ended_before_budget"] = not bool(
                malformed[0]["extracted_record_ended_before_budget"]
            )
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "end flag"):
                _validate_provider(
                    path,
                    prefixes=(5, 10, 20, 50),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )
            malformed = [dict(row) for row in rows]
            malformed[0]["prefix_observation_policy"] = "first_n_packets"
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "observation policy"):
                _validate_provider(
                    path,
                    prefixes=(5, 10, 20, 50),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )
            malformed = json.loads(json.dumps(rows))
            saturated = next(
                row
                for row in malformed
                if int(row["prefix_packets"]) == 20
                and int(row["packet_id"]) == 101
            )
            saturated["user_prompt"] = "altered header\n" + saturated[
                "user_prompt"
            ].split("\n", 1)[1]
            saturated["user_prompt_hash"] = hashlib.sha256(
                saturated["user_prompt"].encode()
            ).hexdigest()
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "different prompt"):
                _validate_provider(
                    path,
                    prefixes=(5, 10, 20, 50),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )
            malformed = [dict(row) for row in rows]
            malformed[0]["decision_order_index"] = 1
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "decision order"):
                _validate_provider(
                    path,
                    prefixes=(5, 10, 20, 50),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )
            malformed = json.loads(json.dumps(rows))
            for row in malformed:
                row.update(
                    {
                        "prediction": -1,
                        "raw_prediction": -1,
                        "positive_score": None,
                        "confidence": 0.0,
                        "reasoning": "ERROR: synthetic request error",
                        "raw_response": "",
                        "model": None,
                        "provider_request_id": None,
                        "provider_stop_reason": "request_error",
                    }
                )
                row["attempt_history"] = [
                    {
                        "attempt_index": attempt_index,
                        "status": "request_error",
                        "error": "synthetic request error",
                        "input_tokens": None,
                        "output_tokens": None,
                        "total_tokens": None,
                        "total_token_usage_available": False,
                        "input_output_token_split_available": False,
                        "request_latency_ms": 1.0,
                        "throttle_wait_seconds_before_attempt": 0.0,
                        "retry_backoff_seconds_after_attempt": (
                            5.0 * attempt_index if attempt_index < 3 else 0.0
                        ),
                        "raw_response": "",
                        "api_path": "openai_responses",
                        "provider_request_id": None,
                        "provider_model": None,
                        "provider_stop_reason": "request_error",
                    }
                    for attempt_index in (1, 2, 3)
                ]
                row["http_attempts_for_decision"] = 3
                row["decision_known_input_tokens"] = 0
                row["decision_known_output_tokens"] = 0
                row["decision_known_total_tokens"] = 0
                row["decision_total_token_usage_complete"] = False
                row["decision_input_output_token_split_complete"] = False
                row["decision_total_request_latency_ms"] = 3.0
                row["decision_total_retry_backoff_seconds"] = 15.0
                row["decision_total_wall_latency_ms"] = 15003.0
                row["final_attempt_tokens"] = 0
                row["final_attempt_latency_ms"] = 1.0
                row["tokens"] = 0
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "terminal-invalid rate"):
                _validate_provider(
                    path,
                    prefixes=(5, 10, 20, 50),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )
            early_terminal = json.loads(json.dumps(malformed[0]))
            early_terminal["attempt_history"] = early_terminal[
                "attempt_history"
            ][:1]
            early_terminal["attempt_history"][0][
                "retry_backoff_seconds_after_attempt"
            ] = 0.0
            early_terminal["http_attempts_for_decision"] = 1
            early_terminal["decision_total_request_latency_ms"] = 1.0
            early_terminal["decision_total_retry_backoff_seconds"] = 0.0
            early_terminal["decision_total_wall_latency_ms"] = 1.0
            with self.assertRaisesRegex(RuntimeError, "three-attempt budget"):
                _validate_terminal_provenance(early_terminal)
        self.assertEqual(audit["n_terminal_decisions"], 8)
        self.assertEqual(audit["n_unique_sessions"], 2)
        self.assertEqual(len(audit["adjacent_prefix_transitions"]), 3)
        for transition in audit["adjacent_prefix_transitions"]:
            self.assertEqual(
                transition["changed_evidence_errors_corrected_count"]
                + transition["changed_evidence_correct_calls_reversed_count"]
                + transition["changed_evidence_correctness_unchanged_count"],
                transition["evidence_changed_count"],
            )
            self.assertEqual(
                transition["unchanged_evidence_errors_corrected_count"]
                + transition["unchanged_evidence_correct_calls_reversed_count"]
                + transition["unchanged_evidence_correctness_unchanged_count"],
                transition["evidence_unchanged_count"],
            )

    def test_local_prefix_comparison_rejects_stale_extraction(self):
        provider_row = {
            "record_type": "test_prediction",
            "prefix_packets": 5,
            "fold_index": 0,
            "packet_id": 101,
            "session_id": 101,
            "dataset_id": 1,
            "ground_truth": 1,
            "manifest_hash": "manifest-5",
            "cohort_content_hash": "cohort-5",
            "model_input_content_hash": "input-5",
            "prefix_content_hash": "prefix-5",
            "observed_packet_count": 5,
            "source_session_packet_count": 6,
            "extracted_record_ended_before_budget": False,
        }
        local_row = {
            **provider_row,
            "record_type": "sample_prediction",
            "study": "corrected_4e_bounded_packet_observation",
            "algorithm": "RF",
            "sample_unit": "packet_prefix",
            "feature_set": "minimal",
            "evaluation_mode": "balanced",
            "split_mode": SOURCE_BALANCED_5FOLD,
            "prefix_observation_policy": "up_to_n_or_extracted_record_end",
            "database_extraction_fingerprint": "stale-database",
            "prediction": 1,
        }
        provider_audit = {
            "artifact": "",
            "database_extraction_fingerprint": "current-database",
            "manifest_hash_by_prefix": {"5": "manifest-5"},
        }
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            provider_path = directory_path / "provider.json"
            local_path = directory_path / "local.json"
            provider_path.write_text(json.dumps([provider_row]), encoding="utf-8")
            local_path.write_text(json.dumps([local_row]), encoding="utf-8")
            provider_audit["artifact"] = str(provider_path)
            with self.assertRaisesRegex(RuntimeError, "different extractions"):
                _local_subset_metrics(local_path, provider_audit)

    def test_journal_is_bound_to_every_corrected_4e_terminal_decision(self):
        final_rows = [
            {
                "record_type": "test_prediction",
                "run_id": "journal-test",
                "study": "corrected_4e_bounded_packet_observation",
                "prefix_packets": 5,
                "prefix_observation_policy": "up_to_n_or_extracted_record_end",
                "llm_context_mode": "blind",
                "api_replicate_index": 0,
                "fold_index": 0,
                "packet_id": packet_id,
                "session_id": packet_id,
                "dataset_id": 1,
                "ground_truth": truth,
                "requested_provider": "openai",
                "requested_model": "gpt-test",
                "requested_requests_per_minute": 50.0,
                "attempt_history": [
                    {
                        "attempt_index": 1,
                        "status": "valid",
                        "api_path": "openai_responses",
                        "provider_request_id": f"req-{packet_id}-1",
                        "provider_model": "gpt-test",
                        "queried_at_utc": "2026-01-01T00:00:01Z",
                        "throttle_wait_seconds_before_attempt": 0.0,
                    }
                ],
            }
            for packet_id, truth in ((101, 0), (202, 1))
        ]
        final_rows[0]["attempt_history"] = [
            {
                "attempt_index": 1,
                "status": "execution_interruption",
                "provider_stop_reason": "quota_or_rate_limit",
                "api_path": "openai_responses",
                "provider_request_id": None,
                "provider_model": None,
                "queried_at_utc": "2026-01-01T00:00:01Z",
                "throttle_wait_seconds_before_attempt": 0.0,
            },
            {
                "attempt_index": 2,
                "status": "valid",
                "api_path": "openai_responses",
                "provider_request_id": "req-101-2",
                "provider_model": "gpt-test",
                "queried_at_utc": "2026-01-01T00:00:02Z",
                "throttle_wait_seconds_before_attempt": 0.0,
            },
        ]
        payload = {
            "recovery_schema_version": 2,
            "wire_attempt_journal_schema_version": 1,
            "provider": "openai",
            "requested_model": "gpt-test",
            "provider_model": "gpt-test",
            "evaluation_mode": "balanced",
            "split_mode": "source_balanced_5fold",
            "include_censored": False,
            "context_modes": ["blind"],
            "allowed_repeat_indices": [0],
            "budget_profile": "corrected_4e",
            "balanced_samples_per_repeat": 2,
            "balanced_parent_samples_per_repeat": 200,
            "packet_prefix_budgets": [5],
            "packet_prefix_observation_policy": (
                "up_to_n_or_extracted_record_end"
            ),
            "api_replicates": 1,
            "family_stratified_balanced": True,
            "memory_family_mode": "neutral",
            "openai_api_path": "responses",
            "decision_execution_order": (
                "outcome_blind_sha256_rank_v1_by_fold_and_api_replicate"
            ),
            "prefix_execution_order_schedule": [
                {"api_replicate_index": 0, "prefix_packets": [5]}
            ],
            "specs": [
                {
                    "sample_unit": "packet_prefix",
                    "feature_set": "minimal",
                    "evaluation_mode": "balanced",
                    "split_mode": "source_balanced_5fold",
                    "window_seconds": None,
                    "prefix_packets": 5,
                    "prefix_observation_policy": (
                        "up_to_n_or_extracted_record_end"
                    ),
                    "include_censored": False,
                    "allow_capped_sensitivity": False,
                }
            ],
            "manifest_bindings": [
                {
                    "sample_unit": "packet_prefix",
                    "feature_set": "minimal",
                    "prefix_packets": 5,
                    "prefix_observation_policy": (
                        "up_to_n_or_extracted_record_end"
                    ),
                    "manifest_hash": "manifest-5",
                    "cohort_content_hash": "cohort",
                    "model_input_content_hash": "input-5",
                    "database_extraction_fingerprint": "database",
                }
            ],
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
                "session_requested_max_tokens": 256,
                "configured_default_max_tokens": 512,
                "configured_legacy_temperature": 0.0,
                "retry_max": 3,
                "retry_delay_seconds": 5.0,
                "requests_per_minute": 50.0,
                "sdk_automatic_retries": 0,
                "openai_effective_temperature": None,
                "openai_sampling_parameters": "temperature_omitted",
                "openai_reasoning_effort": "medium",
                "openai_text_verbosity": "low",
                "openai_effective_max_output_tokens": 2048,
            },
            "llm_config_sha256": "config-hash",
            "code_sha256": {"code.py": "code-hash"},
            "provider_sdk_versions": {"openai": "1", "anthropic": "1"},
        }
        interruption = {
            **final_rows[0],
            "record_type": "execution_interruption",
            "interrupted_record_type": "test_api_attempt",
            "attempt_history": [final_rows[0]["attempt_history"][0]],
        }
        events = [
            {
                "record_type": "run_start",
                "run_id": "journal-test",
                "run_signature_payload": payload,
                "run_signature": _canonical_sha256(payload),
            }
        ]
        for row in final_rows:
            terminal = {**row, "record_type": "test_api_attempt"}
            decision_key = _journal_decision_digest(terminal)
            for attempt in row["attempt_history"]:
                attempt_index = int(attempt["attempt_index"])
                attempt_key = _wire_attempt_digest(decision_key, attempt_index)
                started_attempt = {
                    "attempt_index": attempt_index,
                    "api_path": "openai_responses",
                    "requested_provider": "openai",
                    "requested_model": "gpt-test",
                    "requested_max_output_tokens": 2048,
                    "throttle_wait_seconds_before_attempt": 0.0,
                    "queried_at_utc": attempt["queried_at_utc"],
                }
                common = {
                    **row,
                    "interrupted_record_type": "test_api_attempt",
                    "wire_attempt_schema_version": 1,
                    "decision_key": decision_key,
                    "attempt_index": attempt_index,
                    "attempt_key": attempt_key,
                }
                events.append(
                    {
                        **common,
                        "record_type": "wire_attempt_started",
                        "provider_request_id": None,
                        "wire_attempt": started_attempt,
                    }
                )
                events.append(
                    {
                        **common,
                        "record_type": "wire_attempt_completed",
                        "provider_request_id": attempt.get("provider_request_id"),
                        "wire_attempt": dict(attempt),
                    }
                )
                if (
                    row is final_rows[0]
                    and attempt["status"] == "execution_interruption"
                ):
                    events.append(interruption)
            terminal["decision_key"] = decision_key
            events.append(terminal)
        for event in events:
            if (
                event["record_type"] == "test_api_attempt"
                and not event.get("decision_key")
            ):
                event["decision_key"] = _journal_decision_digest(event)
            event["journal_event_id"] = _journal_event_digest(event)
        provider_audit = {
            "artifact": "",
            "run_id": "journal-test",
            "requested_provider": "openai",
            "requested_model": "gpt-test",
            "manifest_hash_by_prefix": {"5": "manifest-5"},
            "model_input_content_hash_by_prefix": {"5": "input-5"},
            "cohort_content_hash": "cohort",
            "database_extraction_fingerprint": "database",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "final.json"
            journal = root / "final.journal.jsonl"
            artifact.write_text(json.dumps(final_rows), encoding="utf-8")
            journal.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            provider_audit["artifact"] = str(artifact)
            audit = _validate_journal(
                journal,
                provider_audit,
                prefixes=(5,),
                expected_replicates=1,
                expected_per_fold=2,
                expected_folds=1,
            )
            self.assertEqual(audit["terminal_decision_count"], 2)
            self.assertEqual(audit["execution_interruption_event_count"], 1)
            self.assertEqual(audit["wire_attempt_start_count"], 3)
            self.assertEqual(audit["wire_attempt_completion_count"], 3)

            reordered_interruption = json.loads(json.dumps(events))
            interruption_index = next(
                index
                for index, event in enumerate(reordered_interruption)
                if event["record_type"] == "execution_interruption"
            )
            interruption_event = reordered_interruption.pop(interruption_index)
            first_completion_index = next(
                index
                for index, event in enumerate(reordered_interruption)
                if event["record_type"] == "wire_attempt_completed"
                and event["packet_id"] == 101
                and event["attempt_index"] == 1
            )
            reordered_interruption.insert(first_completion_index, interruption_event)
            journal.write_text(
                "\n".join(json.dumps(event) for event in reordered_interruption) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "precedes its wire completion"):
                _validate_journal(
                    journal,
                    provider_audit,
                    prefixes=(5,),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )

            reordered_terminal = json.loads(json.dumps(events))
            terminal_index = next(
                index
                for index, event in enumerate(reordered_terminal)
                if event["record_type"] == "test_api_attempt"
                and event["packet_id"] == 202
            )
            terminal_event = reordered_terminal.pop(terminal_index)
            completion_index = next(
                index
                for index, event in enumerate(reordered_terminal)
                if event["record_type"] == "wire_attempt_completed"
                and event["packet_id"] == 202
            )
            reordered_terminal.insert(completion_index, terminal_event)
            journal.write_text(
                "\n".join(json.dumps(event) for event in reordered_terminal) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "precedes its wire completion"):
                _validate_journal(
                    journal,
                    provider_audit,
                    prefixes=(5,),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )

            corrupt_interruption = json.loads(json.dumps(events))
            interruption_index = next(
                index
                for index, event in enumerate(corrupt_interruption)
                if event["record_type"] == "execution_interruption"
            )
            corrupt_interruption[interruption_index]["dataset_id"] = 99
            journal.write_text(
                "\n".join(json.dumps(event) for event in corrupt_interruption) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "interruption/final mismatch"):
                _validate_journal(
                    journal,
                    provider_audit,
                    prefixes=(5,),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )

            missing_start = [
                event
                for index, event in enumerate(events)
                if not (
                    index == 1 and event["record_type"] == "wire_attempt_started"
                )
            ]
            journal.write_text(
                "\n".join(json.dumps(event) for event in missing_start) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "completion lacks"):
                _validate_journal(
                    journal,
                    provider_audit,
                    prefixes=(5,),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )

            no_wire_events = [
                event
                for event in events
                if event["record_type"]
                not in {"wire_attempt_started", "wire_attempt_completed"}
            ]
            journal.write_text(
                "\n".join(json.dumps(event) for event in no_wire_events) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "wire completion"):
                _validate_journal(
                    journal,
                    provider_audit,
                    prefixes=(5,),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )

            corrupt = json.loads(json.dumps(events))
            corrupt[-1]["ground_truth"] = 0
            journal.write_text(
                "\n".join(json.dumps(event) for event in corrupt) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "journal/final mismatch"):
                _validate_journal(
                    journal,
                    provider_audit,
                    prefixes=(5,),
                    expected_replicates=1,
                    expected_per_fold=2,
                    expected_folds=1,
                )


if __name__ == "__main__":
    unittest.main()
