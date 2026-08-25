from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from scripts.analyze_tuple_common_support import _analyse_rows
from scripts.validate_cross_feature_llm_pairing import (
    _index_artifact,
    _validate_cross_feature_pair,
)
from src.session_experiments import (
    _require_paper_mercury_protocol,
    _resolve_llm_run_config,
)
from src.session_dataset import serialize_packet_prefix
from src.session_splits import SOURCE_BALANCED_5FOLD
from run_all import run_phase_8


class MercuryExtensionTests(unittest.TestCase):
    def test_phase8_cli_rejects_mercury_instead_of_overwriting_request(self):
        with patch("run_all.run_phase_7") as runner:
            with self.assertRaisesRegex(ValueError, "restricted.*minimal"):
                run_phase_8(
                    session_mode="llm",
                    session_feature_set="mercury",
                    session_sample_unit=None,
                )
            runner.assert_not_called()

    def test_phase8_cli_rejects_foreign_sample_unit(self):
        with patch("run_all.run_phase_7") as runner:
            with self.assertRaisesRegex(ValueError, "packet_prefix"):
                run_phase_8(
                    session_mode="llm",
                    session_feature_set="minimal",
                    session_sample_unit="session_sequence",
                )
            runner.assert_not_called()

    def test_phase8_rejects_full_record_dependent_mercury_prefix(self):
        with self.assertRaisesRegex(ValueError, "restricted to feature_set=minimal"):
            serialize_packet_prefix(pd.DataFrame(), feature_set="mercury")

    def test_paper_mercury_profile_is_exact_balanced_matrix(self):
        config = _resolve_llm_run_config(
            budget_profile="paper_mercury",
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
            run_id="mercury_test",
            memory_family_mode="neutral",
            openai_api_path="responses",
            provider="openai",
            model_override=None,
        )
        self.assertEqual(config.result_label, "paper_mercury")
        self.assertEqual(config.feature_sets, ["mercury"])
        self.assertEqual(config.sample_units, ["session_sequence"])
        self.assertEqual(config.repeat_indices, [0, 1, 2, 3, 4])
        self.assertEqual(config.api_replicates, 5)
        self.assertEqual(config.balanced_samples_per_repeat, 200)
        self.assertEqual(config.deployment_validation_samples_per_repeat, 0)
        self.assertEqual(config.deployment_test_samples_per_repeat, 0)
        self.assertEqual(config.max_calls, 10000)
        with self.assertRaisesRegex(ValueError, "deployment mode is not part"):
            _require_paper_mercury_protocol(
                config,
                evaluation_mode="deployment",
                split_mode=SOURCE_BALANCED_5FOLD,
                include_censored=False,
                allow_capped_sensitivity=False,
                context_modes=["blind", "memory"],
                run_llm=True,
            )
        with self.assertRaisesRegex(ValueError, "context both"):
            _require_paper_mercury_protocol(
                config,
                evaluation_mode="balanced",
                split_mode=SOURCE_BALANCED_5FOLD,
                include_censored=False,
                allow_capped_sensitivity=False,
                context_modes=["blind"],
                run_llm=True,
            )

    def test_paper_mercury_rejects_dimension_and_budget_overrides(self):
        common = {
            "budget_profile": "paper_mercury",
            "sample_unit": None,
            "window_seconds": None,
            "prefix_packets": None,
            "prefix_observation_policy": None,
            "repeat_indices": None,
            "repeat_limit": None,
            "samples_per_repeat": None,
            "validation_samples_per_repeat": None,
            "test_samples_per_repeat": None,
            "max_calls": None,
            "api_replicates": None,
            "run_id": "mercury_override_test",
            "memory_family_mode": "neutral",
            "openai_api_path": "responses",
            "provider": "openai",
            "model_override": None,
        }
        with self.assertRaisesRegex(ValueError, "does not accept.*feature_set"):
            _resolve_llm_run_config(feature_set="minimal", **common)
        with self.assertRaisesRegex(ValueError, "exactly 5 API replicates"):
            _resolve_llm_run_config(
                feature_set=None,
                **{**common, "api_replicates": 1},
            )
        with self.assertRaisesRegex(ValueError, "does not accept.*max_calls"):
            _resolve_llm_run_config(
                feature_set=None,
                **{**common, "max_calls": 20000},
            )

    @staticmethod
    def _sensitivity_rows(feature_set: str) -> list[dict]:
        rows = []
        for index, truth in enumerate((0, 1)):
            rows.append(
                {
                    "algorithm": "RF",
                    "requested_provider": "openai",
                    "requested_model": "gpt-5.6-sol",
                    "llm_experiment": "mercury",
                    "llm_context_mode": "memory",
                    "api_replicate_index": 0,
                    "fold_index": 0,
                    "session_id": index + 1,
                    "dataset_id": 1,
                    "feature_set": feature_set,
                    "sample_unit": "session_sequence",
                    "window_seconds": None,
                    "evaluation_mode": "balanced",
                    "split_mode": SOURCE_BALANCED_5FOLD,
                    "ground_truth": truth,
                    "local_prediction": truth,
                    "llm_prediction_for_scoring": truth,
                    "network_tuple_sha256": f"tuple-{index}",
                    "network_sequence_sha256": f"sequence-{index}",
                    "protocol": "tcp",
                    "src_port": 49152,
                    "dst_port": 443,
                    "mercury_service_port": 443,
                    "session_is_encrypted": 1,
                    "natural_pcap_eof_edge": False,
                }
            )
        return rows

    def test_tuple_analysis_requires_declared_mercury_scope(self):
        rows = self._sensitivity_rows("mercury")
        analysis = _analyse_rows(rows, expected_feature_set="mercury")
        self.assertEqual(len(analysis["per_fold_primary"]), 1)
        common_support = analysis["per_fold_primary"][0]["common_support"]
        self.assertEqual(common_support["protocol_mercury_service_port"]["n_rows"], 2)
        self.assertIn("protocol_directional_dst_port", common_support)
        with self.assertRaisesRegex(RuntimeError, "expected=.*minimal"):
            _analyse_rows(rows, expected_feature_set="minimal")

    @staticmethod
    def _provider_rows(feature_set: str) -> list[dict]:
        rows = []
        for context in ("blind", "memory"):
            for replicate in (0, 1):
                for fold in (0, 1):
                    for within_fold, truth in ((0, 0), (1, 1)):
                        session_id = 1000 + fold * 10 + within_fold
                        rows.append(
                            {
                                "record_type": "test_prediction",
                                "feature_set": feature_set,
                                "sample_unit": "session_sequence",
                                "window_seconds": None,
                                "evaluation_mode": "balanced",
                                "split_mode": SOURCE_BALANCED_5FOLD,
                                "llm_context_mode": context,
                                "api_replicate_index": replicate,
                                "fold_index": fold,
                                "packet_id": session_id,
                                "session_id": session_id,
                                "dataset_id": fold + 1,
                                "ground_truth": truth,
                                "prediction": truth,
                                "requested_provider": "openai",
                                "requested_model": "gpt-5.6-sol",
                                "run_id": f"{feature_set}-run",
                                "held_out_scenario_metadata_name": f"capture-{fold}",
                                "partition_identity_hash": f"partition-{fold}",
                                "cohort_content_hash": "shared-cohort",
                                "database_extraction_fingerprint": "shared-database",
                                "manifest_hash": f"{feature_set}-manifest",
                                "model_input_content_hash": f"{feature_set}-input",
                            }
                        )
        return rows

    def test_cross_feature_pairing_binds_exact_frozen_decisions(self):
        minimal, minimal_audit = _index_artifact(
            self._provider_rows("minimal"),
            expected_feature_set="minimal",
            expected_provider="openai",
            expected_model="gpt-5.6-sol",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=2,
            test_per_fold=2,
        )
        mercury, mercury_audit = _index_artifact(
            self._provider_rows("mercury"),
            expected_feature_set="mercury",
            expected_provider="openai",
            expected_model="gpt-5.6-sol",
            contexts={"blind", "memory"},
            api_replicates=2,
            folds=2,
            test_per_fold=2,
        )
        self.assertEqual(minimal_audit["cohort_content_hashes"], ["shared-cohort"])
        self.assertEqual(mercury_audit["cohort_content_hashes"], ["shared-cohort"])
        identity_hash, comparisons = _validate_cross_feature_pair(minimal, mercury)
        self.assertEqual(len(identity_hash), 64)
        self.assertEqual(len(comparisons), 4)

        tampered = self._provider_rows("mercury")
        tampered[0]["ground_truth"] = 1
        with self.assertRaisesRegex(RuntimeError, "frozen identity"):
            _index_artifact(
                tampered,
                expected_feature_set="mercury",
                expected_provider="openai",
                expected_model="gpt-5.6-sol",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=2,
                test_per_fold=2,
            )

        mismatched_membership = self._provider_rows("mercury")
        mismatched_membership[0]["packet_id"] = 9999
        mismatched_membership[0]["session_id"] = 9999
        with self.assertRaisesRegex(RuntimeError, "same fold/session membership"):
            _index_artifact(
                mismatched_membership,
                expected_feature_set="mercury",
                expected_provider="openai",
                expected_model="gpt-5.6-sol",
                contexts={"blind", "memory"},
                api_replicates=2,
                folds=2,
                test_per_fold=2,
            )


if __name__ == "__main__":
    unittest.main()
