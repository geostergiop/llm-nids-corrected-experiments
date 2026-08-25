from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.validate_cross_feature_llm_pairing import (
    _index_artifact,
    _validate_cross_feature_pair,
    main,
)
from src.session_splits import SOURCE_BALANCED_5FOLD


class AsymmetricCrossFeatureReplicateTests(unittest.TestCase):
    @staticmethod
    def _rows(feature_set: str, api_replicates: int) -> list[dict]:
        rows = []
        for context in ("blind", "memory"):
            for replicate in range(api_replicates):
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
                                "run_id": f"{feature_set}-{api_replicates}-rep-run",
                                "held_out_scenario_metadata_name": f"capture-{fold}",
                                "partition_identity_hash": f"partition-{fold}",
                                "cohort_content_hash": "shared-cohort",
                                "database_extraction_fingerprint": "shared-database",
                                "manifest_hash": f"{feature_set}-manifest",
                                "model_input_content_hash": f"{feature_set}-input",
                            }
                        )
        return rows

    @staticmethod
    def _index(rows: list[dict], feature_set: str, api_replicates: int) -> dict:
        index, _audit = _index_artifact(
            rows,
            expected_feature_set=feature_set,
            expected_provider="openai",
            expected_model="gpt-5.6-sol",
            contexts={"blind", "memory"},
            api_replicates=api_replicates,
            folds=2,
            test_per_fold=2,
        )
        return index

    def test_five_rep_reference_pairs_only_three_complete_candidate_reps(self):
        reference = self._index(self._rows("minimal", 5), "minimal", 5)
        candidate = self._index(self._rows("mercury", 3), "mercury", 3)

        identity_hash, comparisons = _validate_cross_feature_pair(
            reference,
            candidate,
            common_api_replicate_indices={0, 1, 2},
        )

        self.assertEqual(len(identity_hash), 64)
        self.assertEqual(len(comparisons), 6)
        self.assertEqual(
            {row["api_replicate_index"] for row in comparisons},
            {0, 1, 2},
        )
        self.assertTrue(all(row["reference"]["n"] == 4 for row in comparisons))
        with self.assertRaisesRegex(RuntimeError, "decision sets differ"):
            _validate_cross_feature_pair(reference, candidate)

    def test_identity_mismatch_in_common_replicate_still_fails(self):
        reference = self._index(self._rows("minimal", 5), "minimal", 5)
        candidate = self._index(self._rows("mercury", 3), "mercury", 3)
        key = ("blind", 2, 0, 1000)
        candidate[key] = {**candidate[key], "cohort_content_hash": "tampered"}

        with self.assertRaisesRegex(RuntimeError, "cohort_content_hash"):
            _validate_cross_feature_pair(
                reference,
                candidate,
                common_api_replicate_indices={0, 1, 2},
            )

    def test_cli_records_asymmetric_completeness_and_common_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference_path = root / "minimal.json"
            candidate_path = root / "mercury.json"
            output_path = root / "audit.json"
            reference_path.write_text(
                json.dumps(self._rows("minimal", 5)), encoding="utf-8"
            )
            candidate_path.write_text(
                json.dumps(self._rows("mercury", 3)), encoding="utf-8"
            )
            argv = [
                "validate_cross_feature_llm_pairing.py",
                "--reference",
                str(reference_path),
                "--candidate",
                str(candidate_path),
                "--expected-provider",
                "openai",
                "--expected-model",
                "gpt-5.6-sol",
                "--expected-reference-api-replicates",
                "5",
                "--expected-candidate-api-replicates",
                "3",
                "--expected-folds",
                "2",
                "--expected-test-per-fold",
                "2",
                "--output",
                str(output_path),
            ]
            with patch.object(sys, "argv", argv):
                main()

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 2)
            self.assertIsNone(payload["expected_api_replicates"])
            self.assertEqual(payload["expected_reference_api_replicates"], 5)
            self.assertEqual(payload["expected_candidate_api_replicates"], 3)
            self.assertEqual(payload["common_api_replicate_indices"], [0, 1, 2])
            self.assertEqual(payload["reference_only_api_replicate_indices"], [3, 4])
            self.assertEqual(payload["candidate_only_api_replicate_indices"], [])
            self.assertEqual(payload["reference_artifact"]["n_decisions"], 40)
            self.assertEqual(payload["candidate_artifact"]["n_decisions"], 24)
            self.assertEqual(payload["n_cross_feature_paired_decisions"], 24)
            self.assertEqual(len(payload["comparisons"]), 6)

    def test_legacy_symmetric_replicate_option_remains_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference_path = root / "minimal.json"
            candidate_path = root / "mercury.json"
            output_path = root / "audit.json"
            reference_path.write_text(
                json.dumps(self._rows("minimal", 2)), encoding="utf-8"
            )
            candidate_path.write_text(
                json.dumps(self._rows("mercury", 2)), encoding="utf-8"
            )
            argv = [
                "validate_cross_feature_llm_pairing.py",
                "--reference",
                str(reference_path),
                "--candidate",
                str(candidate_path),
                "--expected-provider",
                "openai",
                "--expected-model",
                "gpt-5.6-sol",
                "--expected-api-replicates",
                "2",
                "--expected-folds",
                "2",
                "--expected-test-per-fold",
                "2",
                "--output",
                str(output_path),
            ]
            with patch.object(sys, "argv", argv):
                main()

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["expected_api_replicates"], 2)
            self.assertEqual(payload["expected_reference_api_replicates"], 2)
            self.assertEqual(payload["expected_candidate_api_replicates"], 2)
            self.assertEqual(payload["common_api_replicate_indices"], [0, 1])


if __name__ == "__main__":
    unittest.main()
