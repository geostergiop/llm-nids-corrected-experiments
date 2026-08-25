#!/usr/bin/env python3
"""Fail-closed protocol tests for the three-replicate Mercury amendment."""

from __future__ import annotations

import unittest

from configs.config import SESSION_CONFIG
from src.session_experiments import (
    _allowed_repeat_indices,
    _llm_result_suffix,
    _require_paper_mercury_protocol,
    _resolve_llm_run_config,
)
from src.session_splits import SOURCE_BALANCED_5FOLD


class PaperMercuryThreeReplicateTests(unittest.TestCase):
    @staticmethod
    def _resolve(profile: str, **overrides):
        arguments = {
            "budget_profile": profile,
            "feature_set": None,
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
            "run_id": "paper_mercury_3rep_test",
            "memory_family_mode": "neutral",
            "openai_api_path": "responses",
            "provider": "openai",
            "model_override": None,
        }
        arguments.update(overrides)
        return _resolve_llm_run_config(**arguments)

    def test_profile_is_the_exact_six_thousand_decision_matrix(self):
        profile = SESSION_CONFIG["llm_budget_profiles"]["paper_mercury_3rep"]
        self.assertEqual(profile["feature_sets"], ["mercury"])
        self.assertEqual(profile["sample_units"], ["session_sequence"])
        self.assertEqual(profile["repeat_indices"], [0, 1, 2, 3, 4])
        self.assertEqual(profile["api_replicates"], 3)
        self.assertEqual(profile["balanced_eval_samples_per_repeat"], 200)
        self.assertEqual(profile["deployment_validation_samples_per_repeat"], 0)
        self.assertEqual(profile["deployment_test_samples_per_repeat"], 0)
        self.assertEqual(profile["max_calls_per_run"], 6000)

        config = self._resolve("paper_mercury_3rep")
        self.assertEqual(config.budget_profile, "paper_mercury_3rep")
        self.assertEqual(config.result_label, "paper_mercury_3rep")
        self.assertEqual(config.feature_sets, ["mercury"])
        self.assertEqual(config.sample_units, ["session_sequence"])
        self.assertEqual(config.repeat_indices, [0, 1, 2, 3, 4])
        self.assertEqual(config.api_replicates, 3)
        self.assertEqual(config.balanced_samples_per_repeat, 200)
        self.assertEqual(config.deployment_validation_samples_per_repeat, 0)
        self.assertEqual(config.deployment_test_samples_per_repeat, 0)
        self.assertEqual(config.max_calls, 6000)
        self.assertEqual(
            _allowed_repeat_indices(config, SOURCE_BALANCED_5FOLD),
            {0, 1, 2, 3, 4},
        )
        self.assertEqual(
            _llm_result_suffix("balanced", config),
            "balanced_paper_mercury_3rep",
        )

    def test_equal_replicate_argument_does_not_create_a_custom_label(self):
        config = self._resolve("paper_mercury_3rep", api_replicates=3)
        self.assertEqual(config.api_replicates, 3)
        self.assertEqual(config.result_label, "paper_mercury_3rep")

    def test_profile_rejects_every_dimension_or_budget_override(self):
        cases = {
            "feature_set": "mercury",
            "sample_unit": "session_sequence",
            "window_seconds": "5",
            "prefix_packets": "5",
            "prefix_observation_policy": "first_n_packets",
            "repeat_indices": "0,1,2,3,4",
            "repeat_limit": 5,
            "samples_per_repeat": 200,
            "validation_samples_per_repeat": 1,
            "test_samples_per_repeat": 1,
            "max_calls": 6000,
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                with self.assertRaisesRegex(
                    ValueError, "does not accept dimension/budget overrides"
                ):
                    self._resolve("paper_mercury_3rep", **{field: value})

        with self.assertRaisesRegex(ValueError, "exactly 3 API replicates"):
            self._resolve("paper_mercury_3rep", api_replicates=5)

    def test_runtime_scope_is_balanced_source_balanced_both_context_llm_only(self):
        config = self._resolve("paper_mercury_3rep")
        base = {
            "evaluation_mode": "balanced",
            "split_mode": SOURCE_BALANCED_5FOLD,
            "include_censored": False,
            "allow_capped_sensitivity": False,
            "context_modes": ["blind", "memory"],
            "run_llm": True,
            "run_local": False,
            "prepare_finetune": False,
            "finetuned_model": None,
        }
        _require_paper_mercury_protocol(config, **base)

        rejected = [
            {"evaluation_mode": "deployment"},
            {"split_mode": "capture_disjoint_5fold"},
            {"include_censored": True},
            {"allow_capped_sensitivity": True},
            {"context_modes": ["blind"]},
            {"context_modes": ["memory"]},
            {"run_llm": False},
            {"run_local": True},
            {"prepare_finetune": True},
            {"finetuned_model": "ft:test"},
        ]
        for override in rejected:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    _require_paper_mercury_protocol(
                        config,
                        **{**base, **override},
                    )

    def test_existing_five_replicate_profile_is_unchanged(self):
        config = self._resolve("paper_mercury", api_replicates=5)
        self.assertEqual(config.result_label, "paper_mercury")
        self.assertEqual(config.api_replicates, 5)
        self.assertEqual(config.max_calls, 10000)
        self.assertEqual(config.feature_sets, ["mercury"])
        self.assertEqual(config.sample_units, ["session_sequence"])

        # Preserve the established profile's historical local-only behavior;
        # the stricter LLM-only gate is scoped to paper_mercury_3rep.
        _require_paper_mercury_protocol(
            config,
            evaluation_mode="balanced",
            split_mode=SOURCE_BALANCED_5FOLD,
            include_censored=False,
            allow_capped_sensitivity=False,
            context_modes=["blind", "memory"],
            run_llm=False,
            run_local=True,
        )


if __name__ == "__main__":
    unittest.main()
