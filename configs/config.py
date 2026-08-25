"""
Configuration for payload-free malicious traffic detection experiments.
Includes the original minimal feature set and the session experiment extensions.
"""

import os
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = Path(os.environ.get("TRAFFIC_DB_PATH", str(DATA_DIR / "traffic.db"))).expanduser()
RESULTS_DIR = PROJECT_ROOT / "results"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

for d in [RAW_DIR, PROCESSED_DIR, RESULTS_DIR, PROMPTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================================
# ESORICS 2018 SIDE-CHANNEL FEATURES (Section 4.2 of the paper)
# ============================================================================
# Original five-feature configuration retained for controlled comparisons.
SIDE_CHANNEL_FEATURES = [
    "packet_size",       # Ps: total packet size in bytes
    "payload_size",      # PAs: TCP data segment size
    "payload_ratio",     # Pr = PAs / Ps
    "ratio_to_prev",     # Rpp = Pp / PPs (0 for first packet)
    "time_diff",         # Td = Pt - PPt (0 for first packet)
]

# ============================================================================
# CTU MALWARE CAPTURE FACILITY — DATASET REGISTRY
# ============================================================================
# We select datasets that:
#   (a) have labeled binetflow files (CTU-13 scenarios: 42-54)
#   (b) cover diverse malware families for Leave-One-Family-Out
#   (c) include ransomware/newer threats with botnet-only pcaps

CTU_BASE_URL = "https://mcfp.felk.cvut.cz/publicDatasets"

# --- CTU-13 extended scenarios (have binetflow labels) ---
# These provide: binetflow.labeled files with flow-level labels
# AND botnet-specific pcap files for packet-level extraction
CTU13_SCENARIOS = {
    "CTU-Malware-Capture-Botnet-42": {
        "family": "Neris",
        "type": "botnet_spam_clickfraud",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110810.binetflow",
        "botnet_pcap": "botnet-capture-20110810-neris.pcap",
        "has_labels": True,
        "duration_hours": 6.15,
    },
    "CTU-Malware-Capture-Botnet-43": {
        "family": "Neris",
        "type": "botnet_spam_clickfraud",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110811.binetflow",
        "botnet_pcap": "botnet-capture-20110811-neris.pcap",
        "has_labels": True,
        "duration_hours": 0.26,
    },
    "CTU-Malware-Capture-Botnet-44": {
        "family": "Rbot",
        "type": "irc_botnet",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110812.binetflow",
        "botnet_pcap": "botnet-capture-20110812-rbot.pcap",
        "has_labels": True,
        "duration_hours": 4.21,
    },
    "CTU-Malware-Capture-Botnet-45": {
        "family": "Virut",
        "type": "p2p_botnet",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110815.binetflow",
        "botnet_pcap": "botnet-capture-20110815-fast-flux.pcap",
        "has_labels": True,
        "duration_hours": 11.63,
    },
    "CTU-Malware-Capture-Botnet-46": {
        "family": "Virut",
        "type": "p2p_botnet",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110815-2.binetflow",
        "botnet_pcap": "botnet-capture-20110815-2-fast-flux.pcap",
        "has_labels": True,
        "duration_hours": 2.18,
    },
    "CTU-Malware-Capture-Botnet-47": {
        "family": "Sogou",
        "type": "http_botnet",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110816.binetflow",
        "botnet_pcap": "botnet-capture-20110816-sogou.pcap",
        "has_labels": True,
        "duration_hours": 0.38,
    },
    "CTU-Malware-Capture-Botnet-48": {
        "family": "Murlo",
        "type": "botnet",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110816-2.binetflow",
        "botnet_pcap": "botnet-capture-20110816-2-murlo.pcap",
        "has_labels": True,
        "duration_hours": 5.18,
    },
    "CTU-Malware-Capture-Botnet-49": {
        "family": "Neris",
        "type": "botnet_spam_clickfraud",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110817.binetflow",
        "botnet_pcap": "botnet-capture-20110817-bot.pcap",
        "has_labels": True,
        "duration_hours": 5.34,
    },
    "CTU-Malware-Capture-Botnet-50": {
        "family": "Neris",
        "type": "botnet_spam_clickfraud",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110818.binetflow",
        "botnet_pcap": "botnet-capture-20110818-bot.pcap",
        "has_labels": True,
        "duration_hours": 4.75,
    },
    "CTU-Malware-Capture-Botnet-51": {
        "family": "NSIS.ay",
        "type": "botnet_ddos",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110818-2.binetflow",
        "botnet_pcap": "botnet-capture-20110818-2-bot.pcap",
        "has_labels": True,
        "duration_hours": 0.07,
    },
    "CTU-Malware-Capture-Botnet-52": {
        "family": "NSIS.ay",
        "type": "botnet_ddos",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110819.binetflow",
        "botnet_pcap": "botnet-capture-20110819-bot.pcap",
        "has_labels": True,
        "duration_hours": 3.48,
    },
    "CTU-Malware-Capture-Botnet-53": {
        "family": "Menti",
        "type": "botnet",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110810-2.binetflow",
        "botnet_pcap": "botnet-capture-20110810-2-menti.pcap",
        "has_labels": True,
        "duration_hours": 6.15,
    },
    "CTU-Malware-Capture-Botnet-54": {
        "family": "Virut",
        "type": "p2p_botnet",
        "infected_ip": "147.32.84.165",
        "binetflow": "capture20110811-2.binetflow",
        "botnet_pcap": "botnet-capture-20110811-2-bot.pcap",
        "has_labels": True,
        "duration_hours": 4.88,
    },
}

# --- Extended CTU scenarios (botnet pcap only, no binetflow labels) ---
# These we parse directly from pcap using Scapy
CTU_EXTENDED_SCENARIOS = {
    "CTU-Malware-Capture-Botnet-134-1": {
        "family": "CryptoWall",
        "type": "ransomware",
        "has_labels": False,
        "is_malicious": True,  # entire pcap is malicious
    },
    "CTU-Malware-Capture-Botnet-183-1": {
        "family": "Locky",
        "type": "ransomware",
        "has_labels": False,
        "is_malicious": True,
    },
    "CTU-Malware-Capture-Botnet-238-1": {
        "family": "TrickBot",
        "type": "banking_trojan",
        "has_labels": False,
        "is_malicious": True,
    },
    "CTU-Malware-Capture-Botnet-264-1": {
        "family": "Emotet",
        "type": "dropper_loader",
        "has_labels": False,
        "is_malicious": True,
    },
    "CTU-Malware-Capture-Botnet-252-1": {
        "family": "WannaCry",
        "type": "ransomware_worm",
        "has_labels": False,
        "is_malicious": True,
    },
    "CTU-Malware-Capture-Botnet-113-1": {
        "family": "Dridex",
        "type": "banking_trojan",
        "has_labels": False,
        "is_malicious": True,
    },
    "CTU-Malware-Capture-Botnet-114-1": {
        "family": "Emotet",
        "type": "dropper_loader",
        "has_labels": False,
        "is_malicious": True,
    },
    "CTU-Malware-Capture-Botnet-120-1": {
        "family": "njRAT",
        "type": "rat",
        "has_labels": False,
        "is_malicious": True,
    },
    "CTU-Malware-Capture-Botnet-90": {
        "family": "Conficker",
        "type": "worm_botnet",
        "has_labels": False,
        "is_malicious": True,
    },
}

# Normal traffic sources (for balancing dataset)
CTU_NORMAL_URL = "https://mcfp.felk.cvut.cz/publicDatasets"
# Normal captures are at: https://www.stratosphereips.org/datasets-normal

# ============================================================================
# ML EXPERIMENT PARAMETERS (mirror ESORICS 2018 Section 5)
# ============================================================================
ML_CONFIG = {
    "test_size": 0.3,                # outer grouped test fraction
    "validation_size": 0.2,          # inner grouped validation fraction within train+val
    "random_state": 42,
    "n_folds": 5,                    # retained for compatibility
    "repeated_holdout_repeats": 10,
    "max_split_attempts_per_repeat": 256,
    "early_stopping_rounds": 30,
    "manifest_protocol_version": "repeated_grouped_holdout_v2",
    "split_manifest_dir": "split_manifests",
    "experiment_1_sample_size": 200_000,   # full mixed dataset
    "experiment_2_sample_size": 20_000,    # limited sample (Sect 5.2)
    "experiment_3_sample_size": 100_000,   # encrypted-only cohort
    "holdout_modes": ["session", "capture"],
    "phase_2_algorithms": [
        "RandomForestClassifier",
        "XGBClassifier",
        "LGBMClassifier",
    ],
    "algorithms": [
        "LogisticRegression",
        "LinearDiscriminantAnalysis",
        "KNeighborsClassifier",
        "DecisionTreeClassifier",       # CART
        "GaussianNB",
        "SVC",
        "MLPClassifier",
    ],
}

# ============================================================================
# LLM EXPERIMENT PARAMETERS (THE NOVEL CONTRIBUTION)
# ============================================================================
LLM_CONFIG = {
    # API configuration - user must set env vars
    # Fixed model IDs used by the corrected rerun protocol.  Do not replace
    # gpt-5.6-sol with the moving gpt-5.6 alias in a publication artifact.
    "anthropic_model": "claude-sonnet-5",
    "openai_model": "gpt-5.6-sol",
    # OpenRouter is an OpenAI-compatible routing API.  The model is deliberately
    # overridable from the Phase-7 CLI so additional routed models can be added
    # without editing source code.  Publication-scale runs use the paid route;
    # the free variant is restricted below to the two-decision access smoke.
    "openrouter_model": "z-ai/glm-5.2",
    "openrouter_free_smoke_model": "z-ai/glm-5.2:free",
    "openrouter_base_url": "https://openrouter.ai/api/v1",
    "default_provider": "openai",

    # GPT-5 family Responses API controls.
    "openai_reasoning_effort": "medium",
    "openai_text_verbosity": "low",
    "openai_min_completion_tokens": 2048,

    # Pin Sonnet 5 adaptive thinking and effort explicitly. Leave sampling
    # parameters unset; Sonnet 5 rejects non-default temperature/top-p/top-k
    # combinations. max_tokens includes thinking.
    "anthropic_effort": "medium",
    "anthropic_thinking": {"type": "adaptive"},
    "anthropic_min_completion_tokens": 2048,

    # OpenRouter request controls.  Keep reasoning explicit, preserve returned
    # reasoning_details in raw artifacts, and require a route that supports the
    # strict JSON-schema parameter rather than silently dropping it.  Sampling
    # parameters are omitted because routed model semantics vary.
    "openrouter_reasoning": {"enabled": True},
    "openrouter_provider_preferences": {"require_parameters": True},
    "openrouter_router_metadata": "enabled",
    # Repeated calls are intended to measure fresh provider outcomes.  Disable
    # OpenRouter's response cache even when an account preset enables it.
    "openrouter_response_cache": "false",
    "openrouter_min_completion_tokens": 2048,
    "openrouter_requests_per_minute": 20,
    "openrouter_free_max_planned_decisions": 2,
    "openrouter_http_referer": None,
    "openrouter_app_title": "MCFP host-time proxy pipeline study",

    # Sampling parameters
    "max_tokens": 512,
    "temperature": 0.0,        # deterministic where the selected model supports it

    # Experiment 4A: Zero-shot
    "zero_shot_sample_size": 500,      # API budget: ~500 calls

    # Experiment 4B: Few-shot
    "few_shot_k_values": [1, 3, 5, 10],
    "few_shot_sample_size": 300,

    # Experiment 4C: Chain-of-thought
    "cot_sample_size": 200,

    # Experiment 4D: Leave-one-family-out
    "lofo_sample_per_family": 100,

    # Experiment 4E: Session-level windowed
    "window_sizes": [5, 10, 20, 50],
    "session_sample_size": 200,

    # Rate limiting
    "requests_per_minute": 50,
    "retry_max": 3,
    "retry_delay_seconds": 5,
}

# ============================================================================
# SESSION EXPERIMENT CONFIGURATION
# ============================================================================
SESSION_CONFIG = {
    # Feature configurations
    "feature_sets": ["minimal", "mercury", "combined"],
    "default_feature_set": "combined",
    "evaluation_modes": ["balanced", "deployment"],
    "default_evaluation_mode": "balanced",

    # Sample units
    "sample_units": ["session_sequence", "behavior_window"],
    "include_packet_ablation": True,

    # Deterministic cohort sizes
    "session_sample_size": 6000,
    "packet_ablation_sample_size": 3000,
    "llm_balanced_eval_samples_per_repeat": 80,
    "llm_deployment_validation_samples_per_repeat": 80,
    "llm_deployment_test_samples_per_repeat": 160,
    "llm_large_run_call_threshold": 1000,
    "llm_progress_every_calls": 20,
    # Populated from MNT_PRIMARY_ATTACK_METADATA below.  These values are
    # capture/scenario metadata names, not evidence of family-level coverage.
    "expected_malware_families": [],
    "llm_budget_profiles": {
        "full": {},
        # Predeclared primary descriptive comparison. One representation and
        # feature set receives the API budget instead of selecting a headline
        # from a 15-cell grid. Balanced mode evaluates 200 unique held-out rows
        # per capture/condition; five API replicates reuse those rows solely to
        # measure repeated-call variability. Deployment-style mode uses 200
        # validation + 200 test rows per capture/condition and remains
        # class-presence-conditioned rather than prevalence-faithful.
        "paper_primary": {
            "feature_sets": ["minimal"],
            "sample_units": ["session_sequence"],
            "behavior_window_seconds": [],
            "repeat_indices": [0, 1, 2, 3, 4],
            "balanced_eval_samples_per_repeat": 200,
            "deployment_validation_samples_per_repeat": 200,
            "deployment_test_samples_per_repeat": 200,
            "max_calls_per_run": 20000,
            "family_stratified_balanced": True,
        },
        # Corrected Mercury-style companion to paper_primary.  This is a
        # separate, explicitly named protocol amendment: it reuses the same
        # source-balanced cohort, folds, contexts, and API-replicate design,
        # while changing only the whole-record feature family.  Keeping it in
        # its own profile prevents an accidental minimal+Mercury Cartesian
        # product or a silent expansion into the legacy representation grid.
        "paper_mercury": {
            "feature_sets": ["mercury"],
            "sample_units": ["session_sequence"],
            "behavior_window_seconds": [],
            "repeat_indices": [0, 1, 2, 3, 4],
            "api_replicates": 5,
            "balanced_eval_samples_per_repeat": 200,
            # This amendment is balanced-only.  Keeping deployment budgets at
            # zero and the decision ceiling at the exact 10,000-cell matrix
            # prevents an accidental 20,000-decision deployment launch.
            "deployment_validation_samples_per_repeat": 0,
            "deployment_test_samples_per_repeat": 0,
            "max_calls_per_run": 10000,
            "family_stratified_balanced": True,
        },
        # Cost-reduced Mercury companion with the same frozen scientific
        # design as paper_mercury and exactly three same-input API replicates.
        # It is a separate immutable profile/result label so its 6,000-decision
        # artifacts cannot be mistaken for the five-replicate protocol.
        "paper_mercury_3rep": {
            "feature_sets": ["mercury"],
            "sample_units": ["session_sequence"],
            "behavior_window_seconds": [],
            "repeat_indices": [0, 1, 2, 3, 4],
            "api_replicates": 3,
            "balanced_eval_samples_per_repeat": 200,
            "deployment_validation_samples_per_repeat": 0,
            "deployment_test_samples_per_repeat": 0,
            "max_calls_per_run": 6000,
            "family_stratified_balanced": True,
        },
        # Corrected, cost-bounded successor to the legacy Phase-4E packet-prefix
        # experiment.  It reuses the accepted >=6-packet source-balanced corpus
        # and observes the first min(N, session_length) raw minimal-feature rows.
        # This is deliberately named an up-to-N decision policy: the five-capture
        # corpus cannot support an exact >=50-packet balanced cohort.  The 40-row
        # fold subset is drawn from the already-prespecified 200-row paper-primary
        # fold subset, so it can be joined to completed full-record results without
        # paying for another full-record LLM run.  Three API replicates and blind
        # context yield 4 prefixes * 5 folds * 40 rows * 3 = 2,400 decisions.
        "corrected_4e": {
            "feature_sets": ["minimal"],
            "sample_units": ["packet_prefix"],
            "local_algorithms": ["RandomForestClassifier"],
            "packet_prefix_budgets": [5, 10, 20, 50],
            "packet_prefix_observation_policy": "up_to_n_or_extracted_record_end",
            "repeat_indices": [0, 1, 2, 3, 4],
            "api_replicates": 3,
            "balanced_parent_samples_per_repeat": 200,
            "balanced_eval_samples_per_repeat": 40,
            "deployment_validation_samples_per_repeat": 0,
            "deployment_test_samples_per_repeat": 0,
            "max_calls_per_run": 2400,
            "family_stratified_balanced": True,
        },
        # Designed for paired balanced+deployment pilots at roughly 5,100
        # logical decisions per API replicate across whole sessions, ordered
        # behavior windows, and packet ablation. HTTP retries add attempts.
        "paper_5k": {
            "feature_sets": ["minimal", "mercury", "combined"],
            "sample_units": ["session_sequence", "behavior_window", "packet_ablation"],
            "behavior_window_seconds": [5.0],
            "repeat_indices": [0, 1, 2, 3, 4],
            "balanced_eval_samples_per_repeat": 26,
            "deployment_validation_samples_per_repeat": 15,
            "deployment_test_samples_per_repeat": 27,
            "max_calls_per_run": 6000,
            "family_stratified_balanced": True,
        },
        # Higher-depth class-presence-conditioned deployment profile. This is
        # not prevalence-faithful when a rare-class row must be inserted.
        # deployment: 15 variants * 5 folds * (25 validation + 55 test)
        "paper_6k": {
            "feature_sets": ["minimal", "mercury", "combined"],
            "sample_units": ["session_sequence", "behavior_window", "packet_ablation"],
            "behavior_window_seconds": [5.0],
            "repeat_indices": [0, 1, 2, 3, 4],
            "balanced_eval_samples_per_repeat": 26,
            "deployment_validation_samples_per_repeat": 25,
            "deployment_test_samples_per_repeat": 55,
            "max_calls_per_run": 6000,
            "family_stratified_balanced": True,
        },
    },
    "llm_context_mode": "both",  # blind, memory, or both
    "llm_memory_examples_per_class": 4,
    "llm_memory_chars_per_example": 900,
    # Family/scenario names are metadata, not classifier inputs.  "neutral" is
    # the publication-safe default; "verified" is retained only for controlled
    # ablations after every name has been audited against the upstream source.
    "llm_memory_family_mode": "neutral",
    # A logical decision may use the provider retry budget, including retries
    # for schema-invalid responses. A terminal invalid test decision is retained
    # and scored as wrong. Terminal invalid validation decisions are retained but
    # excluded from threshold fitting; if the remaining calibration rows do not
    # contain both classes, that fold uses the predeclared 0.5 fallback.
    "llm_terminal_invalid_test_policy": "count_as_wrong",
    "llm_terminal_invalid_validation_policy": "exclude_from_threshold_fit",
    "llm_insufficient_valid_calibration_policy": "fixed_0.5_fallback",
    "llm_calibration_fallback_threshold": 0.5,

    # Session / window constraints
    "session_min_packets": 6,
    "behavior_window_seconds": [1.0, 5.0, 30.0],
    "behavior_window_min_packets": 6,
    "sequence_segment_size": 16,
    "max_sequence_segments": 32,

    # Session local baselines
    "local_algorithms": [
        "RandomForestClassifier",
        "XGBClassifier",
        "LGBMClassifier",
        "DecisionTreeClassifier",
        "KNeighborsClassifier",
    ],
    # Predeclared headline comparator for the narrow paper_primary pipeline
    # analysis. Other local algorithms remain prespecified secondary analyses.
    "paper_primary_local_comparator": "RF",

    # Fine-tuned LLM baseline
    "finetune_base_model": "gpt-4.1-nano-2025-04-14",
    "finetune_job_suffix": "session-capture-disjoint",
    "finetune_export_dir": "finetune/session_protocol_v1",
    # Fine-tuning uses the same six-packet representation; corrected publication
    # runs remain subject to the measured per-capture admission gate below.
    "finetune_sample_unit": "session_sequence",
    "finetune_window_seconds": 5.0,

    # Deployment-mode threshold selection. The threshold is chosen on validation
    # only by maximizing recall subject to this false-positive constraint.
    "deployment_threshold_strategy": "max_recall_at_fpr",
    "deployment_max_validation_fpr": 0.05,
    "deployment_threshold_metric": "f1",  # retained for legacy result readers
    "deployment_threshold_grid_size": 101,

    # Fine-tuned evaluation is leakage-free only on the held-out fold used
    # when exporting the supervised corpus.
    "finetune_eval_repeat_index": 0,
}


# Separation protocol is independent of balanced/deployment prevalence mode.
SESSION_SPLIT_CONFIG = {
    "default_mode": "source_balanced_5fold",
    "modes": [
        "source_balanced_5fold",
        "capture_disjoint_5fold",
        "within_capture_temporal",
    ],
    "within_capture_train_fraction": 0.60,
    "within_capture_validation_fraction": 0.20,
    "within_capture_test_fraction": 0.20,
    "within_capture_minimum_sessions_per_capture": 5,
    "balanced_family_stratified": True,
    # Feasibility-audited floor. Configurations below this floor fail closed and
    # emit an explicit unsupported row instead of a pathological metric.
    "minimum_test_support_per_class": 100,
    "minimum_validation_support_per_class": 100,
    # Publication preflight for the primary >=6-packet representation.  These
    # are capture/scenario suitability gates, not sampling targets.  A capture
    # is rejected before manifest creation if either class is too small, the
    # majority/minority ratio is excessive, or too few of its policy-positive
    # sessions survive the >=6-packet eligibility rule relative to the stored
    # >=2-packet pool.  This prevents a nominal held-out "family" result from
    # being driven by only a handful of eligible records.
    "source_balanced_minimum_support_per_class": 200,
    "source_balanced_max_majority_to_minority_ratio": 20.0,
    "source_balanced_minimum_positive_eligibility_retention": 0.20,
    "source_balanced_support_audit_min_packets": 6,
    "source_balanced_required_primary_capture_count": 5,
    # Remove exact, time-jitter-insensitive replay groups that span MCFP
    # captures before cohort sampling or fold construction. Fifty packets is
    # the conservative predeclared primary threshold; the support artifact
    # also reports the >=100-packet inventory separately.
    "source_balanced_cross_capture_overlap_exclusion_min_packets": 50,
    "manifest_schema_version": 4,
    "manifest_lock_timeout_seconds": 60,
}

# ============================================================================
# MALWARE FAMILY GROUPINGS (for Leave-One-Family-Out experiments)
# ============================================================================
FAMILY_GROUPS = {
    "botnet_spam": ["Neris"],
    "irc_botnet": ["Rbot"],
    "p2p_botnet": ["Virut"],
    "http_botnet": ["Sogou", "Murlo", "Menti"],
    "ddos_botnet": ["NSIS.ay"],
    "ransomware": ["CryptoWall", "Locky", "WannaCry"],
    "banking_trojan": ["TrickBot", "Dridex"],
    "dropper": ["Emotet"],
    "rat": ["njRAT"],
    "worm": ["Conficker"],
    "downloader": ["TrojanDownloader", "Hancitor"],
    "web_attack": ["Access_5.8.88.175"],
    "cryptominer": ["BitCoinMiner"],
    "trojan": ["CCleanerTrojan"],
}

# Reverse mapping: family -> group
FAMILY_TO_GROUP = {}
for group, families in FAMILY_GROUPS.items():
    for fam in families:
        FAMILY_TO_GROUP[fam] = group

# ============================================================================
# LOCALLY MOUNTED PCAP DATA
# ============================================================================
MNT_DIR        = PROJECT_ROOT / "mnt"
MNT_BENIGN_DIR = MNT_DIR / "benign"       # legacy external benign captures
MNT_ATTACK_DIR = MNT_DIR / "attack_pcap"  # mixed MCFP captures relabeled below

# Explicit scenario-metadata mapping for MCFP PCAPs whose filenames do not
# encode the upstream name. Key = PCAP stem (filename without .pcap). The
# legacy constant/column names retain "family" for compatibility, although
# scenario 344-1 is an access-to-host description rather than a malware family.
#
# Filename-based inference works automatically for CTU-13 botnet pcaps whose
# names contain the family (e.g. "botnet-capture-20110810-neris.pcap" → "Neris").
# For opaque date-machine names (e.g. "2018-04-03_win12.pcap"), add an entry
# here.  Leave the value as "" to keep the label as "Unknown".
#
# Example:
#   "2018-04-03_win12": "Neris",
#   "2021-11-29_win5":  "TrickBot",
MNT_ATTACK_FAMILIES: dict = {
    "2017-12-18_win2": "CCleanerTrojan",
    "2018-03-27_win23": "TrojanDownloader",
    "2018-04-03_win6": "Ramnit",
    "2018-04-03_win10": "Access_5.8.88.175",
    "2018-04-03_win11": "Cobalt",
    "2018-04-03_win12": "Dridex",
    "2018-04-04_win16": "BitCoinMiner",
    "2021-11-29_win5": "Hancitor",
}

# Audited upstream metadata for MCFP candidate captures.  The label policy is
# deliberately explicit and reproducible:
# a session is positive iff it involves the documented infected host and starts
# at/after an infection-start boundary, or strictly after a scenario's
# last-preinfection-packet boundary. Boundary-crossing sessions are
# stored but excluded. This is a documented host/time proxy, not packet- or
# flow-level forensic ground truth.
MNT_ATTACK_METADATA: dict[str, dict] = {
    "2017-12-18_win2": {
        "scenario_id": "CTU-Malware-Capture-Botnet-320-1",
        "family": "CCleanerTrojan",
        "infected_ip": "192.168.1.112",
        "infection_time": "2017-09-22T17:48:26+02:00",
        "infection_offset_seconds": 97.0,
        "infection_boundary_type": "infection_start",
        "pcap_timestamp_basis": "pcap_relative_seconds",
        "infection_offset_basis": "README wall-clock delta from stated capture start",
        "source_url": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-320-1/",
        "pcap_sha256": "74d53a1d5c3ce5110ed10e2f85af21897abafcf4aa5e1d0a20172bbacf1d79d9",
        "included_in_primary": True,
    },
    "2018-03-27_win23": {
        "scenario_id": "CTU-Malware-Capture-Botnet-341-1",
        "family": "TrojanDownloader",
        "infected_ip": "192.168.1.134",
        "infection_time": "2018-02-21T02:03:09+01:00",
        "infection_offset_seconds": 209.0,
        "infection_boundary_type": "infection_start",
        "pcap_timestamp_basis": "pcap_relative_seconds",
        "infection_offset_basis": "README wall-clock delta from stated capture start",
        "source_url": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-341-1/",
        "pcap_sha256": "b926723ea278745643ba5bead8fb2ded4fcfee64972b66bbba4b9323639aa01e",
        "included_in_primary": False,
        "primary_exclusion_reason": (
            "pre-model >=6-packet support gate: too few policy-positive sessions"
        ),
    },
    "2018-04-03_win6": {
        "scenario_id": "CTU-Malware-Capture-Botnet-343-1",
        "family": "Ramnit",
        "infected_ip": "192.168.1.116",
        "infection_time": "2018-02-20T22:32:55+01:00",
        "infection_offset_seconds": 286.988037,
        "infection_boundary_type": "last_preinfection_packet",
        "pcap_timestamp_basis": "pcap_relative_seconds",
        "infection_offset_basis": "README last pre-infection PCAP timestamp",
        "source_url": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-343-1/",
        "pcap_sha256": "8a76fd8a528dd0474c3e5c7f7c6476d5ccbe86e791411f1e2ff93687a524297b",
        "included_in_primary": False,
        "primary_exclusion_reason": (
            "pre-model >=6-packet support gate after overlap exclusion: "
            "too few policy-negative sessions (154 < 200)"
        ),
    },
    "2018-04-03_win10": {
        "scenario_id": "CTU-Malware-Capture-Botnet-344-1",
        "family": "Access_5.8.88.175",
        "infected_ip": "192.168.1.120",
        "infection_time": "2018-02-26T19:19:46+01:00",
        "infection_offset_seconds": 145.701497,
        "infection_boundary_type": "last_preinfection_packet",
        "pcap_timestamp_basis": "pcap_relative_seconds",
        "infection_offset_basis": "README last pre-infection PCAP timestamp",
        "source_url": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-344-1/",
        "pcap_sha256": "d42a3318a909d89caf61cabccf74c38fa949eb4b7a26be0d6ff1b757753ef782",
        "included_in_primary": True,
    },
    "2018-04-03_win11": {
        "scenario_id": "CTU-Malware-Capture-Botnet-345-1",
        "family": "Cobalt",
        "infected_ip": "192.168.1.121",
        "infection_time": "2018-03-01T18:29:12+01:00",
        "infection_offset_seconds": 218.616650,
        "infection_boundary_type": "last_preinfection_packet",
        "pcap_timestamp_basis": "pcap_relative_seconds",
        "infection_offset_basis": "README last pre-infection PCAP timestamp",
        "source_url": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-345-1/",
        "pcap_sha256": "d04e51c6100b65f65cc5bf01ddb44725eafa77252d6f25a60d64486f3d938c58",
        "included_in_primary": True,
    },
    "2018-04-03_win12": {
        "scenario_id": "CTU-Malware-Capture-Botnet-346-1",
        "family": "Dridex",
        "infected_ip": "192.168.1.122",
        "infection_time": "2018-03-01T18:55:08+01:00",
        "infection_offset_seconds": 273.86657,
        "infection_boundary_type": "last_preinfection_packet",
        "pcap_timestamp_basis": "pcap_relative_seconds",
        "infection_offset_basis": "README last pre-infection PCAP timestamp",
        "source_url": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-346-1/",
        "pcap_sha256": "60701eb0ce1ebbfa3664e8c6a2572b78f6b7f4d33bab7eae1873d9eb7ccb4a02",
        "included_in_primary": True,
    },
    "2018-04-04_win16": {
        "scenario_id": "CTU-Malware-Capture-Botnet-347-1",
        "family": "BitCoinMiner",
        "infected_ip": "192.168.1.126",
        "infection_time": "2018-02-21T01:11:56+01:00",
        "infection_offset_seconds": 464.940983,
        "infection_boundary_type": "last_preinfection_packet",
        "pcap_timestamp_basis": "pcap_relative_seconds",
        "infection_offset_basis": "README last pre-infection PCAP timestamp",
        "source_url": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-347-1/",
        "pcap_sha256": "9be1759f2810678311b1685c440ea5f5fc0b3219735c1bfaca432e2a6d2ebceb",
        "included_in_primary": False,
        "primary_exclusion_reason": (
            "pre-model >=6-packet support gate: too few policy-positive sessions"
        ),
    },
    "2021-11-29_win5": {
        "scenario_id": "CTU-Malware-Capture-Botnet-409-4",
        "family": "Hancitor",
        "infected_ip": "192.168.1.115",
        "infection_time": "2021-11-16T12:17:57+01:00",
        "infection_offset_seconds": 392.977929,
        "infection_boundary_type": "last_preinfection_packet",
        "pcap_timestamp_basis": "pcap_relative_seconds",
        "infection_offset_basis": "README last pre-infection PCAP timestamp",
        "source_url": "https://mcfp.felk.cvut.cz/publicDatasets/CTU-Malware-Capture-Botnet-409-4/",
        "pcap_sha256": "ab077bef32f291178ca06c7a73f4d8534e5d1030922254ce3596fb7b7009779a",
        "included_in_primary": True,
    },
}

# Only this predeclared subset may enter the corrected five-fold corpus.  Known
# non-primary files can remain on disk for auditability, but extraction skips
# them.  The support audit independently rejects any primary capture that fails
# the common feasibility thresholds, and also rejects a corpus with other than
# exactly five primary captures.
MNT_PRIMARY_ATTACK_METADATA: dict[str, dict] = {
    stem: metadata
    for stem, metadata in MNT_ATTACK_METADATA.items()
    if bool(metadata.get("included_in_primary", False))
}
MNT_PRIMARY_ATTACK_FAMILIES: dict[str, str] = {
    stem: str(metadata["family"])
    for stem, metadata in MNT_PRIMARY_ATTACK_METADATA.items()
}
SESSION_CONFIG["expected_malware_families"] = list(
    MNT_PRIMARY_ATTACK_FAMILIES.values()
)

# Create local-capture directories eagerly so audits and first-time runs do not
# fail on missing parents.
for d in [MNT_DIR, MNT_BENIGN_DIR, MNT_ATTACK_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Protocol-aware sessionisation parameters used during PCAP extraction.
FLOW_TIMEOUTS = {
    "tcp": 120.0,
    "udp": 60.0,
}
TCP_CLOSED_GRACE_SECONDS = 2.0
ENCRYPTED_PORTS = {22, 443, 465, 636, 853, 993, 995, 8443}
# None means full-file extraction.  A finite cap is available only as an
# explicit sensitivity-analysis option; capped continuations are flagged and
# excluded from the primary cohort by default.
MAX_PCAP_PACKETS: int | None = None

# ============================================================================
# ADVERSARIAL EXPERIMENT PARAMETERS (Gap 5)
# ============================================================================
ADV_CONFIG = {
    # Perturbation budget sweep — ε is the L∞ fraction of each feature's IQR
    "epsilon_values": [0.05, 0.10, 0.20, 0.30, 0.50],

    # Sample counts
    "n_adversarial_samples": 200,    # per ε, per attack method (CART / KNN)
    "n_session_samples": 100,        # sessions for Exp 5D
    "min_session_length": 10,        # minimum packets per session
    "max_session_length": 50,        # maximum packets used per session

    # Black-box attack query budgets (LLM API calls per sample)
    "query_budget_random":    20,    # Exp 5C — random search
    "query_budget_hillclimb": 30,    # Exp 5C — coordinate hill climbing
    "query_budget_adaptive":  50,    # Exp 5E — adaptive adversary

    # LLM evaluation parameters
    "llm_eval_sample_size": 100,     # adversarial samples evaluated on LLM per ε
    "llm_few_shot_k": 5,             # examples for few-shot LLM evaluation

    # Cost tracking (for paper budget estimates)
    "estimated_cost_per_query_usd": 0.003,
}
