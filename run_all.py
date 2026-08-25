#!/usr/bin/env python3
"""Public runner for the corrected Phase 7 and Phase 8 experiments.

Usage:
  python run_all.py --phase 0 --acquisition-scope corrected_mcfp
  python run_all.py --phase 1 --rebuild-db --extraction-scope mcfp
  python run_all.py --phase 7 --session-mode local
  python run_all.py --phase 7 --session-mode llm --dry-run
  python run_all.py --phase 8 --session-mode local
  python run_all.py --phase 8 --session-mode llm --dry-run
"""

import argparse
from pathlib import Path

from configs.config import SESSION_CONFIG, SESSION_SPLIT_CONFIG


def print_phase_banner(title: str, marker: str = "=") -> None:
    """Print ASCII-only banners so Windows consoles never fail on encoding."""
    print("\n" + marker * 70)
    print(title)
    print(marker * 70)


def run_phase_0(acquisition_scope: str = "all"):
    """Download datasets from CTU Malware Capture Facility."""
    print_phase_banner("PHASE 0: Dataset Acquisition", "#")
    from src.download_datasets import main as download_main
    download_main(scope=acquisition_scope)


def run_phase_1(
    rebuild_db: bool = False,
    *,
    max_pcap_packets: int | None = None,
    mnt_only: bool = False,
    include_external_benign: bool = True,
    include_nonprimary_candidates: bool = False,
):
    """Extract features and build database."""
    print_phase_banner("PHASE 1: Feature Extraction & Database Build", "#")
    from src.feature_extraction import run_extraction
    run_extraction(
        rebuild_db=rebuild_db,
        max_pcap_packets=max_pcap_packets,
        mnt_only=mnt_only,
        include_external_benign=include_external_benign,
        include_nonprimary_candidates=include_nonprimary_candidates,
    )


def run_phase_7(provider="openai", dry_run=False,
                session_mode="all", finetuned_model=None,
                start_finetune_job=False,
                session_eval_mode="balanced",
                session_llm_context="both",
                allow_large_llm_run=False,
                session_budget_profile="full",
                session_feature_set=None,
                session_sample_unit=None,
                session_window_seconds=None,
                session_prefix_packets=None,
                session_prefix_observation_policy=None,
                session_repeat_indices=None,
                session_repeat_limit=None,
                session_llm_samples_per_repeat=None,
                session_llm_validation_samples_per_repeat=None,
                session_llm_test_samples_per_repeat=None,
                session_llm_max_calls=None,
                session_llm_api_replicates=None,
                session_run_id=None,
                session_llm_model=None,
                session_llm_memory_family_mode="neutral",
                session_openai_api_path="responses",
                session_include_censored=False,
                session_allow_capped_sensitivity=False,
                session_split_mode=None,
                session_resume=False):
    """Run the session-based major-version experiment suite."""
    print_phase_banner("PHASE 7: Session-Based Experiment Suite")
    from src.session_experiments import main as session_main

    run_local = session_mode in {"all", "local"}
    run_llm = session_mode in {"all", "llm"}
    prepare_finetune = session_mode in {"all", "finetune"}
    session_main(
        provider=provider,
        dry_run=dry_run,
        run_local=run_local,
        run_llm=run_llm,
        prepare_finetune=prepare_finetune,
        start_finetune_job=start_finetune_job,
        finetuned_model=finetuned_model,
        evaluation_mode=session_eval_mode,
        llm_context_mode=session_llm_context,
        allow_large_llm_run=allow_large_llm_run,
        llm_budget_profile=session_budget_profile,
        llm_feature_set=session_feature_set,
        llm_sample_unit=session_sample_unit,
        llm_window_seconds=session_window_seconds,
        llm_prefix_packets=session_prefix_packets,
        llm_prefix_observation_policy=session_prefix_observation_policy,
        llm_repeat_indices=session_repeat_indices,
        llm_repeat_limit=session_repeat_limit,
        llm_samples_per_repeat=session_llm_samples_per_repeat,
        llm_validation_samples_per_repeat=session_llm_validation_samples_per_repeat,
        llm_test_samples_per_repeat=session_llm_test_samples_per_repeat,
        llm_max_calls=session_llm_max_calls,
        llm_api_replicates=session_llm_api_replicates,
        run_id=session_run_id,
        llm_model=session_llm_model,
        llm_memory_family_mode=session_llm_memory_family_mode,
        openai_api_path=session_openai_api_path,
        include_censored=session_include_censored,
        allow_capped_sensitivity=session_allow_capped_sensitivity,
        split_mode=session_split_mode or SESSION_SPLIT_CONFIG["default_mode"],
        resume_llm_run=session_resume,
    )


def run_phase_8(**kwargs):
    """Run only the corrected 4E bounded record-prefix observation study."""
    session_mode = str(kwargs.get("session_mode", "all")).strip().lower()
    if session_mode not in {"local", "llm"}:
        raise ValueError(
            "Phase 8 is deliberately isolated; choose --session-mode local or llm"
        )
    requested_feature_set = kwargs.get("session_feature_set")
    if requested_feature_set is not None and str(requested_feature_set).strip().lower() not in {
        "minimal",
    }:
        raise ValueError(
            "Phase 8 is restricted to --session-feature-set minimal; current "
            "Mercury contains full-record-dependent packet_idx_norm"
        )
    requested_sample_unit = kwargs.get("session_sample_unit")
    if requested_sample_unit is not None and str(requested_sample_unit).strip().lower() not in {
        "packet_prefix",
    }:
        raise ValueError(
            "Phase 8 is restricted to --session-sample-unit packet_prefix"
        )
    print_phase_banner("PHASE 8: Corrected 4E Bounded Record-Prefix Study")
    run_phase_7(
        **{
            **kwargs,
            "session_eval_mode": "balanced",
            "session_llm_context": "blind",
            "session_budget_profile": "corrected_4e",
            "session_feature_set": None,
            "session_sample_unit": None,
            "session_include_censored": False,
            "session_allow_capped_sensitivity": False,
            "session_split_mode": "source_balanced_5fold",
        }
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Corrected Phase 7 and Phase 8 network traffic metadata experiments"
        )
    )
    parser.add_argument("--phase", nargs="+", type=int, default=None,
                        help="Required phase(s): 0=download, 1=extract, "
                             "7=corrected session suite, 8=corrected prefix study")
    parser.add_argument("--provider", default="openai",
                        choices=["anthropic", "openai", "openrouter"])
    parser.add_argument("--dry-run", action="store_true",
                        help="Show prompts without making API calls")
    parser.add_argument("--rebuild-db", action="store_true",
                        help="Phase 1: delete traffic.db before re-extracting")
    parser.add_argument(
        "--max-pcap-packets", type=int, default=0, metavar="N",
        help="Phase 1 sensitivity cap on eligible TCP/UDP packets per PCAP; 0 means unlimited",
    )
    parser.add_argument(
        "--extraction-scope",
        choices=["all", "mnt", "mcfp", "mcfp_candidates"],
        default="all",
        help=(
            "Phase 1: all datasets, all mnt/ PCAPs, corrected primary MCFP PCAPs, "
            "or every frozen MCFP candidate for pre-model screening"
        ),
    )
    parser.add_argument(
        "--acquisition-scope",
        choices=["all", "corrected_mcfp", "corrected_mcfp_candidates"],
        default="all",
        help=(
            "Phase 0: legacy configured corpus or the predeclared corrected MCFP "
            "primary set, or the complete frozen candidate-screening universe"
        ),
    )
    parser.add_argument("--session-mode", dest="session_mode", default="all",
                        choices=["all", "local", "llm", "finetune"],
                        help=(
                            "Phase 7 subset to run (default: all); Phase 8 requires "
                            "an explicit local or llm mode"
                        ))
    parser.add_argument("--session-eval-mode", dest="session_eval_mode", default="balanced",
                        choices=["balanced", "deployment"],
                        help="Phase 7 evaluation mode: balanced scientific comparison "
                             "or class-presence-conditioned deployment-style testing")
    parser.add_argument(
        "--session-split-mode",
        choices=SESSION_SPLIT_CONFIG["modes"],
        default=SESSION_SPLIT_CONFIG["default_mode"],
        help=(
            "Phase 7 leakage boundary: source_balanced_5fold is the corrected primary "
            "same-source unseen-capture protocol; capture_disjoint_5fold is legacy"
        ),
    )
    parser.add_argument("--session-llm-context", dest="session_llm_context", default="both",
                        choices=["blind", "memory", "both"],
                        help="Phase 7 LLM context mode: blind prompts, training-split memory prompts, or both")
    parser.add_argument("--allow-large-llm-run", action="store_true",
                        help="Phase 7: explicitly allow large prompted LLM sweeps above the configured call threshold")
    parser.add_argument("--session-budget-profile", dest="session_budget_profile", default="full",
                        choices=sorted(SESSION_CONFIG.get("llm_budget_profiles", {"full": {}}).keys()),
                        help=(
                            "Phase 7 LLM budget profile. paper_primary is the "
                            "predeclared minimal whole-record comparison; paper_mercury "
                            "is its five-replicate Mercury-style companion and "
                            "paper_mercury_3rep is the immutable three-replicate "
                            "variant; paper_5k/"
                            "paper_6k are exploratory legacy-grid profiles; corrected_4e "
                            "is the isolated bounded record-prefix study."
                        ))
    parser.add_argument("--session-feature-set", dest="session_feature_set", metavar="FEATURE_SET", default=None,
                        help="Phase 7 LLM feature filter: all, minimal, mercury, combined, or comma-separated values")
    parser.add_argument("--session-sample-unit", dest="session_sample_unit", metavar="SAMPLE_UNIT", default=None,
                        help="Phase 7/8 LLM sample-unit filter: all, session_sequence, behavior_window, packet_ablation, packet_prefix, or comma-separated values")
    parser.add_argument("--session-window-seconds", dest="session_window_seconds", metavar="SECONDS", default=None,
                        help="Phase 7 LLM behavior-window filter: all or comma-separated numeric seconds, e.g. 5.0")
    parser.add_argument(
        "--session-prefix-packets",
        dest="session_prefix_packets",
        metavar="N[,N...]",
        default=None,
        help="Phase 8 packet observation budgets (default profile: 5,10,20,50)",
    )
    parser.add_argument(
        "--session-prefix-observation-policy",
        dest="session_prefix_observation_policy",
        choices=["first_n_packets", "up_to_n_or_extracted_record_end"],
        default=None,
        help="Phase 8 exact-N or first-up-to-N/extracted-record-end semantics",
    )
    parser.add_argument("--session-repeat-limit", dest="session_repeat_limit", metavar="N", type=int, default=None,
                        help="Phase 7 LLM: use only the first N frozen repeats")
    parser.add_argument("--session-repeat-indices", dest="session_repeat_indices", metavar="INDICES", default=None,
                        help="Phase 7 LLM: comma-separated frozen fold indices, e.g. 0,1,2,3,4")
    parser.add_argument("--session-llm-samples-per-repeat", dest="session_llm_samples_per_repeat", metavar="N", type=int, default=None,
                        help="Phase 7 LLM balanced mode: test samples per repeat")
    parser.add_argument("--session-llm-validation-samples-per-repeat", dest="session_llm_validation_samples_per_repeat", metavar="N", type=int, default=None,
                        help="Phase 7 LLM deployment mode: class-presence-conditioned validation decisions per fold")
    parser.add_argument("--session-llm-test-samples-per-repeat", dest="session_llm_test_samples_per_repeat", metavar="N", type=int, default=None,
                        help="Phase 7 LLM deployment mode: class-presence-conditioned test decisions per fold")
    parser.add_argument("--session-llm-max-calls", dest="session_llm_max_calls", metavar="N", type=int, default=None,
                        help="Phase 7 LLM: maximum planned decisions; HTTP retries can add attempts")
    parser.add_argument(
        "--session-llm-api-replicates", type=int, default=None, metavar="N",
        help=(
            "Phase 7 LLM: repeated full validation+test API calls on identical "
            "inputs; calls may be temporally or provider-cache correlated"
        ),
    )
    parser.add_argument(
        "--session-run-id", default=None, metavar="ID",
        help="Unique artifact/run identifier (generated when omitted)",
    )
    parser.add_argument(
        "--session-llm-model", default=None, metavar="MODEL_ID",
        help=(
            "OpenRouter model ID for Phase 7/8, for example paid z-ai/glm-5.2; "
            ":free routes are smoke-only and OpenAI/Anthropic remain pinned"
        ),
    )
    parser.add_argument(
        "--session-llm-memory-family-mode", choices=["neutral", "verified"],
        default=str(SESSION_CONFIG.get("llm_memory_family_mode", "neutral")),
        help="Keep family/scenario names out of memory prompts by default",
    )
    parser.add_argument(
        "--session-openai-api-path", choices=["responses"],
        default="responses", help="Corrected Phase 7 pins the OpenAI Responses API",
    )
    parser.add_argument(
        "--session-include-censored", action="store_true",
        help="Sensitivity analysis only: include sessions flagged as right-censored",
    )
    parser.add_argument(
        "--session-allow-capped-sensitivity", action="store_true",
        help=(
            "Sensitivity only: permit a separately extracted capped corrected "
            "MCFP database; primary runs continue to reject all caps"
        ),
    )
    parser.add_argument(
        "--session-resume", action="store_true",
        help=(
            "Resume the exact same Phase 7/8 LLM run ID from its append-only journal; "
            "completed terminal-invalid decisions are retained and never re-queried"
        ),
    )
    parser.add_argument("--finetuned-model", default=None,
                        help="Phase 7: evaluate a specific fine-tuned OpenAI model id")
    parser.add_argument("--start-finetune-job", action="store_true",
                        help="Phase 7: upload exported corpora and start an OpenAI fine-tuning job")
    args = parser.parse_args()

    print("=" * 70)
    print("Network Traffic Metadata Classification Research Pipeline")
    print("Corrected Phase 7 and Phase 8 host/time-proxy evaluation")
    print("Outputs are descriptive pipeline evidence, not forensic labels")
    print("=" * 70)

    if args.phase is None:
        parser.error("--phase is required; choose one or more of 0, 1, 7, or 8")
    phases = args.phase
    unsupported = sorted(set(phases) - {0, 1, 7, 8})
    if unsupported:
        parser.error(
            "this public repository supports only phases 0, 1, 7, and 8; "
            f"unsupported: {unsupported}"
        )

    if 0 in phases:
        run_phase_0(acquisition_scope=args.acquisition_scope)
    if 1 in phases:
        run_phase_1(
            rebuild_db=args.rebuild_db,
            max_pcap_packets=None if args.max_pcap_packets == 0 else args.max_pcap_packets,
            mnt_only=args.extraction_scope in {"mnt", "mcfp", "mcfp_candidates"},
            include_external_benign=args.extraction_scope in {"all", "mnt"},
            include_nonprimary_candidates=args.extraction_scope == "mcfp_candidates",
        )
    if 7 in phases:
        run_phase_7(provider=args.provider,
                    dry_run=args.dry_run,
                    session_mode=args.session_mode,
                    finetuned_model=args.finetuned_model,
                    start_finetune_job=args.start_finetune_job,
                    session_eval_mode=args.session_eval_mode,
                    session_llm_context=args.session_llm_context,
                    allow_large_llm_run=args.allow_large_llm_run,
                    session_budget_profile=args.session_budget_profile,
                    session_feature_set=args.session_feature_set,
                    session_sample_unit=args.session_sample_unit,
                    session_window_seconds=args.session_window_seconds,
                    session_prefix_packets=args.session_prefix_packets,
                    session_prefix_observation_policy=args.session_prefix_observation_policy,
                    session_repeat_indices=args.session_repeat_indices,
                    session_repeat_limit=args.session_repeat_limit,
                    session_llm_samples_per_repeat=args.session_llm_samples_per_repeat,
                    session_llm_validation_samples_per_repeat=args.session_llm_validation_samples_per_repeat,
                    session_llm_test_samples_per_repeat=args.session_llm_test_samples_per_repeat,
                    session_llm_max_calls=args.session_llm_max_calls,
                    session_llm_api_replicates=args.session_llm_api_replicates,
                    session_run_id=args.session_run_id,
                    session_llm_model=args.session_llm_model,
                    session_llm_memory_family_mode=args.session_llm_memory_family_mode,
                    session_openai_api_path=args.session_openai_api_path,
                    session_include_censored=args.session_include_censored,
                    session_allow_capped_sensitivity=args.session_allow_capped_sensitivity,
                    session_split_mode=args.session_split_mode,
                    session_resume=args.session_resume)
    if 8 in phases:
        run_phase_8(provider=args.provider,
                    dry_run=args.dry_run,
                    session_mode=args.session_mode,
                    finetuned_model=None,
                    start_finetune_job=False,
                    session_eval_mode="balanced",
                    session_llm_context="blind",
                    allow_large_llm_run=args.allow_large_llm_run,
                    session_budget_profile="corrected_4e",
                    session_feature_set=args.session_feature_set,
                    session_sample_unit=args.session_sample_unit,
                    session_window_seconds=None,
                    session_prefix_packets=args.session_prefix_packets,
                    session_prefix_observation_policy=args.session_prefix_observation_policy,
                    session_repeat_indices=args.session_repeat_indices,
                    session_repeat_limit=args.session_repeat_limit,
                    session_llm_samples_per_repeat=args.session_llm_samples_per_repeat,
                    session_llm_validation_samples_per_repeat=None,
                    session_llm_test_samples_per_repeat=None,
                    session_llm_max_calls=args.session_llm_max_calls,
                    session_llm_api_replicates=args.session_llm_api_replicates,
                    session_run_id=args.session_run_id,
                    session_llm_model=args.session_llm_model,
                    session_llm_memory_family_mode="neutral",
                    session_openai_api_path=args.session_openai_api_path,
                    session_include_censored=False,
                    session_allow_capped_sensitivity=False,
                    session_split_mode="source_balanced_5fold",
                    session_resume=args.session_resume)

    print("\n" + "=" * 70)
    print("Pipeline complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
