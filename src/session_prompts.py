#!/usr/bin/env python3
"""Prompt builders shared across Session zero-shot and fine-tuned baselines."""

from __future__ import annotations

import json

from src.session_dataset import FEATURE_SET_DESCRIPTIONS, get_feature_columns


def build_system_prompt(feature_set: str, sample_unit: str) -> str:
    feature_desc = FEATURE_SET_DESCRIPTIONS[feature_set]
    response_schema = (
        'Return strict JSON only: {"classification":"policy_positive"|'
        '"policy_negative",'
        '"confidence":0.0-1.0,"reasoning":"<=20 words"}'
    )
    base = (
        "You are a network security analyst evaluating encrypted or "
        "side-channel-only traffic metadata. "
        "You must classify the sample using only the provided metadata, without "
        "assuming payload visibility. In this experiment, policy_positive denotes "
        "an eligible post-boundary session involving the documented infected host; "
        "policy_negative denotes another eligible session from the same MCFP capture. "
        "These neutral tokens are reproducible policy labels, not forensic flow "
        "ground truth.\n\n"
        f"Feature configuration: {feature_set}\n"
        f"Description: {feature_desc}\n"
    )
    if sample_unit == "packet_ablation":
        return (
            base
            + "The sample is one derived packet row. Some fields depend on the "
            + "preceding packet and normalized position uses the extracted session.\n"
            + response_schema
        )
    if sample_unit == "session_sequence":
        return (
            base
            + "The sample is an eligible extracted record summarized as an ordered list of "
            + "contiguous packet-segment profiles. Each segment covers a block of "
            + "packets in arrival order, so you can reason across all packets retained "
            + "for the extracted record.\n"
            + response_schema
        )
    if sample_unit == "packet_prefix":
        return (
            base
            + "The sample contains the earliest observed packet rows in arrival order. "
            + "Use only the packet evidence shown and do not assume that it represents "
            + "a complete network session.\n"
            + response_schema
        )
    if sample_unit == "behavior_window":
        return (
            base
            + "The sample is an eligible extracted record summarized as an ordered list "
            + "of fixed-duration behavior windows, so you can reason about "
            + "patterns such as periodic callbacks and delayed beaconing. "
            + "Very long sessions may compress adjacent windows into ordered "
            + "bins while preserving counts and timing coverage.\n"
            + response_schema
        )
    raise ValueError(f"Unknown sample_unit={sample_unit!r}")


def build_user_prompt(row: dict) -> str:
    sample_unit = str(row["sample_unit"])
    feature_set = str(row["feature_set"])
    if sample_unit == "packet_ablation":
        return (
            "Classify the following derived packet-row metadata sample.\n\n"
            f"Feature names: {json.dumps(get_feature_columns(feature_set))}\n"
            f"Packet: {row['sequence_json']}\n"
        )

    if sample_unit == "session_sequence":
        return (
            "Classify the following eligible extracted network record. "
            "The session is represented as ordered packet-segment summaries so "
            "all packets retained for this record are represented.\n\n"
            f"Feature names: {json.dumps(get_feature_columns(feature_set))}\n"
            f"Session summary: {row['sequence_json']}\n"
        )

    if sample_unit == "packet_prefix":
        return (
            "Classify the following bounded record-prefix observation of an eligible "
            "extracted network record. Packet rows are shown in arrival order.\n\n"
            f"Feature names: {json.dumps(get_feature_columns(feature_set))}\n"
            f"Observed packet rows: {row['sequence_json']}\n"
        )

    if sample_unit == "behavior_window":
        window_seconds = float(row.get("window_seconds", 0.0) or 0.0)
        return (
            f"Classify the following eligible extracted network record represented as "
            f"ordered {window_seconds:.1f}-second behavior windows.\n\n"
            f"Feature names: {json.dumps(get_feature_columns(feature_set))}\n"
            f"Behavior-window summary: {row['sequence_json']}\n"
        )

    raise ValueError(f"Unknown sample_unit={sample_unit!r}")


def build_supervised_label(is_malicious: int) -> str:
    label = "policy_positive" if int(is_malicious) == 1 else "policy_negative"
    rationale = (
        "Training sample with a positive documented policy label."
        if label == "policy_positive"
        else "Training sample with a negative documented policy label."
    )
    return json.dumps(
        {
            "classification": label,
            "confidence": 1.0,
            "reasoning": rationale,
        },
        separators=(",", ":"),
    )
