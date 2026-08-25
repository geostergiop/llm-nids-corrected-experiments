#!/usr/bin/env python3
"""
Phase 1: Feature Extraction Pipeline.

Two extraction paths:
  Path A: From botnet pcap files (Scapy) → packet-level side-channel features
  Path B: From binetflow labeled files → flow-level features with ground truth labels
  Path C: From mnt/ pre-existing pcaps → benign (mnt/benign/) and malware (mnt/attack_pcap/)

Both paths compute the 5 ESORICS side-channel features:
  1. Packet Size (Ps)
  2. Payload Size (PAs)
  3. Payload Ratio (Pr = PAs / Ps)
  4. Ratio to Previous Packet (Rpp = Pp / PPs)
  5. Time Difference (Td = Pt - PPt)
"""

import sys
import csv
import re
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
from configs.config import (
    CTU13_SCENARIOS, CTU_EXTENDED_SCENARIOS, RAW_DIR, DB_PATH, CTU_BASE_URL,
    FAMILY_GROUPS, FAMILY_TO_GROUP, MNT_BENIGN_DIR, MNT_ATTACK_DIR,
    MNT_ATTACK_FAMILIES, MNT_ATTACK_METADATA, MNT_PRIMARY_ATTACK_METADATA,
    FLOW_TIMEOUTS, TCP_CLOSED_GRACE_SECONDS,
    ENCRYPTED_PORTS, MAX_PCAP_PACKETS
)
from src.database import (
    init_db, register_dataset, insert_session, insert_packets_batch,
    update_dataset_extraction_metadata, get_dataset_stats
)

try:
    from scapy.all import PcapReader, TCP, UDP, IP, IPv6, Raw, conf
    conf.verb = 0  # suppress scapy warnings
    HAS_SCAPY = True
except ImportError:
    HAS_SCAPY = False
    print("[WARN] Scapy not installed. PCAP extraction disabled.")
    print("       Install with: pip install scapy")


def compute_side_channel_features(packet_size: int, payload_size: int,
                                   prev_packet_size: int | None,
                                   prev_time: float | None,
                                   current_time: float) -> tuple:
    """
    Compute the 5 ESORICS side-channel features for a single packet.

    Returns: (packet_size, payload_size, payload_ratio, ratio_to_prev, time_diff)
    """
    # Pr = PAs / Ps (avoid div by zero)
    payload_ratio = payload_size / packet_size if packet_size > 0 else 0.0

    # Rpp = Pp / PPs (0 for first packet in session)
    if prev_packet_size is not None and prev_packet_size > 0:
        ratio_to_prev = packet_size / prev_packet_size
    else:
        ratio_to_prev = 0.0

    # Td = Pt - PPt (0 for first packet in session)
    if prev_time is not None:
        time_diff = current_time - prev_time
    else:
        time_diff = 0.0

    return (packet_size, payload_size, payload_ratio, ratio_to_prev, time_diff)


# ============================================================================
# PATH A: Extract from PCAP files using Scapy
# ============================================================================

TCP_SYN = 0x02
TCP_ACK = 0x10
TCP_FIN = 0x01
TCP_RST = 0x04


def _normalize_session_key(src_ip: str, dst_ip: str,
                            src_port: int, dst_port: int,
                            proto: str) -> tuple:
    """Return a canonical bidirectional 5-tuple key."""
    if (src_ip, src_port) <= (dst_ip, dst_port):
        return (src_ip, dst_ip, src_port, dst_port, proto.lower())
    return (dst_ip, src_ip, dst_port, src_port, proto.lower())


def _extract_packet_record(pkt) -> dict | None:
    """
    Convert a Scapy packet to a lightweight record used by the sessioniser.

    The returned dict contains only the metadata needed to build flows, which
    makes the flow-boundary logic independently testable.
    """
    if not pkt.haslayer(IP) and not pkt.haslayer(IPv6):
        return None

    ip = pkt[IP] if pkt.haslayer(IP) else pkt[IPv6]

    if pkt.haslayer(TCP):
        proto = "tcp"
        transport = pkt[TCP]
        tcp_flags = int(getattr(transport, "flags", 0))
    elif pkt.haslayer(UDP):
        proto = "udp"
        transport = pkt[UDP]
        tcp_flags = 0
    else:
        return None

    src_ip = ip.src
    dst_ip = ip.dst
    src_port = int(transport.sport)
    dst_port = int(transport.dport)
    pkt_size = int(len(pkt))
    payload_size = int(len(pkt[Raw].load)) if pkt.haslayer(Raw) else 0
    timestamp = float(pkt.time)

    return {
        "base_key": _normalize_session_key(src_ip, dst_ip, src_port, dst_port, proto),
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "src_port": src_port,
        "dst_port": dst_port,
        "proto": proto,
        "packet_size": pkt_size,
        "payload_size": payload_size,
        "timestamp": timestamp,
        "is_encrypted": int(src_port in ENCRYPTED_PORTS or dst_port in ENCRYPTED_PORTS),
        "tcp_flags": tcp_flags,
    }


def _start_flow_state(packet: dict, flow_index: int) -> dict:
    return {
        "flow_index": flow_index,
        "initiator_ip": packet["src_ip"],
        "initiator_port": packet["src_port"],
        "responder_ip": packet["dst_ip"],
        "responder_port": packet["dst_port"],
        "proto": packet["proto"],
        "last_ts": packet["timestamp"],
        "packet_count": 0,
        "saw_responder_packet": False,
        "saw_connection_activity": False,
        "closed": False,
        "close_ts": None,
    }


def _flow_timeout(proto: str) -> float:
    return float(FLOW_TIMEOUTS.get(str(proto).lower(), FLOW_TIMEOUTS.get("tcp", 120.0)))


def _should_rotate_flow(state: dict | None, packet: dict) -> tuple[bool, str | None]:
    if state is None:
        return True, "new_flow"

    idle_for = float(packet["timestamp"] - state["last_ts"])
    if idle_for > _flow_timeout(packet["proto"]):
        return True, "timeout"

    if packet["proto"] == "tcp":
        flags = int(packet.get("tcp_flags", 0) or 0)
        syn_no_ack = bool(flags & TCP_SYN) and not bool(flags & TCP_ACK)
        # Any number of same-direction SYN retransmissions belongs to the
        # initial handshake. Rotate only after reverse-direction or non-SYN
        # connection activity proves that the preceding connection progressed.
        if syn_no_ack and bool(state.get("saw_connection_activity")):
            return True, "syn_reuse"
        if state.get("closed") and state.get("close_ts") is not None:
            if packet["timestamp"] - state["close_ts"] > TCP_CLOSED_GRACE_SECONDS:
                return True, "post_close"

    return False, None


def _update_flow_state(state: dict, packet: dict) -> None:
    state["last_ts"] = packet["timestamp"]
    state["packet_count"] += 1
    if packet["proto"] == "tcp":
        flags = int(packet.get("tcp_flags", 0) or 0)
        from_responder = (
            packet["src_ip"] == state["responder_ip"]
            and int(packet["src_port"]) == int(state["responder_port"])
        )
        syn_no_ack = bool(flags & TCP_SYN) and not bool(flags & TCP_ACK)
        if from_responder:
            state["saw_responder_packet"] = True
        if from_responder or not syn_no_ack:
            state["saw_connection_activity"] = True
        if flags & (TCP_FIN | TCP_RST):
            state["closed"] = True
            state["close_ts"] = packet["timestamp"]


def sessionize_packet_records(records) -> list[dict]:
    """
    Split packet records into connection instances using inactivity timeouts and
    TCP connection-boundary signals.

    Returns a list of session dicts:
      {"state": state_dict, "packets": [packet_record, ...]}
    """
    active: dict[tuple, dict] = {}
    flow_counters: dict[tuple, int] = defaultdict(int)
    sessions: dict[tuple, dict] = {}

    for packet in records:
        base_key = packet["base_key"]
        state = active.get(base_key)
        rotate, _reason = _should_rotate_flow(state, packet)
        if rotate:
            flow_counters[base_key] += 1
            state = _start_flow_state(packet, flow_counters[base_key])
            active[base_key] = state
            flow_id = (base_key, state["flow_index"])
            sessions[flow_id] = {
                "base_key": base_key,
                "flow_id": flow_id,
                "state": state,
                "packets": [],
                "is_right_censored": False,
                "censor_reason": "",
            }
        else:
            flow_id = (base_key, state["flow_index"])

        sessions[flow_id]["packets"].append(packet)
        _update_flow_state(state, packet)

    return list(sessions.values())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_pcap_sha256(path: Path, expected_sha256: str) -> str:
    """Hash the current file and fail closed before cached rows can be reused."""
    expected = str(expected_sha256 or "").strip().lower()
    observed = _file_sha256(path)
    if expected and observed != expected:
        raise RuntimeError(
            f"PCAP checksum mismatch for {path.name}: {observed} != {expected}"
        )
    return observed


def _extraction_config_hash(
    *,
    pcap_sha256: str,
    max_packets: int | None,
    source_domain: str,
    label_metadata: dict | None,
) -> str:
    """Fingerprint every input that can change corrected extraction semantics."""
    resolved_cap = None if max_packets is None or int(max_packets) <= 0 else int(max_packets)
    semantic_label_metadata = (
        {
            str(key): value
            for key, value in label_metadata.items()
            if key not in {"included_in_primary", "primary_exclusion_reason"}
        }
        if label_metadata is not None
        else None
    )
    payload = {
        "schema": "pcap_session_extraction_v4",
        "pcap_sha256": str(pcap_sha256),
        "packet_cap": resolved_cap,
        "source_domain": str(source_domain),
        "flow_timeouts": {str(key): float(value) for key, value in FLOW_TIMEOUTS.items()},
        "tcp_closed_grace_seconds": float(TCP_CLOSED_GRACE_SECONDS),
        "tcp_syn_reuse_policy": (
            "rotate_only_after_reverse_or_non_syn_connection_activity_v2"
        ),
        # Corpus-selection decisions and human-readable exclusion reasons do
        # not change packet parsing, sessionization, or proxy labels. Keeping
        # them out of this fingerprint lets a frozen candidate extraction be
        # promoted reproducibly without pretending its data changed.
        "label_metadata": semantic_label_metadata,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _mark_right_censored_sessions(
    sessions: list[dict], trailing_first_by_key: dict[tuple, dict]
) -> int:
    """Mark prefix sessions whose connection continues after an extraction cap.

    The first eligible post-cap packet for an active canonical five-tuple is
    sufficient: if it does not trigger the normal timeout/SYN/close rotation,
    the retained session is a truncated prefix.  This is more precise than
    treating every session active at the cutoff as censored.
    """
    latest_by_key: dict[tuple, dict] = {}
    for session in sessions:
        latest_by_key[session["base_key"]] = session
    marked = 0
    for base_key, session in latest_by_key.items():
        trailing = trailing_first_by_key.get(base_key)
        if trailing is None:
            continue
        rotate, _reason = _should_rotate_flow(session["state"], trailing)
        if not rotate:
            session["is_right_censored"] = True
            session["censor_reason"] = "connection_continues_after_packet_cap"
            marked += 1
    return marked


def _host_time_session_label(session: dict, metadata: dict) -> dict:
    """Apply the documented MCFP infected-host/infection-time policy."""
    infected_ip = str(metadata["infected_ip"])
    if "infection_offset_seconds" not in metadata:
        raise ValueError("MCFP label metadata must include a PCAP-relative infection offset")
    infection_offset = float(metadata["infection_offset_seconds"])
    boundary_type = str(metadata.get("infection_boundary_type", "")).strip()
    if boundary_type not in {"infection_start", "last_preinfection_packet"}:
        raise ValueError(
            "MCFP label metadata must identify infection_boundary_type as "
            "'infection_start' or 'last_preinfection_packet'"
        )
    timestamps = [float(packet["timestamp"]) for packet in session["packets"]]
    first_ts = min(timestamps)
    last_ts = max(timestamps)
    involves_infected_host = any(
        packet["src_ip"] == infected_ip or packet["dst_ip"] == infected_ip
        for packet in session["packets"]
    )
    policy = "mcfp_infected_host_and_time_boundary_v2"
    if not involves_infected_host:
        return {
            "is_malicious": 0,
            "label": "policy-negative-noninfected-host",
            "family": "",
            "label_source": "documented_host_time_policy",
            "label_policy": policy,
            "label_status": "included",
            "label_is_eligible": 1,
        }
    if boundary_type == "infection_start":
        crosses_boundary = first_ts < infection_offset <= last_ts
        entirely_preinfection = last_ts < infection_offset
    else:
        # Upstream gives the timestamp of the last known pre-infection packet,
        # so equality remains pre-infection and post-infection begins strictly
        # after the boundary.
        crosses_boundary = first_ts <= infection_offset < last_ts
        entirely_preinfection = last_ts <= infection_offset
    if crosses_boundary:
        return {
            "is_malicious": 0,
            "label": "excluded-crosses-infection-boundary",
            "family": "",
            "label_source": "documented_host_time_policy",
            "label_policy": policy,
            "label_status": "excluded_ambiguous",
            "label_is_eligible": 0,
        }
    if entirely_preinfection:
        return {
            "is_malicious": 0,
            "label": "policy-negative-preinfection",
            "family": "",
            "label_source": "documented_host_time_policy",
            "label_policy": policy,
            "label_status": "included",
            "label_is_eligible": 1,
        }
    return {
        "is_malicious": 1,
        "label": "policy-positive-infected-host-postinfection",
        "family": str(metadata["family"]),
        "label_source": "documented_host_time_policy",
        "label_policy": policy,
        "label_status": "included",
        "label_is_eligible": 1,
    }


def _validate_pcap_timestamp_basis(
    first_frame_timestamp: float | None, metadata: dict
) -> None:
    """Fail closed if an audited relative-time policy meets an incompatible PCAP."""
    if str(metadata.get("pcap_timestamp_basis", "")) != "pcap_relative_seconds":
        raise ValueError("Unsupported or missing pcap_timestamp_basis")
    if first_frame_timestamp is None or not math.isfinite(float(first_frame_timestamp)):
        raise ValueError("Unable to establish the first raw PCAP frame timestamp")
    first_timestamp = float(first_frame_timestamp)
    boundary = float(metadata["infection_offset_seconds"])
    if first_timestamp < -1e-3 or first_timestamp > boundary:
        raise ValueError(
            "PCAP timestamps are incompatible with the audited relative-time infection "
            f"boundary: first_frame={first_timestamp}, boundary={boundary}"
        )


def _capture_session_label(
    session: dict,
    *,
    is_malicious: int,
    malware_family: str,
    label_metadata: dict | None,
) -> dict:
    if label_metadata is not None:
        return _host_time_session_label(session, label_metadata)
    return {
        "is_malicious": int(is_malicious),
        "label": f"{'Malicious' if is_malicious else 'Normal'}-{malware_family}",
        "family": malware_family if is_malicious else "",
        "label_source": "capture_directory_assumption",
        "label_policy": "legacy_whole_capture_label",
        "label_status": "included",
        "label_is_eligible": 1,
    }


def extract_from_pcap(pcap_path: Path, conn, dataset_id: int,
                      is_malicious: int, malware_family: str,
                      max_packets: int | None = MAX_PCAP_PACKETS, *,
                      source_domain: str = "",
                      label_metadata: dict | None = None) -> dict:
    """Extract side-channel features from a PCAP file with improved sessionisation."""
    if not HAS_SCAPY:
        raise RuntimeError("Scapy required for PCAP extraction")

    print(f"    Parsing PCAP: {pcap_path.name} ...")

    expected_sha256 = str((label_metadata or {}).get("pcap_sha256") or "")
    observed_sha256 = (
        _verified_pcap_sha256(pcap_path, expected_sha256)
        if expected_sha256
        else ""
    )

    packet_records: list[dict] = []
    raw_frame_count = 0
    pcap_start_timestamp: float | None = None
    eligible_packet_count = 0
    trailing_first_by_key: dict[tuple, dict] = {}
    cap_reached = False
    cutoff_timestamp: float | None = None
    resolved_cap = None if max_packets is None or int(max_packets) <= 0 else int(max_packets)

    try:
        with PcapReader(str(pcap_path)) as reader:
            for pkt in reader:
                raw_frame_count += 1
                if pcap_start_timestamp is None:
                    pcap_start_timestamp = float(pkt.time)
                record = _extract_packet_record(pkt)
                if record is None:
                    continue
                eligible_packet_count += 1
                if resolved_cap is None or len(packet_records) < resolved_cap:
                    packet_records.append(record)
                    cutoff_timestamp = float(record["timestamp"])
                    if len(packet_records) % 50_000 == 0:
                        print(f"      Processed {len(packet_records)} retained packets...")
                else:
                    cap_reached = True
                    trailing_first_by_key.setdefault(record["base_key"], record)
    except Exception as e:
        raise RuntimeError(f"Failed to parse {pcap_path.name}: {e}") from e

    if label_metadata is not None:
        _validate_pcap_timestamp_basis(pcap_start_timestamp, label_metadata)

    sessions = sessionize_packet_records(packet_records)
    censored_sessions = _mark_right_censored_sessions(sessions, trailing_first_by_key)

    total_inserted_packets = 0
    total_sessions = 0
    for session in sessions:
        pkt_list = session["packets"]
        state = session["state"]
        if len(pkt_list) < 2:
            continue

        session_label = _capture_session_label(
            session,
            is_malicious=is_malicious,
            malware_family=malware_family,
            label_metadata=label_metadata,
        )
        session_is_malicious = int(session_label["is_malicious"])

        session_encrypted = any(int(p["is_encrypted"]) == 1 for p in pkt_list)
        session_id = insert_session(
            conn,
            dataset_id,
            state["initiator_ip"],
            state["responder_ip"],
            state["initiator_port"],
            state["responder_port"],
            state["proto"],
            is_malicious=session_is_malicious,
            label=str(session_label["label"]),
            malware_family=str(session_label["family"]),
            is_encrypted=int(session_encrypted),
            source_domain=source_domain,
            label_source=str(session_label["label_source"]),
            label_policy=str(session_label["label_policy"]),
            label_status=str(session_label["label_status"]),
            label_is_eligible=int(session_label["label_is_eligible"]),
            is_right_censored=int(session["is_right_censored"]),
            censor_reason=str(session["censor_reason"]),
            first_packet_ts=float(min(packet["timestamp"] for packet in pkt_list)),
            last_packet_ts=float(max(packet["timestamp"] for packet in pkt_list)),
        )

        prev_size = None
        prev_time = None
        packet_rows = []
        for idx, packet in enumerate(sorted(pkt_list, key=lambda p: p["timestamp"])):
            ps, pas, pr, rpp, td = compute_side_channel_features(
                packet["packet_size"],
                packet["payload_size"],
                prev_size,
                prev_time,
                packet["timestamp"],
            )
            direction = (
                "outgoing"
                if packet["src_ip"] == state["initiator_ip"] and packet["src_port"] == state["initiator_port"]
                else "incoming"
            )
            packet_rows.append((
                session_id,
                idx,
                ps,
                pas,
                pr,
                rpp,
                td,
                packet["timestamp"],
                direction,
                session_is_malicious,
            ))
            prev_size = packet["packet_size"]
            prev_time = packet["timestamp"]

        insert_packets_batch(conn, packet_rows)
        total_inserted_packets += len(packet_rows)
        total_sessions += 1
        if total_sessions % 500 == 0:
            conn.commit()

    if not observed_sha256:
        observed_sha256 = _file_sha256(pcap_path)
    extraction_config_hash = _extraction_config_hash(
        pcap_sha256=observed_sha256,
        max_packets=resolved_cap,
        source_domain=source_domain,
        label_metadata=label_metadata,
    )
    update_dataset_extraction_metadata(
        conn,
        dataset_id,
        pcap_sha256=observed_sha256,
        extraction_config_hash=extraction_config_hash,
        raw_frame_count=raw_frame_count,
        eligible_packet_count=eligible_packet_count,
        retained_packet_count=len(packet_records),
        extracted_session_count=total_sessions,
        inserted_packet_count=total_inserted_packets,
        packet_cap=resolved_cap,
        cap_reached=cap_reached,
        pcap_start_timestamp=pcap_start_timestamp,
        cutoff_timestamp=cutoff_timestamp,
    )
    conn.commit()
    return {
        "packets": total_inserted_packets,
        "sessions": total_sessions,
        "raw_frames": raw_frame_count,
        "eligible_packets": eligible_packet_count,
        "retained_packets": len(packet_records),
        "cap_reached": cap_reached,
        "pcap_start_timestamp": pcap_start_timestamp,
        "right_censored_sessions": censored_sessions,
    }


# ============================================================================
# PATH B: Extract from binetflow labeled files
# ============================================================================

def parse_binetflow_line(line: str) -> dict | None:
    """
    Parse a single line from a CTU binetflow labeled file.

    Format varies but typical columns:
    StartTime,Dur,Proto,SrcAddr,Sport,Dir,DstAddr,Dport,State,
    sTos,dTos,TotPkts,TotBytes,SrcBytes,Label

    Returns dict with parsed fields or None if unparseable.
    """
    parts = line.strip().split(",")
    if len(parts) < 14:
        return None

    try:
        record = {
            "start_time": parts[0].strip(),
            "duration":   float(parts[1].strip()) if parts[1].strip() else 0.0,
            "proto":      parts[2].strip().lower(),
            "src_addr":   parts[3].strip(),
            "src_port":   parts[4].strip(),
            "direction":  parts[5].strip(),
            "dst_addr":   parts[6].strip(),
            "dst_port":   parts[7].strip(),
            "state":      parts[8].strip(),
            "s_tos":      parts[9].strip(),
            "d_tos":      parts[10].strip(),
            "tot_pkts":   int(parts[11].strip()) if parts[11].strip() else 0,
            "tot_bytes":  int(parts[12].strip()) if parts[12].strip() else 0,
            "src_bytes":  int(parts[13].strip()) if parts[13].strip() else 0,
            "label":      parts[14].strip() if len(parts) > 14 else "",
        }
        return record
    except (ValueError, IndexError):
        return None


def classify_binetflow_label(label: str) -> tuple:
    """
    Classify a binetflow label into (is_malicious: int, label_type: str).

    CTU-13 binetflow files prefix every label with "flow=" (e.g.
    "flow=From-Botnet-V42-Label42").  Some older files omit this prefix.
    Both formats are handled by stripping the prefix before matching.

    CTU-13 label semantics:
      - "From-Botnet*" → malicious (1)
      - "From-Normal*" → normal   (0)
      - "To-Botnet*"   → skip (-1): responses to the infected host, not
                         botnet-initiated traffic. Labelling them malicious
                         would contaminate the class with reply-traffic
                         characteristics that differ from initiating flows.
      - "Background"   → skip (-1): ambiguous mixed traffic
      - anything else  → skip (-1): unknown, do not assume a label
    """
    label_lower = label.lower().strip()

    # Strip CTU-13 "flow=" prefix (present in all official CTU binetflow files)
    if label_lower.startswith("flow="):
        label_lower = label_lower[5:]
    elif label_lower.startswith("label="):
        label_lower = label_lower[6:]

    if label_lower.startswith("from-botnet"):
        return (1, "botnet")
    elif label_lower.startswith("from-normal"):
        return (0, "normal")
    elif label_lower.startswith("background"):
        return (-1, "background")
    else:
        # Covers "To-Botnet", "To-Normal", and any unknown variants.
        return (-1, "unknown")


def extract_from_binetflow(binetflow_path: Path, conn, dataset_id: int,
                            malware_family: str, infected_ip: str = "",
                            max_flows: int = 100_000) -> dict:
    """
    Extract features from a CTU binetflow labeled file.

    Since binetflow provides FLOW-level data (not packet-level), we create
    synthetic packet-level features from the flow aggregates:

      - packet_size   = tot_bytes / tot_pkts  (avg packet size in flow)
      - payload_size  = avg_pkt_size - header_overhead
      - payload_ratio = payload_size / packet_size
      - ratio_to_prev = 0.0 — each binetflow entry is a separate session;
                        there is no prior packet to compare against
      - time_diff     = flow_duration / (tot_pkts - 1)  (avg inter-packet gap)
    """
    print(f"    Parsing binetflow: {binetflow_path.name} ...")

    stats = {"malicious": 0, "normal": 0, "skipped": 0, "sessions": 0}

    with open(binetflow_path, "r", errors="replace") as f:
        lines = f.readlines()

    # Skip header if present
    start_idx = 0
    if lines and ("StartTime" in lines[0] or "start" in lines[0].lower()):
        start_idx = 1

    flow_count = 0
    for line in lines[start_idx:]:
        if flow_count >= max_flows:
            break

        record = parse_binetflow_line(line)
        if not record:
            continue

        is_malicious, label_type = classify_binetflow_label(record["label"])
        if is_malicious == -1:
            stats["skipped"] += 1
            continue

        if record["tot_pkts"] <= 0 or record["tot_bytes"] <= 0:
            continue

        try:
            src_port = int(record["src_port"]) if record["src_port"].isdigit() else 0
            dst_port = int(record["dst_port"]) if record["dst_port"].isdigit() else 0
        except ValueError:
            src_port = 0
            dst_port = 0

        is_encrypted = 1 if dst_port in (443, 993, 995, 465, 8443) or \
                           src_port in (443, 993, 995, 465, 8443) else 0

        family = malware_family if is_malicious else ""
        session_id = insert_session(
            conn, dataset_id,
            record["src_addr"], record["dst_addr"],
            src_port, dst_port, record["proto"],
            is_malicious=is_malicious,
            label=record["label"],
            malware_family=family,
            is_encrypted=is_encrypted
        )
        stats["sessions"] += 1

        # Synthetic packet-level features from flow aggregates
        avg_pkt_size = record["tot_bytes"] / record["tot_pkts"]
        # Subtract per-packet header overhead to estimate payload
        header_overhead = 40 if record["proto"] == "tcp" else 28
        avg_payload_size = max(0.0, avg_pkt_size - header_overhead)

        # Average inter-packet gap within the flow
        if record["tot_pkts"] > 1 and record["duration"] > 0:
            avg_time_diff = record["duration"] / (record["tot_pkts"] - 1)
        else:
            avg_time_diff = 0.0

        # Each binetflow entry is an independent session.
        # Pass prev_packet_size=None so ratio_to_prev=0.0 (no cross-flow
        # contamination from adjacent, unrelated flow records).
        ps, pas, pr, rpp, td = compute_side_channel_features(
            int(avg_pkt_size), int(avg_payload_size),
            None,  # prev_packet_size: no prior packet in this session
            None,  # prev_time: not applicable at flow level
            0.0
        )
        # Replace td with the proper average inter-packet time for this flow
        td = avg_time_diff

        packet_records = [(
            session_id, 0, int(avg_pkt_size), int(avg_payload_size),
            pr, rpp, td, 0.0, "bidirectional", is_malicious
        )]
        insert_packets_batch(conn, packet_records)

        if is_malicious:
            stats["malicious"] += 1
        else:
            stats["normal"] += 1

        flow_count += 1
        if flow_count % 10_000 == 0:
            conn.commit()
            print(f"      Processed {flow_count} flows: "
                  f"{stats['malicious']} malicious, {stats['normal']} normal")

    conn.commit()
    return stats


# ============================================================================
# PATH C: Extract from mnt/ pre-existing pcap captures
# ============================================================================

def extract_mnt_pcaps(
    conn,
    *,
    max_pcap_packets: int | None = MAX_PCAP_PACKETS,
    include_external_benign: bool = True,
    include_nonprimary_candidates: bool = False,
) -> dict:
    """
    Extract side-channel features from the PCAP files under mnt/.

    The external benign directory is a legacy capture-level assumption. MCFP
    captures are mixed and are labeled session by session with the audited
    infected-host/infection-time policy.

    Returns aggregate stats {"sessions": int, "packets": int}.
    """
    if not HAS_SCAPY:
        print("[SKIP] Scapy not available - cannot process mnt/ pcaps.")
        return {"sessions": 0, "packets": 0}

    total = {"sessions": 0, "packets": 0}

    # ---- Benign pcaps ----
    benign_pcaps = (
        sorted(MNT_BENIGN_DIR.glob("*.pcap")) if include_external_benign else []
    )
    if not include_external_benign:
        print("  [SKIP] External benign corpus excluded from source-balanced rerun")
    elif not benign_pcaps:
        print(f"  [WARN] No pcap files found in {MNT_BENIGN_DIR}")
    else:
        print(f"\n--- Processing {len(benign_pcaps)} benign pcap(s) from mnt/benign/ ---")
        for pcap_path in benign_pcaps:
            benign_pcap_sha256 = _file_sha256(pcap_path)
            dataset_name = f"mnt-benign-{pcap_path.stem}"
            dataset_id = register_dataset(
                conn, dataset_name, "", "normal_traffic", str(MNT_BENIGN_DIR),
                source_domain="hikari", capture_role="external_benign"
            )
            if _validated_cached_extraction(
                conn,
                dataset_id,
                expected_label_policy="legacy_whole_capture_label",
                expected_packet_cap=max_pcap_packets,
                expected_pcap_sha256=benign_pcap_sha256,
                expected_extraction_config_hash=_extraction_config_hash(
                    pcap_sha256=benign_pcap_sha256,
                    max_packets=max_pcap_packets,
                    source_domain="hikari",
                    label_metadata=None,
                ),
            ):
                print(f"    [CACHED] {pcap_path.name} already in DB - skipping")
                continue
            stats = extract_from_pcap(
                pcap_path, conn, dataset_id,
                is_malicious=0, malware_family="",
                max_packets=max_pcap_packets,
                source_domain="hikari",
            )
            print(f"    -> {stats['sessions']} sessions, {stats['packets']} packets")
            total["sessions"] += stats["sessions"]
            total["packets"]  += stats["packets"]

    # ---- Attack pcaps ----
    available_attack_pcaps = {
        path.stem: path for path in sorted(MNT_ATTACK_DIR.glob("*.pcap"))
    }
    unknown_stems = sorted(set(available_attack_pcaps) - set(MNT_ATTACK_METADATA))
    if unknown_stems:
        raise RuntimeError(
            "Unaudited PCAPs are present in mnt/attack_pcap; add pinned upstream "
            f"metadata before extraction: {unknown_stems}"
        )
    selected_metadata = (
        MNT_ATTACK_METADATA
        if include_nonprimary_candidates
        else MNT_PRIMARY_ATTACK_METADATA
    )
    missing_selected = sorted(set(selected_metadata) - set(available_attack_pcaps))
    if missing_selected:
        raise FileNotFoundError(
            "Configured corrected-corpus PCAPs are missing: "
            + ", ".join(missing_selected)
        )
    if not include_nonprimary_candidates:
        excluded_stems = sorted(
            set(available_attack_pcaps) - set(MNT_PRIMARY_ATTACK_METADATA)
        )
        for stem in excluded_stems:
            metadata = MNT_ATTACK_METADATA[stem]
            print(
                f"  [SKIP NON-PRIMARY] {stem}.pcap: "
                f"{metadata.get('primary_exclusion_reason', 'not selected for primary corpus')}"
            )
    attack_pcaps = [
        available_attack_pcaps[stem]
        for stem in selected_metadata
    ]
    if not attack_pcaps:
        raise RuntimeError("No primary corrected-corpus PCAPs are configured")
    else:
        print(
            f"\n--- Processing {len(attack_pcaps)} "
            f"{'screened candidate' if include_nonprimary_candidates else 'primary'} "
            "attack pcap(s) "
            "from mnt/attack_pcap/ ---"
        )
        for pcap_path in attack_pcaps:
            # Resolve audited upstream family/scenario metadata. Legacy
            # database field names retain "family" for compatibility.
            metadata = selected_metadata.get(pcap_path.stem)
            if metadata is None:
                raise RuntimeError(
                    f"No audited MCFP metadata for {pcap_path.name}; add infected host, "
                    "infection time, scenario identity, and upstream URL before extraction"
                )
            expected_attack_sha256 = str(metadata["pcap_sha256"])
            observed_attack_sha256 = _verified_pcap_sha256(
                pcap_path, expected_attack_sha256
            )
            family = str(metadata["family"])
            dataset_name = f"mnt-attack-{pcap_path.stem}"
            dataset_id = register_dataset(
                conn, dataset_name, family, "mixed_mcfp_capture",
                str(metadata["source_url"]), source_domain="mcfp",
                capture_role="host_time_policy_labeled"
            )
            if _validated_cached_extraction(
                conn,
                dataset_id,
                expected_label_policy="mcfp_infected_host_and_time_boundary_v2",
                expected_packet_cap=max_pcap_packets,
                expected_pcap_sha256=observed_attack_sha256,
                expected_extraction_config_hash=_extraction_config_hash(
                    pcap_sha256=observed_attack_sha256,
                    max_packets=max_pcap_packets,
                    source_domain="mcfp",
                    label_metadata=metadata,
                ),
            ):
                print(f"    [CACHED] {pcap_path.name} already in DB - skipping")
                continue
            stats = extract_from_pcap(
                pcap_path, conn, dataset_id,
                is_malicious=1, malware_family=family,
                max_packets=max_pcap_packets,
                source_domain="mcfp",
                label_metadata=metadata,
            )
            if family != "Unknown":
                print(f"    -> {stats['sessions']} sessions, {stats['packets']} packets "
                      f"[scenario_metadata={family}]")
            else:
                print(f"    -> {stats['sessions']} sessions, {stats['packets']} packets "
                      f"[scenario_metadata=Unknown]")
            total["sessions"] += stats["sessions"]
            total["packets"]  += stats["packets"]

    return total


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def _already_processed(conn, dataset_id: int) -> bool:
    """Return True if this dataset already has sessions in the DB."""
    cur = conn.execute(
        "SELECT COUNT(*) FROM sessions WHERE dataset_id = ?", (dataset_id,)
    )
    return cur.fetchone()[0] > 0


def _validated_cached_extraction(
    conn,
    dataset_id: int,
    *,
    expected_label_policy: str,
    expected_packet_cap: int | None,
    expected_pcap_sha256: str,
    expected_extraction_config_hash: str,
) -> bool:
    """Fail closed instead of silently reusing legacy/incompatible rows."""
    count = int(
        conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()[0]
    )
    if count == 0:
        return False
    policies = {
        str(row[0] or "")
        for row in conn.execute(
            "SELECT DISTINCT label_policy FROM sessions WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchall()
    }
    metadata = conn.execute(
        "SELECT packet_cap, pcap_sha256, extraction_config_hash, "
        "retained_packet_count, extracted_session_count, inserted_packet_count "
        "FROM datasets WHERE id = ?",
        (dataset_id,),
    ).fetchone()
    stored_cap = None if metadata is None or metadata[0] is None else int(metadata[0])
    stored_pcap_sha256 = "" if metadata is None else str(metadata[1] or "")
    stored_extraction_config_hash = "" if metadata is None else str(metadata[2] or "")
    stored_retained_packets = None if metadata is None or metadata[3] is None else int(metadata[3])
    stored_session_rows = None if metadata is None or metadata[4] is None else int(metadata[4])
    stored_packet_rows = None if metadata is None or metadata[5] is None else int(metadata[5])
    actual_packet_rows = int(
        conn.execute(
            "SELECT COUNT(*) FROM packets p JOIN sessions s ON s.id=p.session_id "
            "WHERE s.dataset_id=?",
            (dataset_id,),
        ).fetchone()[0]
    )
    resolved_expected = (
        None
        if expected_packet_cap is None or int(expected_packet_cap) <= 0
        else int(expected_packet_cap)
    )
    if (
        policies != {expected_label_policy}
        or stored_cap != resolved_expected
        or stored_pcap_sha256 != str(expected_pcap_sha256)
        or stored_extraction_config_hash != str(expected_extraction_config_hash)
        or stored_session_rows != count
        or stored_packet_rows != actual_packet_rows
    ):
        raise RuntimeError(
            f"Dataset {dataset_id} contains an incompatible cached extraction: "
            f"label_policies={sorted(policies)}, packet_cap={stored_cap}, "
            f"pcap_sha256={stored_pcap_sha256 or 'missing'}, "
            f"extraction_config_hash={stored_extraction_config_hash or 'missing'}, "
            f"stored/actual_sessions={stored_session_rows}/{count}, "
            f"stored/actual_inserted_packets={stored_packet_rows}/{actual_packet_rows}, "
            f"retained_packets={stored_retained_packets}. "
            "Use --rebuild-db with a new TRAFFIC_DB_PATH."
        )
    return True


def _infer_family_from_filename(stem: str) -> str:
    """
    Try to infer malware family from a pcap filename stem by case-insensitive
    substring match against all families declared in FAMILY_GROUPS.

    Matches longest family name first to avoid short names shadowing longer ones
    (e.g. "NSIS.ay" before any hypothetical 4-char family).

    Returns the matched family string (preserving original casing from config),
    or "Unknown" if no match is found.

    Works well for CTU-13 botnet pcap names like
    "botnet-capture-20110810-neris.pcap" → "Neris".
    Does NOT work for opaque date-machine names like "2018-04-03_win12.pcap";
    those should be mapped explicitly in MNT_ATTACK_FAMILIES in config.py.
    """
    stem_norm = stem.lower().replace(".", "").replace("-", "").replace("_", "")
    all_families = [f for families in FAMILY_GROUPS.values() for f in families]
    for family in sorted(all_families, key=len, reverse=True):
        probe = family.lower().replace(".", "").replace("-", "").replace("_", "")
        if probe in stem_norm:
            return family
    return "Unknown"


def fix_existing_labels(conn) -> int:
    """
    Migration: for datasets already in the DB with malware_family='Unknown',
    try to re-infer the family from the dataset name and update both the
    datasets and sessions tables.

    Two strategies in priority order:
      1. Explicit mapping from MNT_ATTACK_FAMILIES config dict (user-supplied).
      2. Filename-based inference via _infer_family_from_filename.

    Returns the number of datasets whose family was updated.
    """
    rows = conn.execute(
        "SELECT id, name FROM datasets WHERE malware_family IN ('', 'Unknown')"
    ).fetchall()
    updated = 0
    for row in rows:
        dataset_id = row[0] if isinstance(row, tuple) else row["id"]
        name       = row[1] if isinstance(row, tuple) else row["name"]

        # Strip known prefixes to get the bare stem
        stem = name
        for prefix in ("mnt-attack-", "mnt-"):
            if stem.startswith(prefix):
                stem = stem[len(prefix):]
                break

        # Strategy 1: explicit user mapping
        family = MNT_ATTACK_FAMILIES.get(stem, "")
        # Strategy 2: filename-based inference
        if not family or family == "Unknown":
            family = _infer_family_from_filename(stem)

        if family and family != "Unknown":
            conn.execute(
                "UPDATE datasets SET malware_family = ? WHERE id = ?",
                (family, dataset_id)
            )
            conn.execute(
                "UPDATE sessions SET malware_family = ? "
                "WHERE dataset_id = ? AND is_malicious = 1",
                (family, dataset_id)
            )
            updated += 1
            print(f"  [LABEL-FIX] {name} -> malware_family={family}")

    if updated:
        conn.commit()
    return updated


def _delete_existing_db_files() -> None:
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(DB_PATH) + suffix) if suffix else DB_PATH
        if p.exists():
            p.unlink()


def run_extraction(
    rebuild_db: bool = False,
    *,
    max_pcap_packets: int | None = MAX_PCAP_PACKETS,
    mnt_only: bool = False,
    include_external_benign: bool = True,
    include_nonprimary_candidates: bool = False,
):
    """Run the full feature extraction pipeline."""
    print("\n" + "=" * 70)
    print("PHASE 1: Feature Extraction Pipeline")
    print("=" * 70)

    if rebuild_db and DB_PATH.exists():
        print(f"[REBUILD] Removing existing database: {DB_PATH}")
        _delete_existing_db_files()

    conn = init_db()
    total_stats = {"sessions": 0, "packets": 0}

    if mnt_only:
        print("\n--- Processing corrected mnt/ corpus only ---")
        mnt_stats = extract_mnt_pcaps(
            conn,
            max_pcap_packets=max_pcap_packets,
            include_external_benign=include_external_benign,
            include_nonprimary_candidates=include_nonprimary_candidates,
        )
        total_stats.update(mnt_stats)
        db_stats = get_dataset_stats(conn)
        print("\nCorrected extraction summary")
        print(f"  Datasets:           {db_stats['num_datasets']}")
        print(f"  Total sessions:     {db_stats['num_sessions']}")
        print(f"  Policy-positive:    {db_stats['num_malicious_sessions']}")
        print(f"  Policy-negative:    {db_stats['num_normal_sessions']}")
        print(f"  Total packets:      {db_stats['num_packets']}")
        conn.close()
        print(f"\nDatabase: {DB_PATH}")
        return

    # --- Extract from CTU-13 scenarios (binetflow labeled files) ---
    print("\n--- Processing CTU-13 scenarios (binetflow labels) ---")
    for scenario_name, meta in CTU13_SCENARIOS.items():
        scenario_dir = RAW_DIR / scenario_name

        binetflow_files = list(scenario_dir.glob("*.binetflow*"))
        if not binetflow_files:
            print(f"  [SKIP] No binetflow found for {scenario_name}")
            # Fall back to pcap if available
            pcap_files = list(scenario_dir.glob("*.pcap"))
            if pcap_files and HAS_SCAPY:
                dataset_id = register_dataset(
                    conn, scenario_name, meta["family"],
                    meta["type"], f"{CTU_BASE_URL}/{scenario_name}/"
                )
                if _already_processed(conn, dataset_id):
                    print(f"  [CACHED] {scenario_name} already in DB - skipping")
                    continue
                stats = extract_from_pcap(
                    pcap_files[0], conn, dataset_id,
                    is_malicious=1, malware_family=meta["family"]
                )
                total_stats["sessions"] += stats["sessions"]
                total_stats["packets"]  += stats["packets"]
            continue

        dataset_id = register_dataset(
            conn, scenario_name, meta["family"],
            meta["type"], f"{CTU_BASE_URL}/{scenario_name}/"
        )
        if _already_processed(conn, dataset_id):
            print(f"  [CACHED] {scenario_name} already in DB - skipping")
            continue

        print(f"\n  Processing: {scenario_name} ({meta['family']})")
        stats = extract_from_binetflow(
            binetflow_files[0], conn, dataset_id,
            malware_family=meta["family"],
            infected_ip=meta.get("infected_ip", "")
        )
        print(f"    -> {stats['malicious']} malicious, {stats['normal']} normal, "
              f"{stats['skipped']} skipped")
        total_stats["sessions"] += stats["sessions"]

    # --- Extract from extended scenarios (pcap only) ---
    if HAS_SCAPY:
        print("\n--- Processing extended scenarios (pcap only) ---")
        for scenario_name, meta in CTU_EXTENDED_SCENARIOS.items():
            scenario_dir = RAW_DIR / scenario_name
            pcap_files = list(scenario_dir.glob("*.pcap"))

            if not pcap_files:
                print(f"  [SKIP] No pcap found for {scenario_name}")
                continue

            dataset_id = register_dataset(
                conn, scenario_name, meta["family"],
                meta["type"], f"{CTU_BASE_URL}/{scenario_name}/"
            )
            if _already_processed(conn, dataset_id):
                print(f"  [CACHED] {scenario_name} already in DB - skipping")
                continue

            print(f"\n  Processing: {scenario_name} ({meta['family']})")
            stats = extract_from_pcap(
                pcap_files[0], conn, dataset_id,
                is_malicious=1 if meta.get("is_malicious") else 0,
                malware_family=meta["family"]
            )
            print(f"    -> {stats['sessions']} sessions, {stats['packets']} packets")
            total_stats["sessions"] += stats["sessions"]
            total_stats["packets"]  += stats["packets"]

    # --- Extract from mnt/ PCAPs using the selected legacy/corrected policy ---
    print("\n--- Processing mnt/ PCAPs with explicit label policies ---")
    mnt_stats = extract_mnt_pcaps(conn, max_pcap_packets=max_pcap_packets)
    total_stats["sessions"] += mnt_stats["sessions"]
    total_stats["packets"]  += mnt_stats["packets"]

    # --- Fix any pre-existing "Unknown" family labels ---
    n_fixed = fix_existing_labels(conn)
    if n_fixed:
        print(f"\n  [LABEL-FIX] Updated family labels for {n_fixed} dataset(s).")

    # --- Print summary ---
    print("\n" + "=" * 70)
    print("Feature Extraction Summary")
    print("=" * 70)

    db_stats = get_dataset_stats(conn)
    print(f"  Datasets:           {db_stats['num_datasets']}")
    print(f"  Total sessions:     {db_stats['num_sessions']}")
    print(f"  Malicious sessions: {db_stats['num_malicious_sessions']}")
    print(f"  Normal sessions:    {db_stats['num_normal_sessions']}")
    print(f"  Total packets:      {db_stats['num_packets']}")
    print(f"  Malicious packets:  {db_stats['num_malicious_packets']}")
    print(f"  Normal packets:     {db_stats['num_normal_packets']}")

    if db_stats["family_distribution"]:
        print(f"\n  Malware family distribution:")
        for fam, count in sorted(db_stats["family_distribution"].items(),
                                  key=lambda x: -x[1]):
            group = FAMILY_TO_GROUP.get(fam, "unknown")
            print(f"    {fam:20s} ({group:15s}): {count:>8d} sessions")

    conn.close()
    print(f"\nDatabase: {DB_PATH}")
    print("Next step: python run_all.py --phase 2 3")


if __name__ == "__main__":
    run_extraction()
