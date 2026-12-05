#!/usr/bin/env python3
"""Generate a synthetic local-lab PCAP file and convert it to a FlowScope-ready demo CSV.

This script builds an offline, self-contained synthetic capture (Normal HTTP/HTTPS/DNS/SSH/ICMP,
simulated Reconnaissance SYN port scan, and simulated DoS SYN burst) strictly for local testing
and course demonstration. It does not capture live network traffic.
"""

from __future__ import annotations

import csv
import socket
import struct
from pathlib import Path

from pcap_to_flow_csv import (
    TCP_ACK,
    TCP_FIN,
    TCP_RST,
    TCP_SYN,
    UNSW_FEATURES,
    aggregate_flows,
    build_summary,
    flows_to_unsw_rows,
    parse_pcap_packets,
)


def _eth_header(src_mac: bytes = b"\x02\x00\x00\x00\x00\x01", dst_mac: bytes = b"\x02\x00\x00\x00\x00\x02") -> bytes:
    return dst_mac + src_mac + struct.pack("!H", 0x0800)


def _ipv4_header(src_ip: str, dst_ip: str, proto: int, payload_len: int, ttl: int = 64) -> bytes:
    total_len = 20 + payload_len
    return struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        0,
        0,
        ttl,
        proto,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )


def _tcp_segment(
    src_port: int,
    dst_port: int,
    seq: int,
    ack: int,
    flags: int,
    win: int = 65535,
    payload: bytes = b"",
) -> bytes:
    data_offset = (5 << 12) | (flags & 0x3F)
    header = struct.pack("!HHIIHHHH", src_port, dst_port, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF, data_offset, win, 0, 0)
    return header + payload


def _udp_datagram(src_port: int, dst_port: int, payload: bytes) -> bytes:
    length = 8 + len(payload)
    return struct.pack("!HHHH", src_port, dst_port, length, 0) + payload


def _pcap_record(ts: float, frame: bytes) -> bytes:
    ts_sec = int(ts)
    ts_usec = int(round((ts - ts_sec) * 1_000_000))
    return struct.pack("<IIII", ts_sec, ts_usec, len(frame), len(frame)) + frame


def build_demo_pcap(pcap_path: Path) -> dict[tuple[str, str, int, int, str], str]:
    """Write synthetic local-lab packets to `pcap_path` and return ground-truth simulated labels per flow."""
    records: list[bytes] = []
    flow_labels: dict[tuple[str, str, int, int, str], str] = {}

    def emit_tcp(
        ts: float,
        src_ip: str,
        dst_ip: str,
        sport: int,
        dport: int,
        seq: int,
        ack: int,
        flags: int,
        *,
        ttl: int = 64,
        win: int = 65535,
        payload: bytes = b"",
    ) -> None:
        seg = _tcp_segment(sport, dport, seq, ack, flags, win=win, payload=payload)
        frame = _eth_header() + _ipv4_header(src_ip, dst_ip, 6, len(seg), ttl=ttl) + seg
        records.append(_pcap_record(ts, frame))

    def emit_udp(
        ts: float,
        src_ip: str,
        dst_ip: str,
        sport: int,
        dport: int,
        payload: bytes,
        *,
        ttl: int = 64,
    ) -> None:
        dgram = _udp_datagram(sport, dport, payload)
        frame = _eth_header() + _ipv4_header(src_ip, dst_ip, 17, len(dgram), ttl=ttl) + dgram
        records.append(_pcap_record(ts, frame))

    def emit_icmp(ts: float, src_ip: str, dst_ip: str, payload: bytes, *, ttl: int = 64) -> None:
        icmp_hdr = struct.pack("!BBHHH", 8, 0, 0, 1, 1) + payload
        frame = _eth_header() + _ipv4_header(src_ip, dst_ip, 1, len(icmp_hdr), ttl=ttl) + icmp_hdr
        records.append(_pcap_record(ts, frame))

    base_ts = 1764800000.0

    # 1. Normal HTTP sessions (TCP/80, full 3-way handshake + GET/200 OK + FIN)
    for idx in range(5):
        t = base_ts + idx * 1.2
        src_ip, dst_ip = f"10.0.1.{10 + idx}", "10.0.2.80"
        sport, dport = 51000 + idx, 80
        c_seq = 3_000_000_100 + idx * 10_000
        s_seq = 2_000_000_500 + idx * 10_000
        flow_labels[(src_ip, dst_ip, sport, dport, "tcp")] = "Normal"

        emit_tcp(t, src_ip, dst_ip, sport, dport, c_seq, 0, TCP_SYN, ttl=64, win=64240)
        emit_tcp(t + 0.012, dst_ip, src_ip, dport, sport, s_seq, c_seq + 1, TCP_SYN | TCP_ACK, ttl=64, win=65160)
        emit_tcp(t + 0.020, src_ip, dst_ip, sport, dport, c_seq + 1, s_seq + 1, TCP_ACK, ttl=64, win=64240)
        req = b"GET /index.html HTTP/1.1\r\nHost: lab.local\r\n\r\n"
        resp = b"HTTP/1.1 200 OK\r\nContent-Length: 48\r\n\r\n<html><body>FlowScope Local Lab OK</body></html>"
        emit_tcp(t + 0.035, src_ip, dst_ip, sport, dport, c_seq + 1, s_seq + 1, TCP_ACK, payload=req)
        emit_tcp(t + 0.055, dst_ip, src_ip, dport, sport, s_seq + 1, c_seq + 1 + len(req), TCP_ACK, payload=resp)
        emit_tcp(t + 0.080, src_ip, dst_ip, sport, dport, c_seq + 1 + len(req), s_seq + 1 + len(resp), TCP_FIN | TCP_ACK)
        emit_tcp(t + 0.095, dst_ip, src_ip, dport, sport, s_seq + 1 + len(resp), c_seq + 2 + len(req), TCP_FIN | TCP_ACK)

    # 2. Normal HTTPS/TLS sessions (TCP/443)
    for idx in range(4):
        t = base_ts + 8.0 + idx * 1.1
        src_ip, dst_ip = f"10.0.1.{20 + idx}", "10.0.2.44"
        sport, dport = 52000 + idx, 443
        c_seq = 4_100_000_000 + idx * 5_000
        s_seq = 1_500_000_000 + idx * 5_000
        flow_labels[(src_ip, dst_ip, sport, dport, "tcp")] = "Normal"

        emit_tcp(t, src_ip, dst_ip, sport, dport, c_seq, 0, TCP_SYN, ttl=64, win=65535)
        emit_tcp(t + 0.015, dst_ip, src_ip, dport, sport, s_seq, c_seq + 1, TCP_SYN | TCP_ACK, ttl=58, win=65535)
        emit_tcp(t + 0.025, src_ip, dst_ip, sport, dport, c_seq + 1, s_seq + 1, TCP_ACK, ttl=64, win=65535)
        emit_tcp(t + 0.045, src_ip, dst_ip, sport, dport, c_seq + 1, s_seq + 1, TCP_ACK, payload=b"\x16\x03\x03" + b"A" * 120)
        emit_tcp(t + 0.070, dst_ip, src_ip, dport, sport, s_seq + 1, c_seq + 124, TCP_ACK, payload=b"\x16\x03\x03" + b"B" * 340)
        emit_tcp(t + 0.110, src_ip, dst_ip, sport, dport, c_seq + 124, s_seq + 344, TCP_FIN | TCP_ACK)

    # 3. Normal DNS queries & responses (UDP/53)
    for idx in range(5):
        t = base_ts + 15.0 + idx * 0.5
        src_ip, dst_ip = f"10.0.1.{10 + idx}", "10.0.2.53"
        sport, dport = 53000 + idx, 53
        flow_labels[(src_ip, dst_ip, sport, dport, "udp")] = "Normal"
        emit_udp(t, src_ip, dst_ip, sport, dport, b"\xab\xcd\x01\x00" + b"Q" * 32, ttl=64)
        emit_udp(t + 0.008, dst_ip, src_ip, dport, sport, b"\xab\xcd\x81\x80" + b"R" * 96, ttl=64)

    # 4. Normal ICMP ping
    flow_labels[("10.0.1.10", "10.0.2.1", 0, 0, "icmp")] = "Normal"
    emit_icmp(base_ts + 19.0, "10.0.1.10", "10.0.2.1", b"PING_DEMO_1" * 4, ttl=64)
    emit_icmp(base_ts + 19.005, "10.0.2.1", "10.0.1.10", b"PING_DEMO_1" * 4, ttl=64)

    # 5. Simulated Reconnaissance: SYN port scan across common ports
    scan_ports = [21, 22, 23, 25, 53, 80, 110, 139, 443, 445, 3306, 8080]
    for idx, dport in enumerate(scan_ports):
        t = base_ts + 22.0 + idx * 0.03
        src_ip, dst_ip = "10.0.9.99", "10.0.2.80"
        sport = 40000 + idx
        flow_labels[(src_ip, dst_ip, sport, dport, "tcp")] = "Reconnaissance"
        emit_tcp(t, src_ip, dst_ip, sport, dport, 900_000 + idx, 0, TCP_SYN, ttl=128, win=1024)
        if dport not in (80, 443):
            emit_tcp(t + 0.002, dst_ip, src_ip, dport, sport, 0, 900_001 + idx, TCP_RST | TCP_ACK, ttl=64, win=0)

    # 6. Simulated DoS: High-rate SYN flood burst to TCP/80
    for idx in range(12):
        t = base_ts + 25.0 + idx * 0.004
        src_ip, dst_ip = f"10.0.8.{100 + (idx % 3)}", "10.0.2.80"
        sport, dport = 60000 + idx, 80
        flow_labels[(src_ip, dst_ip, sport, dport, "tcp")] = "DoS"
        emit_tcp(t, src_ip, dst_ip, sport, dport, 1_000_000 + idx * 17, 0, TCP_SYN, ttl=254, win=512)
        emit_tcp(t + 0.001, src_ip, dst_ip, sport, dport, 1_000_000 + idx * 17, 0, TCP_SYN, ttl=254, win=512)

    pcap_header = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    pcap_path.parent.mkdir(parents=True, exist_ok=True)
    pcap_path.write_bytes(pcap_header + b"".join(records))
    return flow_labels


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    demo_dir = repo_root / "demo"
    pcap_path = demo_dir / "simulated_capture.pcap"
    csv_path = demo_dir / "sample_flows.csv"
    summary_path = demo_dir / "sample_summary.json"

    flow_labels = build_demo_pcap(pcap_path)
    packets = parse_pcap_packets(pcap_path)
    flows = aggregate_flows(packets)
    rows = flows_to_unsw_rows(flows)

    for flow, row in zip(flows, rows):
        key = (flow.src_ip, flow.dst_ip, flow.src_port, flow.dst_port, flow.proto)
        row["attack_cat"] = flow_labels.get(key, "Normal")

    fieldnames = UNSW_FEATURES + ["attack_cat"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = build_summary(packets, flows, rows)
    summary["data_origin"] = "synthetic_local_lab_simulation"
    summary_path.write_text(
        __import__("json").dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已生成本地仿真演示包: {pcap_path} ({summary['total_packets']} 包) -> {csv_path} ({summary['total_flows']} 条流)")


if __name__ == "__main__":
    main()
