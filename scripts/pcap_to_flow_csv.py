#!/usr/bin/env python3
"""Parse Ethernet/IPv4/TCP/UDP/ICMP PCAP files into FlowScope-compatible UNSW-NB15 42-feature CSV.

Uses only the Python standard library so it works out of the box in local and container environments.
The output CSV matches the 42 feature columns validated by `flowscope/api.py` (`/api/datasets`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import socket
import statistics
import sys
import struct
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Also works when invoked directly as python scripts/pcap_to_flow_csv.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flowscope.flow_schema import UNSW_FEATURES
from flowscope.capture_records import read_frames

PROTO_MAP: dict[int, str] = {
    1: "icmp",
    6: "tcp",
    17: "udp",
}

PORT_SERVICE_MAP: dict[int, str] = {
    20: "ftp-data",
    21: "ftp",
    22: "ssh",
    25: "smtp",
    53: "dns",
    67: "dhcp",
    68: "dhcp",
    80: "http",
    110: "pop3",
    161: "snmp",
    194: "irc",
    443: "ssl",
    8080: "http",
}

HTTP_METHODS = (b"GET ", b"POST ", b"HEAD ", b"PUT ", b"DELETE ", b"OPTIONS ", b"PATCH ")
FTP_COMMANDS = (b"USER ", b"PASS ", b"LIST", b"RETR ", b"STOR ", b"PWD", b"CWD ", b"QUIT")

TCP_FIN = 0x01
TCP_SYN = 0x02
TCP_RST = 0x04
TCP_ACK = 0x10


@dataclass
class PacketRecord:
    timestamp: float
    length: int
    src_ip: str
    dst_ip: str
    proto_num: int
    proto: str
    ttl: int
    src_port: int
    dst_port: int
    tcp_seq: int = 0
    tcp_ack: int = 0
    tcp_flags: int = 0
    tcp_win: int = 0
    payload: bytes = b""
    frame_number: int = 0
    handshake_step: int = 0
    link: int = 1
    time_ns: int = 0
    ticks_per_second: int = 1000000


@dataclass
class FlowAccumulator:
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: str
    first_ts: float
    last_ts: float
    spkts: int = 0
    dpkts: int = 0
    sbytes: int = 0
    dbytes: int = 0
    sttl: int = 0
    dttl: int = 0
    sloss: int = 0
    dloss: int = 0
    s_times: list[float] = field(default_factory=list)
    d_times: list[float] = field(default_factory=list)
    swin: int = 0
    dwin: int = 0
    stcpb: int = 0
    dtcpb: int = 0
    syn_ts: float | None = None
    synack_ts: float | None = None
    ackdat_ts: float | None = None
    initial_syn_seq: int | None = None
    synack_seq: int | None = None
    forward_fin: bool = False
    reverse_fin: bool = False
    saw_rst: bool = False
    saw_syn: bool = False
    s_seen_seqs: set[int] = field(default_factory=set)
    d_seen_seqs: set[int] = field(default_factory=set)
    http_methods: int = 0
    http_responses: int = 0
    response_body_len: int = 0
    ftp_cmds: int = 0
    ftp_login: int = 0

    packets: list[PacketRecord] = field(default_factory=list, repr=False)

    def add_packet(self, pkt: PacketRecord, is_forward: bool) -> None:
        self.packets.append(pkt)
        pkt.handshake_step = 0
        self.last_ts = max(self.last_ts, pkt.timestamp)
        if is_forward:
            self.spkts += 1
            self.sbytes += pkt.length
            if self.sttl == 0:
                self.sttl = pkt.ttl
            self.s_times.append(pkt.timestamp)
            if pkt.proto == "tcp":
                if self.spkts == 1:
                    self.swin = pkt.tcp_win
                    self.stcpb = pkt.tcp_seq
                if pkt.payload:
                    if pkt.tcp_seq in self.s_seen_seqs:
                        self.sloss += 1
                    self.s_seen_seqs.add(pkt.tcp_seq)
        else:
            self.dpkts += 1
            self.dbytes += pkt.length
            if self.dttl == 0:
                self.dttl = pkt.ttl
            self.d_times.append(pkt.timestamp)
            if pkt.proto == "tcp":
                if self.dpkts == 1:
                    self.dwin = pkt.tcp_win
                    self.dtcpb = pkt.tcp_seq
                if pkt.payload:
                    if pkt.tcp_seq in self.d_seen_seqs:
                        self.dloss += 1
                    self.d_seen_seqs.add(pkt.tcp_seq)

        if pkt.proto == "tcp":
            flags = pkt.tcp_flags
            if is_forward and flags & TCP_SYN and not flags & (TCP_ACK | TCP_RST):
                self.saw_syn = True
                if self.syn_ts is None:
                    self.syn_ts = pkt.timestamp
                    self.initial_syn_seq = pkt.tcp_seq
                    pkt.handshake_step = 1
            elif (not is_forward and flags & (TCP_SYN | TCP_ACK) == (TCP_SYN | TCP_ACK)
                  and not flags & TCP_RST and self.initial_syn_seq is not None
                  and pkt.tcp_ack == (self.initial_syn_seq + 1) & 0xFFFFFFFF
                  and self.synack_ts is None and self.syn_ts <= pkt.timestamp):
                self.synack_ts = pkt.timestamp
                self.synack_seq = pkt.tcp_seq
                pkt.handshake_step = 2
            elif (is_forward and flags & TCP_ACK and not flags & (TCP_SYN | TCP_RST)
                  and self.synack_seq is not None and self.ackdat_ts is None
                  and self.synack_ts <= pkt.timestamp
                  and pkt.tcp_ack == (self.synack_seq + 1) & 0xFFFFFFFF
                  and pkt.tcp_seq == (self.initial_syn_seq + 1) & 0xFFFFFFFF):
                self.ackdat_ts = pkt.timestamp
                pkt.handshake_step = 3

            if flags & TCP_FIN:
                if is_forward:
                    self.forward_fin = True
                else:
                    self.reverse_fin = True
            if flags & TCP_RST:
                self.saw_rst = True

        if pkt.payload:
            upper_prefix = pkt.payload[:16]
            if any(upper_prefix.startswith(m) for m in HTTP_METHODS):
                self.http_methods += 1
            if upper_prefix.startswith(b"HTTP/"):
                self.http_responses += 1
                header_end = pkt.payload.find(b"\r\n\r\n")
                if header_end != -1:
                    self.response_body_len += max(0, len(pkt.payload) - (header_end + 4))
            if any(upper_prefix.startswith(cmd) for cmd in FTP_COMMANDS):
                self.ftp_cmds += 1
                if upper_prefix.startswith((b"USER ", b"PASS ")):
                    self.ftp_login = 1

    @property
    def service(self) -> str:
        if self.dst_port in PORT_SERVICE_MAP:
            return PORT_SERVICE_MAP[self.dst_port]
        if self.src_port in PORT_SERVICE_MAP:
            return PORT_SERVICE_MAP[self.src_port]
        return "-"

    @property
    def state(self) -> str:
        if self.proto == "tcp":
            if self.saw_rst:
                return "RST"
            if self.forward_fin or self.reverse_fin:
                return "FIN"
            if self.ackdat_ts is not None:
                return "CON"
            if self.saw_syn and self.dpkts == 0:
                return "REQ"
            return "INT"
        if self.dpkts > 0:
            return "CON"
        return "INT"


def _mean_inter_packet_ms(times: list[float]) -> float:
    if len(times) < 2:
        return 0.0
    deltas = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    return sum(deltas) / len(deltas)


def _direction_load(byte_count: int, times: list[float]) -> float:
    if len(times) < 2:
        return 0.0
    span = max(times) - min(times)
    return (byte_count / len(times)) * 8.0 * (len(times) - 1) / span if span else 0.0


def _jitter_ms(times: list[float]) -> float:
    if len(times) < 3:
        return 0.0
    deltas = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    return statistics.pstdev(deltas)


def _state_ttl_bucket(state: str, sttl: int, dttl: int) -> int:
    if state in {"FIN", "CON"} and sttl > 0 and dttl > 0:
        return 1
    if state in {"INT", "REQ"} and dttl == 0:
        return 2
    if state == "RST":
        return 3
    return 0


def parse_pcap_packets(pcap_path: Path) -> list[PacketRecord]:
    return decode_packets(pcap_path.read_bytes())


def decode_packets(raw: bytes, frame_limit: int | None = None) -> list[PacketRecord]:
    packets: list[PacketRecord] = []
    for record in read_frames(raw):
        if frame_limit and record.number > frame_limit:
            raise ValueError(f"单次讲解最多支持 {frame_limit} 帧，请在 Wireshark 中导出目标会话。")
        frame = record.data
        if record.link == 1:
            if len(frame) < 14:
                continue
            eth_type = struct.unpack("!H", frame[12:14])[0]
            ip_offset = 14
            if eth_type == 0x8100 and len(frame) >= 18:  # 802.1Q VLAN tag
                eth_type = struct.unpack("!H", frame[16:18])[0]
                ip_offset = 18
            if eth_type != 0x0800:
                continue
        elif record.link in (0, 108):  # Npcap loopback or network-order loopback
            if frame[:4] not in (bytes([2, 0, 0, 0]), bytes([0, 0, 0, 2])):
                continue
            ip_offset = 4
        elif record.link in (101, 228):
            ip_offset = 0
        else:
            continue

        if len(frame) < ip_offset + 20:
            continue

        ver_ihl = frame[ip_offset]
        version = ver_ihl >> 4
        ihl = (ver_ihl & 0x0F) * 4
        if version != 4 or ihl < 20 or len(frame) < ip_offset + ihl:
            continue

        ip_size = int.from_bytes(frame[ip_offset + 2:ip_offset + 4], "big")
        fragment = int.from_bytes(frame[ip_offset + 6:ip_offset + 8], "big")
        if fragment & 0x3FFF or ip_size < ihl or ip_offset + ip_size > len(frame):
            continue
        frame = frame[:ip_offset + ip_size]
        ttl = frame[ip_offset + 8]
        proto_num = frame[ip_offset + 9]
        src_ip = socket.inet_ntoa(frame[ip_offset + 12 : ip_offset + 16])
        dst_ip = socket.inet_ntoa(frame[ip_offset + 16 : ip_offset + 20])
        proto = PROTO_MAP.get(proto_num, str(proto_num))

        l4_offset = ip_offset + ihl
        src_port = 0
        dst_port = 0
        tcp_seq = 0
        tcp_ack = 0
        tcp_flags = 0
        tcp_win = 0
        payload = b""

        if proto_num == 6:
            if len(frame) < l4_offset + 20:
                continue
            src_port, dst_port, tcp_seq, tcp_ack, off_flags, tcp_win = struct.unpack(
                "!HHIIHH", frame[l4_offset : l4_offset + 16]
            )
            data_offset = ((off_flags >> 12) & 0x0F) * 4
            tcp_flags = off_flags & 0x3F
            if data_offset < 20 or l4_offset + data_offset > len(frame):
                continue
            payload = frame[l4_offset + data_offset:]
        elif proto_num == 17:
            if len(frame) < l4_offset + 8:
                continue
            src_port, dst_port = struct.unpack("!HH", frame[l4_offset : l4_offset + 4])
            payload = frame[l4_offset + 8 :]
        else:
            payload = frame[l4_offset:]

        packets.append(
            PacketRecord(
                timestamp=record.time,
                length=record.original_size,
                frame_number=record.number, link=record.link,
                time_ns=record.ns, ticks_per_second=record.ticks_per_second,
                src_ip=src_ip,
                dst_ip=dst_ip,
                proto_num=proto_num,
                proto=proto,
                ttl=ttl,
                src_port=src_port,
                dst_port=dst_port,
                tcp_seq=tcp_seq,
                tcp_ack=tcp_ack,
                tcp_flags=tcp_flags,
                tcp_win=tcp_win,
                payload=payload,
            )
        )
    if not packets:
        raise ValueError("未找到完整 IPv4 报文。支持以太网、Raw IP 和 Npcap 回环抓包。")
    return packets


def aggregate_flows(packets: Iterable[PacketRecord], idle_timeout: float = 120.0) -> list[FlowAccumulator]:
    """Aggregate packets into bidirectional 5-tuple flows."""
    if not math.isfinite(idle_timeout) or idle_timeout <= 0:
        raise ValueError("流空闲超时必须是有限正数")
    active: dict[tuple[str, tuple[str, int], tuple[str, int]], FlowAccumulator] = {}
    completed: list[FlowAccumulator] = []

    for pkt in packets:
        sender = (pkt.src_ip, pkt.src_port)
        receiver = (pkt.dst_ip, pkt.dst_port)
        first, second = sorted((sender, receiver))
        key = (pkt.proto, first, second)
        flow = active.get(key)
        if flow is not None:
            starts_tcp = (pkt.proto == "tcp" and pkt.tcp_flags & TCP_SYN
                          and not pkt.tcp_flags & (TCP_ACK | TCP_RST))
            closed_tcp = flow.saw_rst or (flow.forward_fin and flow.reverse_fin)
            if pkt.timestamp - flow.last_ts > idle_timeout or (starts_tcp and (closed_tcp or flow.initial_syn_seq != pkt.tcp_seq)):
                completed.append(flow)
                flow = None
        if flow is None:
            flow = FlowAccumulator(
                src_ip=pkt.src_ip, dst_ip=pkt.dst_ip,
                src_port=pkt.src_port, dst_port=pkt.dst_port, proto=pkt.proto,
                first_ts=pkt.timestamp, last_ts=pkt.timestamp,
            )
            active[key] = flow
        flow.add_packet(pkt, is_forward=sender == (flow.src_ip, flow.src_port))

    completed.extend(active.values())
    completed.sort(key=lambda f: f.first_ts)
    return completed


def flows_to_unsw_rows(flows: list[FlowAccumulator], window_size: int = 100) -> list[dict[str, object]]:
    """Convert aggregated flows into UNSW-NB15 42-feature dictionaries."""
    window: deque[FlowAccumulator] = deque(maxlen=window_size)
    rows: list[dict[str, object]] = []

    for flow in flows:
        window.append(flow)
        dur = max(0.0, flow.last_ts - flow.first_ts)
        total_pkts = flow.spkts + flow.dpkts
        rate = (total_pkts - 1) / dur if dur else 0.0
        # Directional load uses the span and observed bytes of that direction.
        sload = _direction_load(flow.sbytes, flow.s_times)
        dload = _direction_load(flow.dbytes, flow.d_times)

        synack = 0.0
        ackdat = 0.0
        if flow.syn_ts is not None and flow.synack_ts is not None:
            synack = max(0.0, flow.synack_ts - flow.syn_ts)
        if flow.synack_ts is not None and flow.ackdat_ts is not None:
            ackdat = max(0.0, flow.ackdat_ts - flow.synack_ts)
        tcprtt = synack + ackdat if flow.ackdat_ts is not None else 0.0

        service = flow.service
        state = flow.state

        ct_srv_src = sum(1 for f in window if f.service == service and f.src_ip == flow.src_ip)
        ct_dst_ltm = sum(1 for f in window if f.dst_ip == flow.dst_ip)
        ct_src_dport_ltm = sum(1 for f in window if f.src_ip == flow.src_ip and f.dst_port == flow.dst_port)
        ct_dst_sport_ltm = sum(1 for f in window if f.dst_ip == flow.dst_ip and f.src_port == flow.src_port)
        ct_dst_src_ltm = sum(1 for f in window if f.dst_ip == flow.dst_ip and f.src_ip == flow.src_ip)
        ct_src_ltm = sum(1 for f in window if f.src_ip == flow.src_ip)
        ct_srv_dst = sum(1 for f in window if f.service == service and f.dst_ip == flow.dst_ip)
        is_sm_ips_ports = 1 if (flow.src_ip == flow.dst_ip and flow.src_port == flow.dst_port) else 0

        row: dict[str, object] = {
            "dur": round(dur, 9),
            "proto": flow.proto,
            "service": service,
            "state": state,
            "spkts": flow.spkts,
            "dpkts": flow.dpkts,
            "sbytes": flow.sbytes,
            "dbytes": flow.dbytes,
            "rate": round(rate, 4),
            "sttl": flow.sttl,
            "dttl": flow.dttl,
            "sload": round(sload, 4),
            "dload": round(dload, 4),
            "sloss": flow.sloss,
            "dloss": flow.dloss,
            "sinpkt": round(_mean_inter_packet_ms(flow.s_times), 6),
            "dinpkt": round(_mean_inter_packet_ms(flow.d_times), 6),
            "sjit": round(_jitter_ms(flow.s_times), 6),
            "djit": round(_jitter_ms(flow.d_times), 6),
            "swin": flow.swin,
            "stcpb": flow.stcpb,
            "dtcpb": flow.dtcpb,
            "dwin": flow.dwin,
            "tcprtt": round(tcprtt, 6),
            "synack": round(synack, 6),
            "ackdat": round(ackdat, 6),
            "smean": round(flow.sbytes / flow.spkts, 2) if flow.spkts else 0.0,
            "dmean": round(flow.dbytes / flow.dpkts, 2) if flow.dpkts else 0.0,
            "trans_depth": flow.http_responses,
            "response_body_len": flow.response_body_len,
            "ct_srv_src": ct_srv_src,
            "ct_state_ttl": _state_ttl_bucket(state, flow.sttl, flow.dttl),
            "ct_dst_ltm": ct_dst_ltm,
            "ct_src_dport_ltm": ct_src_dport_ltm,
            "ct_dst_sport_ltm": ct_dst_sport_ltm,
            "ct_dst_src_ltm": ct_dst_src_ltm,
            "is_ftp_login": flow.ftp_login,
            "ct_ftp_cmd": flow.ftp_cmds,
            "ct_flw_http_mthd": flow.http_methods,
            "ct_src_ltm": ct_src_ltm,
            "ct_srv_dst": ct_srv_dst,
            "is_sm_ips_ports": is_sm_ips_ports,
        }
        rows.append(row)
    return rows


def build_summary(packets: list[PacketRecord], flows: list[FlowAccumulator], rows: list[dict[str, object]]) -> dict[str, object]:
    proto_counts = Counter(f.proto for f in flows)
    service_counts = Counter(f.service for f in flows)
    state_counts = Counter(f.state for f in flows)
    top_src = Counter(f.src_ip for f in flows).most_common(5)
    top_dst = Counter(f.dst_ip for f in flows).most_common(5)
    handshake_flows = sum(flow.ackdat_ts is not None for flow in flows)
    return {
        "total_packets": len(packets),
        "total_flows": len(flows),
        "feature_columns": len(UNSW_FEATURES),
        "protocol_distribution": dict(proto_counts),
        "service_distribution": dict(service_counts),
        "state_distribution": dict(state_counts),
        "tcp_completed_handshakes": handshake_flows,
        "top_src_ips": [{"ip": ip, "flows": cnt} for ip, cnt in top_src],
        "top_dst_ips": [{"ip": ip, "flows": cnt} for ip, cnt in top_dst],
    }


def convert_pcap_to_csv(
    pcap_path: Path,
    output_csv: Path,
    *,
    summary_json: Path | None = None,
    idle_timeout: float = 120.0,
) -> dict[str, object]:
    packets = parse_pcap_packets(pcap_path)
    flows = aggregate_flows(packets, idle_timeout=idle_timeout)
    rows = flows_to_unsw_rows(flows)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=UNSW_FEATURES)
        writer.writeheader()
        writer.writerows(rows)

    summary = build_summary(packets, flows, rows)
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将PCAP / PCAPNG 抓包转换为可直接上传到 FlowScope (/api/datasets) 的 42 维 UNSW-NB15 风格流特征 CSV。"
    )
    parser.add_argument("pcap", type=Path, help="输入 .pcap 或 .pcapng 文件路径")
    parser.add_argument("-o", "--output", type=Path, required=True, help="输出 CSV 文件路径")
    parser.add_argument("--summary-json", type=Path, default=None, help="可选：输出流量统计摘要 JSON 路径")
    parser.add_argument("--idle-timeout", type=float, default=120.0, help="流空闲超时时间（秒），默认 120")
    args = parser.parse_args()

    summary = convert_pcap_to_csv(
        args.pcap,
        args.output,
        summary_json=args.summary_json,
        idle_timeout=args.idle_timeout,
    )
    print(
        f"转换完成: {summary['total_packets']} 个报文 -> {summary['total_flows']} 条网络流 "
        f"({summary['feature_columns']} 个 FlowScope 特征列) -> {args.output}"
    )


if __name__ == "__main__":
    main()
