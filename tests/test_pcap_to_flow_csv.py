from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_demo_pcap import build_demo_pcap
from pcap_to_flow_csv import (
    UNSW_FEATURES,
    aggregate_flows,
    convert_pcap_to_csv,
    flows_to_unsw_rows,
    parse_pcap_packets,
)


def test_pcap_to_flow_csv_schema_and_values(tmp_path: Path) -> None:
    pcap_path = tmp_path / "sim.pcap"
    csv_path = tmp_path / "flows.csv"
    summary_path = tmp_path / "summary.json"

    build_demo_pcap(pcap_path)
    summary = convert_pcap_to_csv(pcap_path, csv_path, summary_json=summary_path)

    assert summary["total_packets"] > 50
    assert summary["total_flows"] >= 30
    assert summary["feature_columns"] == 42
    assert summary["tcp_completed_handshakes"] >= 9
    assert summary_path.exists()

    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == UNSW_FEATURES
        rows = list(reader)

    assert len(rows) == summary["total_flows"]

    categorical = {"proto", "service", "state"}
    for row in rows:
        for col in UNSW_FEATURES:
            val = row[col]
            assert val != ""
            if col not in categorical:
                num = float(val)
                assert not math.isnan(num)
                assert not math.isinf(num)


def test_tcp_handshake_and_scan_semantics(tmp_path: Path) -> None:
    pcap_path = tmp_path / "sim.pcap"
    build_demo_pcap(pcap_path)

    packets = parse_pcap_packets(pcap_path)
    flows = aggregate_flows(packets)
    rows = flows_to_unsw_rows(flows)

    http_rows = [r for r in rows if r["service"] == "http" and r["state"] == "FIN"]
    assert len(http_rows) == 5
    for r in http_rows:
        assert float(r["synack"]) > 0.0
        assert float(r["ackdat"]) > 0.0
        assert float(r["tcprtt"]) > 0.0
        assert int(r["stcpb"]) >= 3_000_000_000
        assert int(r["ct_flw_http_mthd"]) == 1
        assert int(r["response_body_len"]) > 0

    dns_rows = [r for r in rows if r["proto"] == "udp" and r["service"] == "dns"]
    assert len(dns_rows) == 5
    assert all(r["state"] == "CON" for r in dns_rows)

    rst_scan_rows = [r for r in rows if r["state"] == "RST"]
    req_burst_rows = [r for r in rows if r["state"] == "REQ"]
    assert len(rst_scan_rows) >= 10
    assert len(req_burst_rows) >= 12



def _tcp(ts, *, reverse=False, flags=0, seq=0, ack=0):
    from pcap_to_flow_csv import PacketRecord

    local, remote = ("192.0.2.1", 12345), ("192.0.2.2", 443)
    source, destination = (remote, local) if reverse else (local, remote)
    return PacketRecord(ts, 60, source[0], destination[0], 6, "tcp", 64,
                        source[1], destination[1], tcp_seq=seq, tcp_ack=ack, tcp_flags=flags)


def test_reverse_packet_after_timeout_starts_one_new_flow():
    packets = [_tcp(1), _tcp(130, reverse=True), _tcp(131)]
    flows = aggregate_flows(packets)
    assert [(flow.spkts, flow.dpkts) for flow in flows] == [(1, 0), (1, 1)]
    assert sum(flow.spkts + flow.dpkts for flow in flows) == len(packets)


def test_incomplete_or_wrong_ack_is_not_a_completed_handshake():
    from pcap_to_flow_csv import build_summary

    syn = _tcp(1, flags=2, seq=11)
    synack = _tcp(1.02, reverse=True, flags=18, seq=45, ack=12)
    wrong_ack = _tcp(1.03, flags=16, seq=12, ack=1)
    for packets in ([syn, synack], [syn, synack, wrong_ack]):
        flows = aggregate_flows(packets)
        rows = flows_to_unsw_rows(flows)
        assert rows[0]["state"] == "INT"
        assert rows[0]["tcprtt"] == 0
        assert build_summary(packets, flows, rows)["tcp_completed_handshakes"] == 0


def test_valid_wrapping_handshake_preserves_zero_sequence():
    from pcap_to_flow_csv import build_summary

    packets = [_tcp(1, flags=2, seq=0),
               _tcp(1.02, reverse=True, flags=18, seq=0xFFFFFFFF, ack=1),
               _tcp(1.03, flags=16, seq=1, ack=0)]
    flows = aggregate_flows(packets)
    rows = flows_to_unsw_rows(flows)
    assert rows[0]["state"] == "CON"
    assert rows[0]["stcpb"] == 0
    assert rows[0]["dtcpb"] == 0xFFFFFFFF
    assert build_summary(packets, flows, rows)["tcp_completed_handshakes"] == 1


def test_reset_allows_quick_tcp_tuple_reuse():
    packets = [_tcp(1, flags=2), _tcp(2, reverse=True, flags=20), _tcp(3, flags=2)]
    rows = flows_to_unsw_rows(aggregate_flows(packets))
    assert [row["state"] for row in rows] == ["RST", "REQ"]
    assert [(row["spkts"], row["dpkts"]) for row in rows] == [(1, 1), (1, 0)]


def test_rate_and_load_for_zero_duration_and_timed_packets():
    single = flows_to_unsw_rows(aggregate_flows([_tcp(1)]))[0]
    assert (single["dur"], single["rate"], single["sload"], single["dload"]) == (0, 0, 0, 0)
    timed = flows_to_unsw_rows(aggregate_flows([_tcp(1), _tcp(2), _tcp(3, reverse=True)]))[0]
    assert (timed["dur"], timed["rate"], timed["sload"], timed["dload"]) == (2, 1, 480, 0)
