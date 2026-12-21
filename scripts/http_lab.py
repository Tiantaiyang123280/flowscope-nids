"""HTTP/1.1 classroom experiment. Only exchange a constant public resource on a lab host."""
import argparse
import hashlib
import http.client
import ipaddress
import json
from pathlib import Path
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BODY = b"FlowScope / TCP HTTP lab\n" * 64
RESOURCE = "/lesson.txt"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path != RESOURCE:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(BODY)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(BODY)
        self.wfile.flush()
        print(json.dumps(dict(at=time.time(), client=self.client_address[1],
                              close=self.close_connection, size=len(BODY))), flush=True)


def requests(host, port, group, gap):
    results = []
    client = http.client.HTTPConnection(host, port, timeout=3)
    try:
        for index in range(2):
            if index:
                time.sleep(gap)
            if client.sock is None:
                client.connect()
            local = client.sock.getsockname()[1]
            client.request("GET", RESOURCE, headers={
                "Connection": "close" if group == "A" or index else "keep-alive"})
            with client.getresponse() as reply:
                content = reply.read()
                if reply.status != 200 or content != BODY:
                    raise ValueError("实验服务返回内容不一致")
                results.append(dict(port=local, status=reply.status, size=len(content),
                                    sha256=hashlib.sha256(content).hexdigest()))
        return results
    finally:
        client.close()


def trial(args, group, folder, run):
    name = f"{run:02d}-{group}"
    receipt = dict(environment=args.mode, group=group, round=run, gap=args.gap,
                   started=datetime.now().astimezone().isoformat(), server=args.host,
                   port=args.port)
    try:
        receipt["requests"] = requests(args.host, args.port, group, args.gap)
    except Exception as exc:
        receipt["error"] = str(exc)
    finally:
        (folder / (name + ".json")).write_text(json.dumps(receipt, indent=2, ensure_ascii=False),encoding="utf8")
        print(name, receipt.get("error", receipt.get("requests")), flush=True)
    if receipt.get('error'):
        raise RuntimeError(receipt['error'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["loopback","server","client"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--rounds", type=int, choices=range(1,11), default=1)
    parser.add_argument("--group", choices=["A","B","both"], default="both")
    parser.add_argument("--gap", type=float, default=.12)
    parser.add_argument("--out", type=Path, default=Path("output/http-lab"))
    args = parser.parse_args()
    ip = ipaddress.IPv4Address(args.host)
    if not ip.is_private or ip.is_unspecified or ip.is_multicast or (args.mode=="loopback" and not ip.is_loopback):
        parser.error("只允许本人实验设备的局域网或回环地址")
    if not 0 <= args.gap <= 1 or not 1024 <= args.port <= 65535:
        parser.error("端口或请求间隔超出范围")
    server = None
    if args.mode != "client":
        server = ThreadingHTTPServer((args.host, args.port), Handler)
        print("HTTP/1.1",server.server_address, flush=True)
        if args.mode == "server":
            with server:
                server.serve_forever()
            return
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        folder = args.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True)
        print(folder, flush=True)
        for n in range(1, args.rounds+1):
            groups = ("AB" if n%2 else "BA") if args.group=="both" else args.group
            for group in groups:
                trial(args, group, folder, n)
    finally:
        if server:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
