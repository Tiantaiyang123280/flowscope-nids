"""One dumpcap invocation for one time-limited classroom session, only after the peer joins."""
import argparse
import ipaddress
from pathlib import Path
import subprocess
import time
import shutil

def capture(folder, interface, host, port, exe):
    peer = ipaddress.IPv4Address((folder/"peer.txt").read_text().strip())
    local = ipaddress.IPv4Interface(host)
    if peer not in local.network or not local.ip.is_private or peer==local.ip:
        raise ValueError("请使用另一台局域网设备")
    output = folder / "pair.pcapng"
    ready = folder / "capture.ready"
    if output.exists() or ready.exists():
        raise ValueError("本次会话已经启动采集，请勿重复启动。")
    filt = f"ip and tcp and host {local.ip} and host {peer} and port {port}"
    with subprocess.Popen([exe, "-i",interface, "-p", "-f",filt, "-a","duration:35",
                           "-a","filesize:4096","-w",str(output)],stderr=subprocess.PIPE) as cp:
        try:
            while True:
                message = cp.stderr.readline()
                if not message:
                    raise RuntimeError("未取得采集权限或接口不可用，已停止，不自动重试。")
                if b"pair.pcapng" in message:
                    break
            time.sleep(.35)
            ready.touch()
            cp.communicate(timeout=65)
            if cp.returncode:
                raise RuntimeError("采集异常，请核对已保存的文件")
        finally:
            if cp.poll() is None:
                cp.kill()
            ready.unlink(missing_ok=True)
    print(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("host",help="IPv4/prefix of lab server")
    parser.add_argument("interface",help="Wireshark interface")
    parser.add_argument("--port",type=int,default=18081)
    parser.add_argument("--dumpcap",default=shutil.which("dumpcap") or r"D:\soft\Wireshark\dumpcap.exe")
    x=parser.parse_args()
    capture(x.folder,x.interface,x.host,x.port,x.dumpcap)
