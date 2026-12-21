"""Time-limited classroom HTTP endpoint. No file serving, system changes or automatic capture."""
import argparse
import ipaddress
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from http_lab import BODY

PAGE = """<!doctype html><html lang=zh-CN><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>FlowScope 双机实验</title>
<link rel=icon href="data:,"><style>body{background:#0b1422;color:#edf4ff;font:18px/1.8 'Microsoft YaHei',sans-serif;max-width:720px;margin:10vh auto;padding:24px}
small,strong{color:#62e3c0}button{padding:14px 24px;border:0;border-radius:9px;background:#62e3c0;font:inherit}button:disabled{opacity:.5}pre{white-space:pre-wrap}</style>
<small>FlowScope 3.0　/　双机局域网</small><h1>两次请求需要几条连接？</h1>
<p>这台电脑是客户端。另一台电脑只提供固定的实验文本。开始后将用浏览器访问 5 轮，每轮比较短连接与尝试复用连接。服务端需先准备采集。</p>
<button id="go">开始双机实验</button><p id="state">已连接。点击开始后请保留此页。</p><pre id="records"></pre>
<script>
const btn=document.getElementById('go'),info=document.getElementById('state'),log=document.getElementById('records');
const delay=t=>new Promise(r=>setTimeout(r,t));
async function read(key){
 const r=await fetch(location.pathname+'/'+key,{cache:'no-store',credentials:'omit',referrerPolicy:'no-referrer'});
 if(!r.ok) throw Error('HTTP '+r.status);
 const data=await r.arrayBuffer();
 return [data.byteLength,r.headers.get('X-Session')];
}
btn.onclick=async()=>{
 btn.disabled=true;
 try{
  info.textContent='已就绪，等待另一台电脑开始采集。请保持此页打开。';
  let ok=false;
  for(let n=0;n<600;n++){if((await read('ready'))[1]==='ready'){ok=true;break}await delay(1700)}
  if(!ok)throw Error('等待采集超时');
  await delay(450);
  for(let i=1;i<=5;i++){
   for(const g of (i%2?'AB':'BA')){
    info.textContent='正在进行第 '+i+' 轮 · '+g+' 组';
    const a=await read(i+g+'1');await delay(120);const b=await read(i+g+'2');
    log.textContent+=i+' / '+g+'　'+a[0]+' + '+b[0]+' 字节　'+(a[1]===b[1]?'复用连接':'不同连接')+String.fromCharCode(10);
    await delay(200);
   }
  }
  info.textContent='访问完成。请在另一台电脑核对抓包。';
 }catch(e){info.textContent='未完成 · '+e.message}
};
</script></html>""".encode()


class Server(ThreadingHTTPServer):
    def verify_request(self, request, address):
        return ipaddress.ip_address(address[0]) in self.network


class Lesson(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(10)
        self.ident = secrets.token_hex(5)

    def log_message(self, *args):
        pass

    def do_GET(self):
        srv = self.server
        target = self.path.split("?")[0]
        if self.headers.get("Host") != srv.host or not target.startswith(srv.path):
            return self.send_error(404)
        key = target[len(srv.path):].lstrip("/")
        peer = self.client_address[0]
        if key not in srv.allowed:
            return self.send_error(404)
        with srv.guard:
            if srv.peer and srv.peer != peer:
                return self.send_error(403)
            if key == "ready" and not srv.peer:
                srv.peer = peer
                (srv.folder / "peer.txt").write_text(peer)
        tag, data, kind = self.ident, BODY, "text/plain"
        if key == "":
            data, kind = PAGE, "text/html"
        elif key == "ready":
            tag = "ready" if (srv.folder / "capture.ready").exists() else "waiting"
            data = tag.encode()
        elif not (srv.folder / "capture.ready").exists() or not srv.peer:
            return self.send_error(409)
        close = not key or key == "ready" or key[1:] != "B1"
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Session", tag)
        self.send_header("Connection", "close" if close else "keep-alive")
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()
        self.close_connection = close
        if key != "ready":
            with srv.guard, (srv.folder / "requests.jsonl").open("a") as log:
                print(json.dumps(dict(time_ns=time.time_ns(), event=key or "page", port=self.client_address[1],
                                      connection=tag, size=len(data))), file=log)
                if key=="5B2":
                    srv.finish = time.monotonic()+6


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("interface", help="client-facing private IPv4/prefix of your own lab server")
    p.add_argument("--port", type=int,default=18081)
    p.add_argument("--out", type=Path,default=Path("output/v3/lan"))
    args = p.parse_args()
    addr = ipaddress.IPv4Interface(args.interface)
    if not addr.ip.is_private or addr.ip.is_unspecified or addr.network.prefixlen < 16:
        p.error("仅支持指定的局域网或回环地址")
    with Server((str(addr.ip),args.port),Lesson) as srv:
        srv.folder = args.out / time.strftime("%Y%m%d-%H%M%S")
        srv.folder.mkdir(parents=True)
        srv.guard, srv.network, srv.peer = threading.Lock(), addr.network, None
        srv.host, srv.path = f"{addr.ip}:{args.port}", "/" + secrets.token_hex(4)
        srv.allowed = {"","ready"} | {f"{i}{g}{j}" for i in range(1,6) for g in "AB" for j in "12"}
        srv.timeout, srv.finish = 1, time.monotonic()+1800
        print(f"http://{srv.host}{srv.path}",srv.folder,flush=True)
        while time.monotonic()<srv.finish and not (srv.folder / "stop").exists():
            srv.handle_request()
