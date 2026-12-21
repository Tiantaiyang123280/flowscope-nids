"""Bounded offline TCP teaching records. Never persist request headers or payloads."""
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import uuid

from fastapi import APIRouter, UploadFile, HTTPException
from fastapi.responses import FileResponse
import numpy as np
import pandas as pd

from . import storage
from .paths import ROOT, RUNTIME
import joblib
from scripts.pcap_to_flow_csv import aggregate_flows, decode_packets, flows_to_unsw_rows

router = APIRouter(prefix="/api/lecture")
LIMIT = 12 * 1024 * 1024
MASK = 0xffffffff
FLAGS = [(2,"SYN"),(1,"FIN"),(4,"RST"),(8,"PSH"),(16,"ACK"),(32,"URG")]
LOG = logging.getLogger(__name__)


def messages(flow, forward):
    """Only the lab's no-body GET and fixed length HTTP/1.1 response contract."""
    chunks = []
    origin = flow.initial_syn_seq if forward else flow.synack_seq
    for p in flow.packets:
        if ((p.src_ip,p.src_port)==(flow.src_ip,flow.src_port)) != forward or not p.payload:
            continue
        if origin is None:
            origin = (p.tcp_seq-1) & MASK
        chunks.append(((p.tcp_seq-origin-1)&MASK, p.frame_number, p.payload))
    buf, spans = bytearray(), []
    for offset, frame, chunk in sorted(chunks):
        if offset > len(buf):
            return [], "TCP 字节流有缺口"
        overlap = min(len(buf)-offset, len(chunk))
        if buf[offset:offset+overlap] != chunk[:overlap]:
            return [], "重叠数据不一致"
        if len(chunk) > overlap:
            spans.append((len(buf), offset+len(chunk), frame))
            buf.extend(chunk[overlap:])
    result, pos, index = [], 0, 0
    while pos < len(buf):
        e = buf.find(b"\r\n\r\n",pos)
        if e < 0 or e-pos>65536:
            return result, "无法完整读取明文 HTTP 头"
        header = bytes(buf[pos:e])
        first = header.split(b"\r\n")[0]
        sizes = re.findall(rb"(?im)^Content-Length:[ \t]*(\d+)[ \t]*\r?$",header)
        if len(sizes)>1 or re.search(rb"(?im)^Transfer-Encoding:",header) or (sizes and len(sizes[0])>9):
            return result, "消息长度需人工核对"
        length = int(sizes[0]) if sizes else 0
        if forward:
            if not first.startswith(b"GET ") or not first.endswith(b" HTTP/1.1") or length:
                return result, "仅自动核验无请求体的 HTTP/1.1 GET"
            tag = re.search(rb"/([1-5][AB][12]) HTTP/1\.1$",first)
            event = tag[1].decode() if tag else ""
            label = "GET"
        else:
            if not first.startswith(b"HTTP/1.1 ") or not sizes or not first[9:12].isdigit():
                return result,"响应无可核验长度"
            label, event = first[9:12].decode(), ""
        end = e + 4 + length
        if end > len(buf):
            return result, "响应体不完整"
        while spans[index][1] <= pos:
            index += 1
        start_frame = spans[index][2]
        finish = start_frame
        while spans[index][1] < end:
            index += 1
            finish = max(finish, spans[index][2])
        result.append(dict(start=start_frame, end=finish, label=label, size=length, event=event,
                           digest=sha256(buf[e+4:end]).hexdigest() if length else None))
        pos = end
        if len(result)>250:
            raise ValueError("单连接消息过多，请只导出实验请求。")
    return result, None


def infer(rows):
    """Score TCP flows with the same estimator and field order used in the course evaluation."""
    path = ROOT / "demo" / "tcp-detector.joblib"
    try:
        receipt = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        fingerprint = sha256(path.read_bytes()).hexdigest()
        if fingerprint != receipt["modelSha"] or receipt["fields"] != ["dur", "spkts", "dpkts"]:
            raise ValueError("模型或字段校验失败")
        model = joblib.load(path)
        if list(model.classes_) != [0, 1] or list(model.feature_names_in_) != receipt["fields"]:
            raise ValueError("类别或特征顺序不符")
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
        matrix = pd.DataFrame(rows)[receipt["fields"]]
        probs = model.predict_proba(matrix)
        return [dict(label=("Normal","Attack")[int(prob.argmax())], probability=float(prob.max()),
                     attackScore=float(prob[1]), model=fingerprint, method=receipt["winner"])
                for prob in probs]
    except Exception:
        LOG.exception("检测模型不可用，保留独立报文分析")
        return [None]*len(rows)


def analyze(raw):
    if not raw or len(raw)>LIMIT:
        raise ValueError("请选择不超过 12 MiB 的非空文件。")
    packets=decode_packets(raw, 12000)
    tcp=[p for p in packets if p.proto=="tcp"]
    if not tcp:
        raise ValueError("未发现完整的 IPv4 TCP 报文。")
    base=tcp[0].time_ns
    for p in tcp:
        p.timestamp=(p.time_ns-base)/1e9
    flows=aggregate_flows(tcp)
    if len(flows)>300:
        raise ValueError("超过 300 条连接，请过滤后再导入。")
    rows=flows_to_unsw_rows(flows)
    result=[]
    for number,(flow,row,pred) in enumerate(zip(flows,rows,infer(rows))):
        req,req_error=messages(flow,True)
        res,res_error=messages(flow,False)
        frames=[]
        for p in flow.packets:
            fwd=(p.src_ip,p.src_port)==(flow.src_ip,flow.src_port)
            own,other=flow.initial_syn_seq,flow.synack_seq
            if not fwd:
                own,other=other,own
            tags=[msg['label'] for msg in req+res if msg['start']==p.frame_number]
            frames.append(dict(n=p.frame_number,us=(p.time_ns-base)/1000,forward=fwd,
                flags=" ".join(name for bit,name in FLAGS if p.tcp_flags & bit),
                seq=None if own is None else (p.tcp_seq-own)&MASK,
                ack=None if other is None or not p.tcp_flags&16 else (p.tcp_ack-other)&MASK,
                rawSeq=p.tcp_seq,rawAck=p.tcp_ack if p.tcp_flags&16 else None,
                length=len(p.payload),ttl=p.ttl,wire=p.length,step=p.handshake_step,tag=" · ".join(tags)))
        handshake = [p for p in frames if p["step"]]
        issue=req_error or res_error
        if len(handshake)!=3:
            issue="未观察到完整握手"
        elif len(req)!=len(res):
            issue="请求与响应数量不一致"
        elif any(a['end']>b['start'] for a,b in zip(req,res)):
            issue="请求响应顺序异常"
        elif any(a['us']>b['us'] for a,b in zip(frames,frames[1:])):
            issue="时间戳逆序"
        related = [j for j in range(max(0,number-99),number+1)
                   if flows[j].src_ip == flow.src_ip]
        result.append(dict(id=number,sameSource=related,client=flow.src_port,server=flow.dst_port,
            link=flow.packets[0].link,frames=frames,requests=req,responses=res,
            issue=issue,handshakeUs=None if len(handshake)!=3 else round(handshake[2]["us"]-handshake[0]["us"],3),
            features={k:row[k] for k in ("proto","dur","spkts","dpkts","ct_src_ltm","state")},prediction=pred))
    return dict(sha256=sha256(raw).hexdigest(),size=len(raw),epochNs=str(base),
                ticks=str(tcp[0].ticks_per_second),tcpFrames=len(tcp),flows=result)


def index():
    with storage.connection() as db:
        db.execute("CREATE TABLE IF NOT EXISTS lectures(id TEXT PRIMARY KEY, name TEXT, created TEXT, digest TEXT)")
        return [dict(r) for r in db.execute("SELECT * FROM lectures ORDER BY created DESC LIMIT 100")]


def locate(key):
    if not re.fullmatch(r"[0-9a-f]{24}",key):
        raise HTTPException(404,"案例不存在")
    target=RUNTIME/"lecture"/(key+".parquet")
    if not target.is_file():
        raise HTTPException(404,"案例不存在")
    return target


@router.get("")
def list_cases():
    return {"samples":(ROOT/"demo/lecture.json").exists(),"cases":index()}


@router.get("/sample")
def sample():
    path=ROOT/"demo/lecture.json"
    if not path.is_file():
        raise HTTPException(404,"请先导入实抓文件")
    return FileResponse(path,media_type="application/json")


@router.post("")
def upload(file:UploadFile):
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in (".pcap",".pcapng",".cap"):
        raise ValueError("仅接受 PCAP、PCAPNG 或 CAP 文件。")
    data=analyze(file.file.read(LIMIT+1))
    data.update(id=uuid.uuid4().hex[:24],name=Path(file.filename.replace("\\","/")).name[:110],source="现场导入 · 来源待说明")
    folder=RUNTIME/"lecture"
    folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([dict(flow=f["id"],record=json.dumps(f,ensure_ascii=False)) for f in data["flows"]]).to_parquet(folder/(data["id"]+".parquet"))
    index()
    with storage.connection() as db:
        db.execute("INSERT INTO lectures VALUES(?,?,?,?)",(data['id'],data["name"],storage.now(),json.dumps({k:v for k,v in data.items() if k!="flows"},ensure_ascii=False)))
    return data


@router.get("/{key}")
def recall(key:str):
    path=locate(key)
    with storage.connection() as db:
        record=db.execute("SELECT digest FROM lectures WHERE id=?",(key,)).fetchone()
    if record is None:
        raise HTTPException(404,"案例不存在")
    return dict(**json.loads(record[0]), flows=[json.loads(x) for x in pd.read_parquet(path).record])
