"""Match original classroom traces against independent TShark dissection and server records."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import statistics
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flowscope.lecture import analyze


def verify(folder, tshark):
    raw=folder/"pair.pcapng"
    data=analyze(raw.read_bytes())
    log=[json.loads(line) for line in (folder/"requests.jsonl").read_text().splitlines()]
    events={r["event"]:r for r in log if r["event"]!="page"}
    fields="frame.number frame.time_relative tcp.stream tcp.srcport tcp.flags tcp.seq tcp.ack tcp.len http.request.method http.response.code http.content_length tcp.analysis.retransmission".split()
    out=subprocess.check_output([tshark,"-n","-r",str(raw),"-d","tcp.port==18081,http","-T","fields"]+
                                [a for field in fields for a in ("-e",field)]).decode()
    (folder/"tshark.tsv").write_bytes(out.encode("utf8"))
    frames=list(csv.reader(out.splitlines(),delimiter="\t"))
    assert len(frames)==data["tcpFrames"]
    requests={}
    response_frames=[]
    for f in data["flows"]:
        for pkt in f["frames"]:
            r=frames[pkt["n"]-1]
            assert [pkt['n'],f["id"],f["client"] if pkt["forward"] else f["server"],pkt['seq'],pkt['ack'] or 0,pkt["length"]]==[int(r[i]) for i in [0,2,3,5,6,7]]
            assert abs(float(Decimal(r[1])*10**6)-pkt["us"])<0.001
        assert f["issue"] is None
        for q,resp in zip(f["requests"],f["responses"]):
            assert frames[q["end"]-1][8]=="GET" and frames[resp["end"]-1][9:11]==["200",str(resp["size"])]
            response_frames.append(resp["end"])
            if q["event"]:
                assert q["event"] not in requests
                requests[q["event"]]=f
                assert events[q['event']]['port']==f['client'] and events[q['event']]['size']==resp["size"]==1600
    assert len(events)==len(requests)==20 and len(response_frames)==sum(r[9]=='200' for r in frames)
    assert len({x['digest'] for f in requests.values() for x in f['responses']})==1
    rows=[]
    for i in range(1,6):
        for g in "AB":
            key=f"{i}{g}"
            a,b=requests[key+"1"],requests[key+"2"]
            assert (a is b)==(events[key+"1"]["connection"]==events[key+"2"]["connection"])
            group=[a] if a is b else [a,b]
            finish=b["responses"][-1]["end"]
            elapsed=(float(frames[finish-1][1])*1e6-a["frames"][0]["us"])/1000
            rows.append(dict(round=i,group=g,streams=[f["id"] for f in group],handshakes=sum(f['handshakeUs'] is not None for f in group),
                frames=sum(len(f['frames']) for f in group),ms=round(elapsed,4),requests=[q['start'] for f in group for q in f['requests']],
                responses=[x['end'] for f in group for x in f['responses']],errors=sum(f['prediction']['label']!='Normal' for f in group)))
    data.update(source="双机热点实抓 · 服务器侧 · 浏览器访问",name=raw.name,rounds=rows,id='sample')
    with (folder/"rounds.csv").open('w',encoding="utf-8-sig",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)
    print('median A/B, paired A-B',*[statistics.median(r['ms'] for r in rows if r["group"]==g) for g in "AB"],statistics.median(a['ms']-b['ms'] for a,b in zip(rows[::2],rows[1::2])))
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--tshark",default="tshark")
    p.add_argument("--save",type=Path)
    args=p.parse_args()
    if not __debug__:
        p.error("必须启用核验断言，请勿使用 python -O")
    data=verify(args.folder,args.tshark)
    if args.save:
        args.save.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")),encoding="utf8")
