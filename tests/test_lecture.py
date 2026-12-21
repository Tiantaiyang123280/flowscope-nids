"""Parser edge tests use isolated byte fixtures. No generated data is used for lecture evidence."""
from pathlib import Path
import json
import struct
import pytest
from fastapi.testclient import TestClient
from flowscope import lecture,storage
from flowscope.api import app
from flowscope.capture_records import read_frames
from scripts.pcap_to_flow_csv import PacketRecord, aggregate_flows

ROOT=Path(__file__).resolve().parents[1]


def block(kind, data, order="<"):
    n=len(data)+12
    return struct.pack(order+"II",kind,n)+data+struct.pack(order+"I",n)


@pytest.mark.parametrize("order",["<",">"])
def test_ng_precision(order):
    section=block(0x0a0d0d0a,struct.pack(order+"IHHq",0x1a2b3c4d,1,0,-1),order)
    iface=block(1,struct.pack(order+"HHIHHB3x",0,0,65535,9,1,9),order)
    epb=block(6,struct.pack(order+"IIIII",0,0,987654321,4,4)+b"test",order)
    item,=read_frames(section+iface+epb)
    assert item.number==1 and item.ns==987654321 and item.link==0
    with pytest.raises(ValueError):
        list(read_frames(section+iface+epb[:-1]))


def pkt(n,seq,body=b"",flags=16):
    return PacketRecord(n,60,"a","b",6,"tcp",64,1234,80,tcp_seq=seq,tcp_flags=flags,payload=body,frame_number=n)


def test_split_and_retransmission():
    one=b"GET /lab/1B1 HTTP/1.1\r\n\r\n"
    two=one.replace(b"1B1",b"1B2")
    flow,=aggregate_flows([pkt(1,0,flags=2),pkt(2,1,one[:8]),pkt(3,1,one[:8]),pkt(4,9,one[8:]+two)])
    req,issue=lecture.messages(flow,True)
    assert issue is None and [x['event'] for x in req]==['1B1','1B2']
    assert req[0]['start']==2 and req[0]['end']==4
    flow.packets.pop(1)
    flow.packets.pop(1)
    assert lecture.messages(flow,True)[1]


def test_new_syn_and_repeated_syn():
    rows=aggregate_flows([pkt(1,2,flags=2),pkt(2,2,flags=2),pkt(3,33,flags=2)])
    assert len(rows)==2 and rows[0].spkts==2


def test_missing_model(monkeypatch,tmp_path):
    monkeypatch.setattr(lecture,"ROOT",tmp_path)
    d=lecture.analyze((ROOT/"demo/simulated_capture.pcap").read_bytes())
    assert all(f["prediction"] is None for f in d["flows"])
    assert any(f['handshakeUs'] is None for f in d["flows"])


def test_real_sample():
    d=json.loads((ROOT/"demo/lecture.json").read_text(encoding="utf8"))
    assert d['tcpFrames']==201 and len(d['rounds'])==10
    assert d['flows'][3]['requests'][1]['start']==40
    assert d['flows'][3]['frames'][8]['seq']==373
    assert sum(r['errors'] for r in d['rounds'])==3
    assert all(r['handshakes']==(2 if r['group']=='A' else 1) for r in d['rounds'])


def test_upload_recall_isolation(monkeypatch,tmp_path):
    monkeypatch.setattr(lecture,"RUNTIME",tmp_path)
    monkeypatch.setattr(storage,"RUNTIME",tmp_path)
    client=TestClient(app)
    upload=lambda name,data:client.post("/api/lecture",files={"file":(name,data)})
    raw=(ROOT/"demo/simulated_capture.pcap").read_bytes()
    r=upload('trace.pcap',raw)
    assert r.status_code==200
    doc=r.json()
    assert '待说明' in doc['source']
    assert upload('bad.pcapng',b'bad').status_code==422
    assert upload('bad.txt',raw).status_code==422
    assert client.get("/api/lecture/"+doc["id"]).json()==doc
    assert "payload" not in r.text and "src_ip" not in r.text
    assert client.get("/api/lecture/no").status_code==404

def test_same_source_explanation():
    data=lecture.analyze((ROOT/'demo/simulated_capture.pcap').read_bytes())
    for f in data['flows']:
        assert len(f['sameSource'])==f['features']['ct_src_ltm']
        assert f['sameSource'][-1]==f['id']
        assert all(0<=f['id']-i<100 for i in f['sameSource'])


def test_lecture_reimport(tmp_path,monkeypatch):
    import os
    if not os.getenv('FLOWSCOPE_CLASS_PCAP'):
        pytest.skip('Set FLOWSCOPE_CLASS_PCAP to the private original capture')
    raw=Path(os.environ['FLOWSCOPE_CLASS_PCAP']).read_bytes()
    sample=json.loads((ROOT/'demo/lecture.json').read_text(encoding='utf8'))
    proof=json.loads((ROOT/'frontend/src/courseCase.json').read_text(encoding='utf8'))
    monkeypatch.setattr(lecture,'RUNTIME',tmp_path)
    monkeypatch.setattr(storage,'RUNTIME',tmp_path)
    with TestClient(app) as client:
        for _ in range(2):
            x=client.post('/api/lecture',files={'file':('pair.pcapng',raw)}).json()
            assert x['sha256']==proof['sha']==sample['sha256']
            assert x['flows']==sample['flows']
            assert client.get('/api/lecture/'+x['id']).json()==x
            assert x['flows'][2]['sameSource']==[0,1,2]
            for entry in proof['events']:
                v=x['flows'][entry['flow']]
                assert v['prediction']['model']==proof['model']
                i=next(i for i,q in enumerate(v['requests']) if q['event']==entry['event'])
                assert entry['port']==v['client'] and entry['frame']==v['requests'][i]['start']
                assert entry['size']==v['responses'][i]['size']

def test_tcp_course_model_matches_evidence():
    """The classifier in the presentation must be the frozen public-data model."""
    import hashlib
    d=json.loads((ROOT/'demo/lecture.json').read_text(encoding='utf8'))
    receipt=json.loads((ROOT/'demo/tcp-detector.json').read_text(encoding='utf8'))
    scores=receipt['scores']
    assert receipt['modelSha']==hashlib.sha256((ROOT/'demo/tcp-detector.joblib').read_bytes()).hexdigest()
    assert receipt['winner']=='RF'
    assert max((scores[k+'_dur_spkts_dpkts']['macro'],k) for k in ['RF','DT','LR'])[1]==receipt['winner']
    for r in [*scores.values(),receipt['test']]:
        (tn,fp),(fn,tp)=r['matrix']
        assert tn+fp+fn+tp==r['rows']
        assert r['macro']==pytest.approx((tp/(2*tp+fp+fn))+(tn/(2*tn+fp+fn)))
    rows=[{k:f['features'][k] for k in receipt['fields']} for f in d['flows']]
    predictions=lecture.infer(rows)
    assert [i for i,pred in enumerate(predictions) if i and pred['label']=='Attack']==[1,5,8]
    assert predictions[2]['label']=='Normal'
    assert rows[2]=={'dur':0.0196608,'spkts':5,'dpkts':6}
    assert all(pred==f['prediction'] for pred,f in zip(predictions,d['flows']))

