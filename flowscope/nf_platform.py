"""Read-only, protocol-separated NF-v3 evidence and real prediction records."""
from pathlib import Path
import re
import pandas as pd,numpy as np
from fastapi import HTTPException
from .paths import RESEARCH,ARTIFACTS,DATA,resolve_record_path
from .io import read_json,sha256

BENCH=ARTIFACTS/'benchmarks/nf-unsw-v3-graphids-v1'


def records():
    rows=[]
    for p in sorted(BENCH.rglob('run.json')):
        r=read_json(p)
        if r.get('status')=='complete' and r.get('evaluation')=='validation' and r.get('benchmark')=='nf-unsw-v3-graphids-v1':rows.append(r)
    for p in sorted((BENCH/'confirmation').glob('seed-*/validation.json')):
        r=read_json(p)
        for role,item in r.get('items',{}).items():
            rows.append({'id':f'confirmation-{role}-{r["seed"]}','status':'complete','benchmark':r['benchmark'],'seed':r['seed'],
                         'evaluation':'validation','model':'graph_role_logistic' if role=='primary' else 'graph_prototype_raw',
                         'study':'多种子确认','plan_sha256':r['plan_sha256'],**item})
    portable=read_json(RESEARCH/'graphids_portable_validation.json')
    for p in sorted((BENCH/'density_confirmation').glob('seed-*/validation.json')):
        r=read_json(p)
        if r.get('status')=='complete':rows.append(r)
    for p in sorted((BENCH/'service_confirmation').glob('seed-*/validation.json')):
        r=read_json(p)
        if r.get('status')=='complete':rows.append(r)
    if portable:
        rows.append({'id':'reference-portable-42','model':'GraphIDS released checkpoint / CPU portable','seed':42,'evaluation':'validation',
                     'status':portable['status'],'study':'公开权重移植核查','metrics':portable['metrics_original_threshold'],
                     'prediction_path':portable['prediction_path'],'prediction_sha256':portable['prediction_sha256'],
                     'limitations':portable['qualification'],'native_DGL_executed':False})
    return rows


def test_records():
    return [r for p in sorted((BENCH/'official_runs').glob('*/run.json')) if (r:=read_json(p)).get('status')=='complete']


def summary():
    manifest=read_json(DATA/'processed/nf-unsw-v3-graphids-v1/manifest.json',{})
    confirmation=read_json(RESEARCH/'nf_confirmation_validation.json',{})
    final=read_json(RESEARCH/'nf_official_confirmation.json',{})
    guard=read_json(RESEARCH/'nf_copula_scale_guard_progress.json',{})
    return {'protocol':'nf-unsw-v3-graphids-v1','dataset':'NF-UNSW-NB15-v3','manifest':manifest,
            'runs':records(),'confirmation':{k:confirmation[k] for k in ['seeds','primary_macro_f1_mean','primary_macro_f1_std'] if k in confirmation},
            'density_confirmation':{k:v for k,v in read_json(RESEARCH/'nf_density_confirmation_validation.json',{}).items() if k!='runs'},
            'service_confirmation':{k:v for k,v in read_json(RESEARCH/'nf_service_confirmation_validation.json',{}).items() if k!='runs'},
            'test_confirmation':{k:v for k,v in final.items() if k!='runs'},'test_runs':[r for r in test_records() if r['id'].startswith('nf-v1-20261101-')],
            'direction_confirmation':{k:v for k,v in read_json(RESEARCH/'nf_direction_confirmation_validation.json',{}).items() if k!='runs'},
            'direction_test_confirmation':{k:v for k,v in read_json(RESEARCH/'nf_direction_official_confirmation.json',{}).items() if k!='runs'},
            'additional_test_runs':[r for r in test_records() if r.get('cohort_id')=='nf-v2-direction-20261102'],
            'direction_test_confidence':read_json(RESEARCH/'nf_direction_test_validation.json',{}).get('comparisons',[]),
            'feature_study':read_json(RESEARCH/'nf_feature_challenge_validation.json',{}),
            'augmentation_study':{k:v for k,v in read_json(RESEARCH/'nf_graph_augmentation_validation.json',{}).items() if k!='runs'},
            'copula_scale_progress':read_json(RESEARCH/'nf_copula_scale_progress.json',{}),
            'copula_scale_resource_guard':guard,
            'test_confidence':read_json(RESEARCH/'nf_test_validation_and_confidence.json',{}).get('comparisons',[]),
            'identity_stress':read_json(RESEARCH/'nf_identity_stress_validation.json',{}).get('items',[]),
            'test_performance_evaluated':final.get('test_performance_evaluated',False),'sota_claim_allowed':False,
            'sota_status':'首轮14项冻结测试已完成，公开最优核验仍未完成' if final.get('status')=='complete' else '公开最优未核验，扩展测试集尚未评估',
            'public_references':[{'model':'GraphIDS / NeurIPS2025','macro_f1':.9961,'std':.0084,'average_precision':.9998,
                                  'scope':'论文多种子测试均值；不能与本地验证分数直接宣布胜出','url':'https://proceedings.neurips.cc/paper_files/paper/2025/file/9ddb13ae9150f99298065d889f951014-Paper-Conference.pdf'},
                                 {'model':'GateNIDS / July2026','macro_f1':.9998,'average_precision':.9999,
                                  'scope':'摘要F1，平均方式、划分及GBAR训练标签用途待核查','url':'https://data.mendeley.com/datasets/cdwfv3mwxc/1'}],
            'limitations':['IP有向对支持集可获得极高验证分数，但依赖跨划分共享实体身份。',
                           '图角色模型不保存IP名称，重命名不变仍不代表新网络泛化。',
                           '49个数值边特征和每个评估分区的完整无标签图参与聚合；不能将每行独立检测与完整图检测等同。',
                           'TTL频率本身提供很强的辨别线索，需与真实网络中的效果区分。',
                           'CPU移植核查保留作者Transformer类和公开权重，但没有执行原生DGL/CUDA。']}


def prediction_file(id):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',id):raise HTTPException(404,'实验不存在')
    record=next((r for r in records()+test_records() if r['id']==id),None)
    if record is None:raise HTTPException(404,'扩展实验不存在')
    p=resolve_record_path(record['prediction_path'])
    if not p.resolve().is_relative_to(BENCH.resolve()) or not p.is_file():raise HTTPException(404,'预测文件不存在')
    if sha256(p)!=record['prediction_sha256']:raise HTTPException(409,'预测文件校验失败')
    return p


def prediction_rows(id,offset=0,limit=20):
    if offset<0 or not 1<=limit<=200:raise HTTPException(422,'分页参数超出范围')
    frame=pd.read_parquet(prediction_file(id));part=frame.iloc[offset:offset+limit]
    return {'total':len(frame),'offset':offset,'limit':limit,'rows':part.replace([np.inf,-np.inf],np.nan).where(pd.notna(part),None).to_dict('records')}
