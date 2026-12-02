"""Read-only supplementary ten-class CPU evidence, separate from official test ranking."""
from pathlib import Path
import re
from fastapi import HTTPException
from .paths import RESEARCH,resolve_record_path
from .tabicl_study import BENCH
from .nf_detection import read_page
from .io import read_json,sha256


def summary():
    base=[read_json(p) for p in sorted((BENCH/'runs').glob('*/run.json'))]
    runs=[r for r in base if r.get('status')=='complete' and r.get('evaluation')=='validation'];fusion=read_json(RESEARCH/'tabicl_fusion_validation.json',{})
    compact=[]
    for r in runs:
        row={k:r[k] for k in ['id','model','seed','context_rows','fit_seconds','elapsed_seconds','peak_memory_mb']}
        row['metrics']={k:r['metrics'][k] for k in ['macro_f1','accuracy','false_positive_rate','per_class','confusion_matrix']};compact.append(row)
    return {'dataset':'UNSW-NB15','classes':10,'evaluation':'fixed35069-row development validation','runs':compact,
            'progress':read_json(RESEARCH/'tabicl_progress.json',{}),'postprocess':{k:v for k,v in fusion.items() if k!='runs'},
            'postprocess_runs':[{k:r[k] for k in ['id','context_rows','prior_power','tabicl_weight']}|{'macro_f1':r['metrics']['macro_f1']} for p in sorted((BENCH/'postprocess').glob('*/run.json')) if (r:=read_json(p)).get('status')=='complete'],
            'test_performance_evaluated':False,'sota_claim_allowed':False,'promotion_margin_required':.002,
            'scope':'CPU synthetic-pretrained method; training-only contexts and encoders. Prior/fusion grid is development-only, no OOF claim or new official-test result.'}


def prediction_file(id):
    if not re.fullmatch('[A-Za-z0-9_.-]+',id):raise HTTPException(404,'补充实验不存在')
    candidates=[BENCH/'runs'/id/'run.json',BENCH/'postprocess'/id/'run.json'];record=next((read_json(p) for p in candidates if p.exists()),None)
    if not record or record.get('status')!='complete' or 'prediction_path' not in record:raise HTTPException(404,'补充预测尚未完成')
    path=resolve_record_path(record['prediction_path'])
    if not path.is_file() or not path.resolve().is_relative_to(BENCH.resolve()):raise HTTPException(404,'预测文件未在本机保存')
    if sha256(path)!=record['prediction_sha256']:raise HTTPException(409,'补充预测校验失败')
    return path


def page(id,offset=0,limit=20):
    if offset<0 or not 1<=limit<=200:raise HTTPException(422,'分页参数超出范围')
    return {'total':35069,'rows':read_page(prediction_file(id),offset,limit)}
