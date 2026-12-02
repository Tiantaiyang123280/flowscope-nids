"""Read-only independent full-CIC protocol results, separate from NF-UNSW."""
from pathlib import Path
import re
import numpy as np
from fastapi import HTTPException
from .nf_cic2018_prepare import NAME,PROCESSED,BENCHMARK
from .nf_detection import read_page
from .paths import RESEARCH,resolve_record_path
from .io import read_json,sha256


def records():
    return [r for folder in ['runs','fusion_challenge','graph_challenge'] for p in sorted((BENCHMARK/folder).glob('*/run.json')) if (r:=read_json(p)).get('status')=='complete']


def summary():
    validation=read_json(RESEARCH/'nf_cic2018_transfer_validation.json',{});all_runs=records();manifest=read_json(PROCESSED/'manifest.json',{})
    means=[]
    for family in ['normal_service_density','pair_novelty','service_density_without_ip','numeric_copula_extra_trees']:
        runs=[r for r in validation.get('runs',[]) if r['model']==family];values=[r['metrics']['macro_f1'] for r in runs]
        if runs:means.append({'family':family,'runs':len(runs),'macro_f1_mean':float(np.mean(values)),'macro_f1_std':float(np.std(values,ddof=1)) if len(runs)>1 else None})
    return {'protocol':NAME,'dataset':'NF-CICIDS2018-v3','rows':manifest.get('rows'),'splits':manifest.get('splits',{}),
            'fixed_transfer':{k:v for k,v in validation.items() if k!='runs'},'family_summary':means,'runs':all_runs,
            'graph_progress':read_json(RESEARCH/'nf_cic2018_graph_challenge_progress.json',{}),'test_performance_evaluated':False,'sota_claim_allowed':False,
            'protocol_qualification':'本页使用完整20115529行。GraphIDS论文CIC实验按Attack先抽样20%，本页不能直接宣布超过该论文同协议成绩。',
            'primary_rule':'固定迁移主方案在本数据集首个模型结果前确定；补充开发结果不能追溯更换该主方案。',
            'source':'https://staff.itee.uq.edu.au/marius/NIDS_datasets/'}


def prediction_file(id):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',id):raise HTTPException(404,'实验不存在')
    record=next((r for r in records() if r['id']==id),None)
    if record is None:raise HTTPException(404,'独立CIC实验不存在')
    path=resolve_record_path(record['prediction_path'])
    if not path.resolve().is_relative_to(BENCHMARK.resolve()) or not path.is_file():raise HTTPException(404,'预测不存在')
    if sha256(path)!=record['prediction_sha256']:raise HTTPException(409,'预测校验失败')
    return path,record


def predictions(id,offset=0,limit=20):
    if offset<0 or not 1<=limit<=200:raise HTTPException(422,'分页参数超出范围')
    path,record=prediction_file(id)
    return {'total':record['evaluation_rows'] if 'evaluation_rows' in record else 2011553,'offset':offset,'limit':limit,'rows':read_page(path,offset,limit)}
