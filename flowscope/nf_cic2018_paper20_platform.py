"""Read-only views for the independently verified published-sampling study."""
import re
import time
import psutil
from fastapi import HTTPException
from .paths import DATA, ARTIFACTS, RESEARCH, resolve_record_path
from .io import read_json, sha256
from .nf_detection import read_page

NAME = 'nf-cic2018-v3-graphids20-v2'
PROCESSED = DATA / 'processed' / NAME
BENCHMARK = ARTIFACTS / 'benchmarks' / NAME


def records():
    result = []
    for folder in ['runs', 'reference', 'graph_moments', 'graph_fusion', 'rank_calibration', 'graph_scale', 'copula_fusion', 'conditional', 'context', 'dns_density', 'density_veto', 'isolation', 'isolation_density', 'probe_gating', 'probe_offsets', 'probe_offset_ablation', 'neural_contrast', 'denoising']:
        for path in (BENCHMARK / folder).glob('*/run.json'):
            record = read_json(path)
            if record.get('status') == 'complete':
                result.append(record)
    for path in (BENCHMARK / 'test').glob('*/*/run.json'):
        record = read_json(path)
        if record.get('status') == 'complete':
            result.append(record)
    return sorted(result, key=lambda r: (r.get('finished_at', ''), r['id']), reverse=True)


def study_liveness(name, module):
    guard = read_json(RESEARCH/(name+'_guard_progress.json'), {})
    try:
        controller = psutil.Process(guard['controller_pid'])
        live = controller.is_running() and abs(controller.create_time()-guard['controller_created_at']) < .01 and module in controller.cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError):
        live = False
    return {'controller_live': live, 'elapsed_seconds': time.time()-guard['controller_created_at'] if live else None}


def fixed_partition_repeat():
    path = RESEARCH/'nf_cic2018_fixed_partition_20261130_confirmation.json'
    proof = read_json(RESEARCH/'nf_cic2018_fixed_partition_20261130_independent_validation.json', {})
    if not (proof.get('passed') and path.is_file() and proof.get('result_sha256')==sha256(path)):
        return None
    measured = read_json(path)
    fields = ('partition_seed','test_rows','mean_macro_f1','sample_std_macro_f1',
              'matched_author_checkpoint_macro_f1','mean_gain','paired_ci95','new_test_evaluations')
    return {**{name:measured[name] for name in fields},
            'scores':[{'seed':row['seed'],'macro_f1':row['macro_f1']} for row in measured['scores']]}


def ordered_alert_studies():
    findings = []
    variants = ('ordered_alerts', 'normal_fingerprints', 'wilson_alerts', 'response_alerts',
                'shape_veto', 'endpoint_history', 'distinct_peers')
    for variant in variants:
        receipt = read_json(RESEARCH/f'nf_cic2018_{variant}_20261201_development.json', {})
        if not receipt.get('passed'):
            continue
        cases = receipt.get('first') or receipt.get('screen', {}).get('cases')
        if cases is None:
            cases = receipt['cohorts']['42']['cases']
        winner = receipt.get('selected') or max(cases, key=lambda case:case['gain']['macro'])
        findings.append({'id':variant, 'screened':len(cases), 'gain':winner['gain'],
                         'repeats':[{'seed':r['seed'], 'gain':r['gain']} for r in receipt['repeated']],
                         'eligible':receipt['eligible']})
    return findings


def ordered_alert_confirmation():
    path = RESEARCH / 'nf_cic2018_distinct_peers_20261201_confirmation.json'
    proof = read_json(RESEARCH / 'nf_cic2018_distinct_peers_20261201_independent_validation.json', {})
    if not (proof.get('passed') and path.is_file() and proof.get('result_sha256') == sha256(path)):
        return None
    result = read_json(path)
    fields = ('test_rows', 'infiltration_rows', 'benign_rows', 'mean_macro_f1', 'sample_std_macro_f1',
              'own_mean_gain', 'paired_own_ci95', 'author_macro_f1', 'paired_author_ci95', 'new_test_evaluations')
    scores = ('seed', 'macro_f1', 'original_macro_f1', 'infiltration_before', 'infiltration_after',
              'false_positive_before', 'false_positive_after')
    return ({key: result[key] for key in fields} |
            {'scores': [{key: row[key] for key in scores} for row in result['scores']]})


def ordered_alert_export(seed):
    if ordered_alert_confirmation() is None:
        raise HTTPException(404, '补充评估尚未核验')
    result = read_json(RESEARCH / 'nf_cic2018_distinct_peers_20261201_confirmation.json')
    selected = next((row for row in result['scores'] if row['seed'] == seed), None)
    if selected is None:
        raise HTTPException(404, '该训练种子无补充评估')
    path = resolve_record_path(selected['prediction_path'])
    if not path.is_file() or not path.resolve().is_relative_to(BENCHMARK.resolve()):
        raise HTTPException(404, '预测文件不存在')
    if sha256(path) != selected['prediction_sha256']:
        raise HTTPException(409, '预测校验失败')
    return path


def summary():
    manifest = read_json(PROCESSED / 'manifest.json', {})
    rows = records()
    fixed = read_json(RESEARCH / 'nf_cic2018_paper20_validation.json', {})
    references = [r for r in rows if r.get('setting') == 'original_checkpoint_threshold' and r.get('evaluation') == 'validation']
    tested = read_json(RESEARCH / 'nf_cic2018_paper20_test_confirmation.json', {})
    scale_live = study_liveness('nf_cic2018_graph_scale', 'flowscope.nf_cic2018_graph_scale')
    conditional_live = study_liveness('nf_cic2018_conditional', 'flowscope.nf_cic2018_conditional')
    context_live = study_liveness('nf_cic2018_context', 'flowscope.nf_cic2018_context')
    isolation_live = study_liveness('nf_cic2018_isolation', 'flowscope.nf_cic2018_isolation')
    return {'protocol': NAME, 'task': 'Benign / Attack 二分类', 'raw_rows': manifest.get('raw_corpus_rows'),
            'sampled_rows': manifest.get('splits', {}).get('42', {}).get('rows', {}).get('sampled'),
            'splits': manifest.get('splits', {}), 'fixed_transfer': fixed, 'runs': rows,
            'reference_seed42': references[0] if references else None,
            'partition_verified': read_json(RESEARCH / 'nf_cic2018_paper20_v2_partition_validation.json', {}).get('passed', False),
            'fixed_models_verified': read_json(RESEARCH / 'nf_cic2018_paper20_models_validation.json', {}).get('passed', False),
            'graph_progress': read_json(RESEARCH / 'nf_cic2018_graph_moments_progress.json', {}),
            'graph_confirmation': read_json(RESEARCH / 'nf_cic2018_graph_moments_validation.json', {}),
            'fusion_progress': read_json(RESEARCH / 'nf_cic2018_graph_fusion_progress.json', {}),
            'fusion_confirmation': read_json(RESEARCH / 'nf_cic2018_graph_fusion_validation.json', {}),
            'rank_confirmation': read_json(RESEARCH/'nf_cic2018_rank_calibration_validation.json', {}),
            'rank_models_verified': read_json(RESEARCH/'nf_cic2018_rank_models_validation.json', {}).get('passed', False),
            'scale_progress': read_json(RESEARCH/'nf_cic2018_graph_scale_progress.json', {}),
            'scale_confirmation': read_json(RESEARCH/'nf_cic2018_graph_scale_validation.json', {}),
            'scale_controller_live': scale_live['controller_live'],
            'scale_elapsed_seconds': scale_live['elapsed_seconds'],
            'scale_models_verified': read_json(RESEARCH/'nf_cic2018_scale_models_validation.json', {}).get('passed', False),
            'copula_confirmation': read_json(RESEARCH/'nf_cic2018_copula_fusion_validation.json', {}),
            'copula_models_verified': read_json(RESEARCH/'nf_cic2018_copula_models_validation.json', {}).get('passed', False),
            'conditional_progress': read_json(RESEARCH/'nf_cic2018_conditional_progress.json', {}),
            'conditional_confirmation': read_json(RESEARCH/'nf_cic2018_conditional_validation.json', {}),
            'conditional_models_verified': read_json(RESEARCH/'nf_cic2018_conditional_models_validation.json', {}).get('passed', False),
            'conditional_controller_live': conditional_live['controller_live'],
            'context_progress': read_json(RESEARCH/'nf_cic2018_context_progress.json', {}),
            'context_confirmation': read_json(RESEARCH/'nf_cic2018_context_validation.json', {}),
            'context_controller_live': context_live['controller_live'],
            'context_models_verified': read_json(RESEARCH/'nf_cic2018_context_models_validation.json', {}).get('passed', False),
            'dns_density_confirmation': read_json(RESEARCH/'nf_cic2018_dns_density_validation.json', {}),
            'dns_density_models_verified': read_json(RESEARCH/'nf_cic2018_dns_density_models_validation.json', {}).get('passed', False),
            'density_veto_confirmation': read_json(RESEARCH/'nf_cic2018_density_veto_validation.json', {}),
            'density_veto_models_verified': read_json(RESEARCH/'nf_cic2018_density_veto_models_validation.json', {}).get('passed', False),
            'isolation_progress': read_json(RESEARCH/'nf_cic2018_isolation_progress.json', {}),
            'isolation_confirmation': read_json(RESEARCH/'nf_cic2018_isolation_validation.json', {}),
            'isolation_controller_live': isolation_live['controller_live'],
            'isolation_models_verified': read_json(RESEARCH/'nf_cic2018_isolation_models_validation.json', {}).get('passed', False),
            'isolation_error_diagnosis': read_json(RESEARCH/'nf_cic2018_isolation_error_diagnosis.json', {}),
            'isolation_density_confirmation': read_json(RESEARCH/'nf_cic2018_isolation_density_validation.json', {}),
            'isolation_density_models_verified': read_json(RESEARCH/'nf_cic2018_isolation_density_models_validation.json', {}).get('passed', False),
            'probe_gating_confirmation': read_json(RESEARCH/'nf_cic2018_probe_gating_validation.json', {}),
            'probe_gating_models_verified': read_json(RESEARCH/'nf_cic2018_probe_gating_models_validation.json', {}).get('passed', False),
            'probe_offsets_confirmation': read_json(RESEARCH/'nf_cic2018_probe_offsets_validation.json', {}),
            'probe_offsets_models_verified': read_json(RESEARCH/'nf_cic2018_probe_offsets_models_validation.json', {}).get('passed', False),
            'probe_offset_ablation': read_json(RESEARCH/'nf_cic2018_probe_offset_ablation_validation.json', {}),
            'neural_contrast_confirmation': read_json(RESEARCH/'nf_cic2018_neural_contrast_validation.json', {}),
            'neural_contrast_models_verified': read_json(RESEARCH/'nf_cic2018_neural_contrast_models_validation.json', {}).get('passed', False),
            'denoising_confirmation': read_json(RESEARCH/'nf_cic2018_denoising_validation.json', {}),
            'denoising_models_verified': read_json(RESEARCH/'nf_cic2018_denoising_models_validation.json', {}).get('passed', False),
            'isolation_score_movement_diagnosis': read_json(RESEARCH/'nf_cic2018_isolation_score_movement_diagnosis.json', {}),
            'weak_class_diagnosis': read_json(RESEARCH/'nf_cic2018_weak_class_diagnosis.json', {}),
            'validation_records': sum(r['evaluation']=='validation' for r in rows),
            'test_metric_records': sum(r['evaluation']=='test' for r in rows),
            'graph_models_verified': read_json(RESEARCH / 'nf_cic2018_graph_models_validation.json', {}).get('passed', False),
            'test_confirmation': tested,
            'fixed_partition_repeat': fixed_partition_repeat(),
            'ordered_alert_studies': ordered_alert_studies(),
            'ordered_alert_confirmation': ordered_alert_confirmation(),
            'test_progress': read_json(RESEARCH / 'nf_cic2018_paper20_test_progress.json', {}),
            'test_performance_evaluated': bool(tested.get('test_performance_evaluated')), 'sota_claim_allowed': False,
            'source': 'https://arxiv.org/html/2509.16625v6#S4.SS2',
            'protocol_description': '按Attack抽样20%，再80/10/10分层划分；训练只保留正常流量。逐行核对原源码划分与训练缩放器。',
            'corpus_reuse': '本原始语料此前用于全量开发研究；新划分与旧开发行的重叠计数随种子披露。当前所有权重重新拟合。'}


def prediction_file(identity):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', identity):
        raise HTTPException(404, '实验不存在')
    record = next((r for r in records() if r['id'] == identity), None)
    if not record:
        raise HTTPException(404, '抽样协议实验不存在')
    path = resolve_record_path(record['prediction_path'])
    if not path.is_file() or not path.resolve().is_relative_to(BENCHMARK.resolve()):
        raise HTTPException(404, '预测文件不存在')
    if sha256(path) != record['prediction_sha256']:
        raise HTTPException(409, '预测校验失败')
    return path, record


def predictions(identity, offset=0, limit=20):
    if offset < 0 or not 1 <= limit <= 200:
        raise HTTPException(422, '分页参数超出范围')
    path, record = prediction_file(identity)
    return {'total': record['evaluation_rows'], 'offset': offset, 'limit': limit, 'rows': read_page(path, offset, limit)}
