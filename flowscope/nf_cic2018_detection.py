"""Frozen CIC20 whole-file detection, branch decomposition and graph TreeSHAP."""
from pathlib import Path
import re
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fastapi import HTTPException
from threadpoolctl import threadpool_limits
from .nf_cic2018_paper20_prepare import BENCHMARK, PROCESSED, IPS
from .nf_cic2018_graph_challenge import endpoint_codes
from .nf_cic2018_graph_moments import graph_profiles, representation
from .nf_graph_detection import normalize
from .nf_detection import verified, _model, input_batches, truth_values, input_aliases, canonical_table, read_page, score_components
from .nf_extension import binary_metrics
from .paths import ROOT, DATA, RESEARCH, resolve_record_path
from .io import read_json, write_json, sha256
from . import storage

UPLOADS = DATA/'uploads/cic20'
OUTPUT = BENCHMARK/'user_predictions'
MAX_ROWS = 1000000


def detectors():
    confirmation = read_json(RESEARCH/'nf_cic2018_paper20_test_confirmation.json', {})
    receipt = read_json(RESEARCH/'nf_cic2018_paper20_test_validation.json', {})
    if not receipt.get('passed') or receipt.get('freeze_sha256') != confirmation.get('freeze_sha256'):
        return []
    names = read_json(PROCESSED/'manifest.json')['edge_numeric_features']
    return [{k: r[k] for k in ['id', 'seed', 'family', 'model_path', 'model_sha256', 'threshold', 'metrics', 'freeze_sha256', 'freeze_path']}
            | {'required_fields': IPS+names, 'requires_whole_graph': True, 'max_rows': MAX_ROWS,
               'score_semantics': '异常分数；融合为0.8图分支+0.2正常通信统计分支，分数不表示攻击概率。'}
            for r in confirmation.get('runs', []) if r['family'] in ['fusion', 'graph'] and r['seed'] in [42, 2025, 2026]]


def detector(identity):
    info = next((r for r in detectors() if r['id'] == identity), None)
    if not info:
        raise HTTPException(404, 'CIC20冻结模型不存在')
    path = resolve_record_path(info['model_path'])
    if not path.is_file() or not path.resolve().is_relative_to(BENCHMARK.resolve()):
        raise HTTPException(404, 'CIC20模型文件不存在')
    verified(path, info['model_sha256'])
    return {**info, 'model_path': str(path)}


def validate_header(path, info):
    reader = input_batches(path)
    try:
        first = next(reader, None)
    finally:
        if hasattr(reader, 'close'):
            reader.close()
    if first is None or first.empty:
        raise ValueError('文件没有数据记录')
    normalize(first.iloc[:2], info['required_fields'])
    truth_values(first.iloc[:2])


def full_development_payload(run_id, identity):
    import shutil
    info = detector(run_id)
    manifest = read_json(RESEARCH/'nf_cic2018_detection_fixture.json', {})
    source = resolve_record_path(manifest.get('full_development_path', 'missing.parquet'))
    if not source.is_file():
        raise HTTPException(404, '完整开发图示例尚未准备')
    verified(source, manifest['full_development_sha256'])
    folder = UPLOADS/identity
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/'source.parquet'
    shutil.copyfile(source, target)
    validate_header(target, info)
    return {'run_id': run_id, 'source_path': str(target), 'source_sha256': sha256(target),
            'original_filename': 'CIC2018完整开发验证图_无标签.parquet',
            'data_role': 'Previously used402311row development graph; demonstration only, no new test evaluation'}


def perform(identity, payload):
    storage.update_job(identity, 'running')
    try:
        storage.update_job(identity, 'complete', predict_file(identity, payload))
    except Exception as exc:
        write_json(OUTPUT/identity/'failure.json', {'id': identity, 'error': str(exc), 'payload': payload})
        storage.update_job(identity, 'failed', error=str(exc))


def predict_file(identity, payload):
    info = detector(payload['run_id'])
    source = Path(payload['source_path'])
    if not source.resolve().is_relative_to(UPLOADS.resolve()):
        raise ValueError('上传文件不在CIC20工作空间')
    verified(source, payload['source_sha256'])
    started = time.perf_counter()
    parts, count = [], 0
    for frame in input_batches(source):
        count += len(frame)
        if count > MAX_ROWS:
            raise ValueError('完整图检测最多100万条；每个上传文件共同定义一个图上下文')
        parts.append(frame)
        storage.update_job(identity, 'running', {'phase': 'reading_whole_graph', 'rows_read': count})
    if not count:
        raise ValueError('文件没有数据记录')
    raw = pd.concat(parts, ignore_index=True)
    normalized = normalize(raw, info['required_fields'])
    truth = truth_values(raw)
    model = _model(info['model_path'], info['model_sha256'])
    assert model.threshold == info['threshold']
    graph = model.graph if info['family'] == 'fusion' else model
    src, dst, nodes = endpoint_codes(normalized)
    x = np.clip(graph.scaler.transform(normalized[graph.numeric_features]), -10, 10).astype(np.float32)
    storage.update_job(identity, 'running', {'phase': 'aggregating_whole_graph', 'rows_read': count})
    profiles = graph_profiles(src, dst, x, nodes)
    gscore = np.empty(count, dtype=np.float32)
    with threadpool_limits(limits=4):
        for start in range(0, count, 50000):
            sl = slice(start, start+50000)
            values = representation(profiles, src[sl], dst[sl], x[sl], graph.representation)
            gscore[sl] = graph.estimator.predict_proba(values)[:, 1]
            storage.update_job(identity, 'running', {'phase': 'scoring_graph', 'rows_scored': min(start+50000, count), 'total_rows': count})
    weight = model.statistic_weight if info['family'] == 'fusion' else 0.
    if weight:
        stat, pair_count, service_count, novelty, surprise = score_components(model.statistic, normalized)
    else:
        stat = np.zeros(count, dtype=np.float32)
        pair_count = service_count = np.zeros(count, dtype=np.int64)
        novelty = surprise = np.zeros(count, dtype=np.float64)
    scores = np.asarray((1-weight)*gscore+weight*stat, dtype=np.float32)
    prediction = (scores>model.threshold).astype(np.int8)
    output = pd.DataFrame({'row_number': np.arange(1, count+1, dtype=np.int64), 'prediction': prediction,
                           'predicted_class': np.where(prediction == 1, 'Attack', 'Benign'), 'anomaly_score': scores,
                           'threshold': model.threshold, 'graph_score': gscore, 'statistics_score': stat,
                           'weighted_graph_score': (1-weight)*gscore.astype(float), 'weighted_statistics_score': weight*stat.astype(float),
                           'normal_pair_count': pair_count, 'normal_service_count': service_count,
                           'pair_novelty': novelty, 'service_surprisal': surprise, 'truth': truth})
    aliases = input_aliases(raw.columns, output.columns)
    combined = pd.concat([raw.rename(columns=aliases).reset_index(drop=True), output], axis=1)
    folder = OUTPUT/identity
    folder.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, values in [('input', raw), ('predictions', output), ('with_input', combined)]:
        path = folder/(name+'.parquet')
        temporary = path.with_suffix('.parquet.partial')
        pq.write_table(canonical_table(values), temporary, compression='zstd', row_group_size=50000)
        temporary.replace(path)
        artifacts[name] = {'path': str(path), 'sha256': sha256(path)}
    bank_path = folder/'graph_bank.npz'
    np.savez_compressed(bank_path, profiles=profiles[:, :2*len(graph.numeric_features)], src=src, dst=dst, x=x)
    artifacts['graph_bank'] = {'path': str(bank_path), 'sha256': sha256(bank_path)}
    known = ~pd.isna(truth)
    metrics = None
    if known.any():
        labels = np.asarray(truth[known], dtype=int)
        guesses = prediction[known]
        if len(np.unique(labels)) == 2:
            metrics = binary_metrics(labels, scores[known], model.threshold)
        else:
            from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
            precision, recall, f1, support = precision_recall_fscore_support(labels, guesses, labels=[0, 1], zero_division=0)
            metrics = {'macro_f1': float(f1.mean()), 'accuracy': float((labels==guesses).mean()),
                       'pr_auc_average_precision': None, 'roc_auc': None,
                       'false_positive_rate': float(guesses[labels==0].mean()) if (labels==0).any() else None,
                       'attack_recall': float(guesses[labels==1].mean()) if (labels==1).any() else None,
                       'confusion_matrix': confusion_matrix(labels, guesses, labels=[0, 1]).tolist(),
                       'per_class': [{'class': name, 'precision': float(precision[i]), 'recall': float(recall[i]),
                                      'f1': float(f1[i]), 'support': int(support[i])} for i, name in enumerate(['Benign', 'Attack'])],
                       'ranking_metric_scope': 'Only one labeled class is present; AP and ROC-AUC are omitted.'}
    result = {'id': identity, 'status': 'complete', 'run_id': info['id'], 'seed': info['seed'], 'family': info['family'],
              'model_sha256': info['model_sha256'], 'freeze_sha256': info['freeze_sha256'],
              'source_sha256': payload['source_sha256'], 'original_filename': payload['original_filename'],
              'artifacts': artifacts, 'input_column_aliases': aliases, 'rows': count, 'graph_nodes': nodes,
              'predicted_attack': int(prediction.sum()), 'predicted_benign': int(count-prediction.sum()),
              'labeled_rows': int(known.sum()), 'optional_uploaded_label_metrics': metrics,
              'threshold': model.threshold, 'statistics_weight': weight, 'graph_numeric_features': graph.numeric_features,
              'elapsed_seconds': time.perf_counter()-started, 'evaluation': 'user_upload_whole_graph',
              'requires_whole_graph': True, 'score_semantics': info['score_semantics'],
              'explanation_scope': '图分支使用245项派生特征TreeSHAP；通信统计分支另做精确算术分解。',
              'data_role': payload.get('data_role', 'User upload; not a benchmark test evaluation'), 'sota_claim_allowed': False}
    write_json(folder/'result.json', result)
    return result


def result(identity):
    if not re.fullmatch(r'cic20-predict-[a-f0-9]{12}', identity):
        raise HTTPException(404, 'CIC20检测记录不存在')
    value = read_json(OUTPUT/identity/'result.json')
    if not value or value.get('status') != 'complete':
        raise HTTPException(404, 'CIC20检测结果尚未完成')
    return value


def artifact(value, name):
    item = value['artifacts'][name]
    path = resolve_record_path(item['path'])
    if not path.is_file() or not path.resolve().is_relative_to((OUTPUT/value['id']).resolve()):
        raise HTTPException(404, 'CIC20检测产物不存在')
    verified(path, item['sha256'])
    return path


def page(identity, offset=0, limit=20):
    if offset < 0 or not 1 <= limit <= 200:
        raise HTTPException(422, '分页参数超出范围')
    value = result(identity)
    return {'metadata': value, 'total': value['rows'], 'rows': read_page(artifact(value, 'with_input'), offset, limit)}


def explain(identity, row_number):
    value = result(identity)
    if not 1 <= row_number <= value['rows']:
        raise HTTPException(422, '样本位置超出范围')
    info = detector(value['run_id'])
    model = _model(info['model_path'], info['model_sha256'])
    graph = model.graph if value['family'] == 'fusion' else model
    saved = read_page(artifact(value, 'predictions'), row_number-1, 1)[0]
    raw = read_page(artifact(value, 'input'), row_number-1, 1)[0]
    bank = np.load(artifact(value, 'graph_bank'))
    position = row_number-1
    features = np.r_[bank['profiles'][bank['src'][position]], bank['profiles'][bank['dst'][position]], bank['x'][position]].reshape(1, -1)
    names = [f'{endpoint}_{direction}_{name}' for endpoint in ['source', 'destination'] for direction in ['outgoing_mean', 'incoming_mean'] for name in graph.numeric_features]+[f'flow_{n}' for n in graph.numeric_features]
    import shap
    with threadpool_limits(limits=4):
        explainer = shap.TreeExplainer(graph.estimator)
        contribution = np.asarray(explainer.shap_values(features))[0, :, 1]
        base = float(np.asarray(explainer.expected_value)[1])
    weight = 1-value['statistics_weight']
    total = weight*(base+float(contribution.sum()))+float(saved['weighted_statistics_score'])
    residual = float(saved['anomaly_score'])-total
    if abs(residual) > 1e-6:
        raise HTTPException(409, '分支解释未通过预测加和核验')
    order = np.argsort(-np.abs(contribution), kind='stable')
    return {'row_number': row_number, 'input': raw, 'prediction': saved, 'graph_base_value': base,
            'weighted_graph_base': weight*base, 'weighted_statistics_score': saved['weighted_statistics_score'],
            'sum_residual': residual, 'features': [{'name': names[i], 'value': float(features[0, i]),
                                                   'graph_contribution': float(contribution[i]), 'weighted_contribution': float(weight*contribution[i])} for i in order],
            'method': 'Graph-branch exact TreeSHAP plus separate exact statistics branch; not full-fusion joint SHAP or raw-row causal attribution',
            'score_semantics': value['score_semantics'], 'graph_nodes': value['graph_nodes']}


def export(identity, format):
    value = result(identity)
    source = artifact(value, 'with_input')
    if format == 'parquet':
        return source
    if format != 'csv':
        raise HTTPException(422, '导出格式仅支持CSV或Parquet')
    output = source.with_suffix('.csv')
    temporary = output.with_suffix('.csv.partial')
    first = True
    for batch in pq.ParquetFile(source).iter_batches(batch_size=100000):
        batch.to_pandas(ignore_metadata=True).to_csv(temporary, index=False, mode='w' if first else 'a', header=first,
                                                   encoding='utf-8-sig' if first else 'utf-8')
        first = False
    temporary.replace(output)
    return output
