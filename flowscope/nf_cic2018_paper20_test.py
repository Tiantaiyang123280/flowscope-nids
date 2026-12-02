"""Freeze exact trained candidates, then perform one registered CIC20 test cohort."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import io
import shutil
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
import psutil
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, IPS, SEEDS
from .nf_cic2018_paper20_validate import read_rows
from .nf_graphids_reference import RestrictedScaler
from .vendor.graphids_transformer import TransformerAutoencoder
from .nf_extension import binary_metrics
from .io import read_json, write_json, sha256
from .paths import ROOT, RESEARCH

COHORT = 'nf-cic2018-paper20-v1-20261103'
FREEZE = RESEARCH / 'freezes' / (COHORT + '.json')
OUTPUT = BENCHMARK / 'test' / COHORT
RESULT = RESEARCH / 'nf_cic2018_paper20_test_confirmation.json'


def progress(status, **extra):
    write_json(RESEARCH / 'nf_cic2018_paper20_test_progress.json', {'status': status, 'cohort': COHORT, **extra})
    print(status, extra, flush=True)


def freeze():
    if FREEZE.exists():
        return verify_freeze()
    manifest = read_json(PROCESSED / 'manifest.json')
    verification = RESEARCH / 'nf_cic2018_graph_models_validation.json'
    assert read_json(verification)['passed']
    assert read_json(verification)['data_manifest_sha256'] == sha256(PROCESSED / 'manifest.json')
    assert read_json(RESEARCH / 'nf_cic2018_paper20_models_validation.json')['passed']
    graph = read_json(RESEARCH / 'nf_cic2018_graph_moments_validation.json')
    fusion = read_json(RESEARCH / 'nf_cic2018_graph_fusion_validation.json')
    assert graph['eligible_for_test_freeze'] and fusion['eligible_for_test_freeze']
    assert graph['selected_representation'] == 'mean_flow' and fusion['selected_statistic_weight'] == .2
    assert not list((BENCHMARK / 'test').glob('*/**/run.json')), 'A CIC20 test already exists; do not declare a first cohort again'
    candidates = []
    for seed in SEEDS:
        for family, folder in [('fusion', f'graph_fusion/w0.2-{seed}'), ('graph', f'graph_moments/mean_flow-{seed}'),
                               ('statistics', f'runs/normal_service_density-{seed}')]:
            record = read_json(BENCHMARK / folder / 'run.json')
            assert record['status'] == 'complete' and record['evaluation'] == 'validation'
            assert sha256(record['model_path']) == record['model_sha256']
            assert sha256(record['prediction_path']) == record['prediction_sha256']
            candidates.append({'id': f'{COHORT}-{family}-{seed}', 'seed': seed, 'family': family,
                               'role': 'primary' if family == 'fusion' and seed != 24 else 'supplementary',
                               'source_run_id': record['id'], 'source_record_path': str(BENCHMARK / folder / 'run.json'),
                               'source_record_sha256': sha256(BENCHMARK / folder / 'run.json'),
                               'model_path': record['model_path'], 'model_sha256': record['model_sha256'],
                               'threshold': record['threshold'], 'threshold_scope': 'Frozen labeled validation500grid, strict score>threshold'})
    reference = read_json(RESEARCH / 'nf_cic2018_paper20_reference_validation.json')
    for record in reference['records']:
        candidates.append({'id': f'{COHORT}-reference-{record["setting"]}-42', 'seed': 42, 'family': 'reference',
                           'role': 'reference', 'setting': record['setting'], 'source_run_id': record['id'],
                           'model_path': record['model_path'], 'model_sha256': record['model_sha256'],
                           'scaler_path': record['scaler_path'], 'scaler_sha256': record['scaler_sha256'],
                           'threshold': record['threshold'], 'threshold_scope': 'Released checkpoint threshold' if record['setting'].startswith('original') else 'Frozen same500grid validation recalibration'})
    assert len(candidates) == 14
    snapshot = RESEARCH / 'code_snapshots' / COHORT
    source_hashes = {}
    sources = list((ROOT / 'flowscope').rglob('*.py')) + [ROOT / 'scripts/verify_nf_cic2018_graph_models.py',
               ROOT / 'scripts/verify_nf_cic2018_paper20_models.py', ROOT / 'scripts/verify_nf_cic2018_paper20.py']
    for source in sources:
        relative = source.relative_to(ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert sha256(target) == sha256(source), 'Never overwrite an existing snapshot'
        else:
            shutil.copy2(source, target)
        source_hashes[relative.as_posix()] = sha256(target)
    frozen = {'cohort_id': COHORT, 'benchmark': NAME, 'phase': 'first_registered_exact20_test_cohort',
              'primary': 'Fixed0.2statistics+0.8graph_mean_flow fusion, arithmetic mean of seeds42/2025/2026 Macro-F1.',
              'primary_seeds': [42, 2025, 2026], 'supplementary_default_seed': 24, 'candidates': candidates,
              'registered_test_metric_records': 14, 'unique_frozen_models': 13,
              'ablation': 'Matching seeds graph-only and statistics-only; seed24 supplementary; one released checkpoint with two frozen validation thresholds.',
              'selection': 'Completed30validation configurations:16fixed baselines,2reference threshold settings,5graph and7fusion recipes. No test-based fitting, calibration or replacement.',
              'prior_full_corpus_study': 'Full-CIC study had29validation configurations; no full-CIC test performance evaluated. The raw corpus was previously explored.',
              'corpus_reuse_exposure': {seed: {k: v for k, v in split.items() if k.startswith('new_test_')} for seed, split in manifest['splits'].items()},
              'fitting': 'Already saved benign-only models; no real attacks fit auxiliary classifier; validation labels select representations, fusion weights and threshold.',
              'graph_context': 'Each test role uses its own unlabeled complete graph; no cross-partition neighbor edges. No temporal-online claim.',
              'identity_scope': 'Primary fusion and statistics retain benign-training IP-pair lookup; graph-only ablation has no persistent host identity.',
              'reference_scope': 'Released seed42 checkpoint algebraic CPU operator replay, exact split/scaler and audited DGL epoch0 sampler. Native DGL/CUDA arithmetic equality is not asserted.',
              'public_reference': {'source': 'https://arxiv.org/html/2509.16625v6', 'main_macro_f1': .9447,
                                   'strongest_reviewed_appendix_macro_f1': .9546, 'main_ap': .8819,
                                   'higher_unresolved_claim': {'source': 'https://data.mendeley.com/datasets/cdwfv3mwxc/1', 'f1': .9813, 'ap': .9723, 'protocol_qualified': False}},
              'statistical_comparison': '2000paired fixed-prediction bootstrap replicates, seed2026; iid rows and directed-IP-pair clusters; no graph/context recomputation inside bootstrap.',
              'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'), 'graph_verification_sha256': sha256(verification),
              'fixed_verification_sha256': sha256(RESEARCH / 'nf_cic2018_paper20_models_validation.json'),
              'snapshot_path': str(snapshot), 'source_sha256': source_hashes,
              'created_at': datetime.now(timezone.utc).isoformat(), 'test_scores_read_before_freeze': False,
              'sota_claim_allowed': False}
    write_json(FREEZE, frozen)
    print('Frozen', FREEZE, sha256(FREEZE), flush=True)
    return frozen


def verify_freeze():
    frozen = read_json(FREEZE)
    assert frozen['data_manifest_sha256'] == sha256(PROCESSED / 'manifest.json')
    assert frozen['graph_verification_sha256'] == sha256(RESEARCH / 'nf_cic2018_graph_models_validation.json')
    for name, digest in frozen['source_sha256'].items():
        assert sha256(Path(frozen['snapshot_path']) / name) == digest
        assert sha256(ROOT / name) == digest, 'Use the immutable source snapshot for an older cohort'
    for candidate in frozen['candidates']:
        assert sha256(candidate['model_path']) == candidate['model_sha256']
        if 'scaler_path' in candidate:
            assert sha256(candidate['scaler_path']) == candidate['scaler_sha256']
        if 'source_record_path' in candidate:
            assert sha256(candidate['source_record_path']) == candidate['source_record_sha256']
    return frozen


def reference_scores(frame, candidate):
    scaler = RestrictedScaler(io.BytesIO(Path(candidate['scaler_path']).read_bytes())).load()
    checkpoint = torch.load(candidate['model_path'], map_location='cpu', weights_only=True)
    state = checkpoint['model_state_dict']
    transformer = TransformerAutoencoder(64, 32, 4, 1, .2, 512, 'None', .15)
    transformer.load_state_dict({k[len('transformer.'):]: v for k, v in state.items() if k.startswith('transformer.')}, strict=True)
    transformer.eval()
    n = len(frame)
    hosts, codes = np.unique(np.r_[frame[IPS[0]].astype(str), frame[IPS[1]].astype(str)], return_inverse=True)
    src, dst = codes[:n], codes[n:]
    x = np.clip(scaler.transform(frame[list(scaler.feature_names_in_)]), -10, 10).astype(np.float32)
    with torch.inference_mode():
        sums = torch.zeros((len(hosts), x.shape[1]), dtype=torch.float32)
        sums.index_add_(0, torch.from_numpy(dst), torch.from_numpy(x))
        count = torch.bincount(torch.from_numpy(dst), minlength=len(hosts)).clamp_min(1).float().reshape(-1, 1)
        profile = torch.relu(torch.nn.functional.linear(sums/count, state['encoder.layers.0.fc_neigh.weight'], state['encoder.layers.0.fc_neigh.bias']))
        embedded = torch.nn.functional.linear(torch.cat([profile[src], profile[dst]], dim=1), state['encoder.layers.0.fc_edge.weight'], state['encoder.layers.0.fc_edge.bias'])
        permutation = torch.randperm(n, generator=torch.Generator().manual_seed(42))
        ordered = embedded[permutation]
        errors = []
        for start in range(0, n, 16384):
            progress('released_checkpoint_test_forward', completed_rows=start, total_rows=n)
            part = ordered[start:start+16384]
            batch = torch.zeros(((len(part)+511)//512, 512, 64))
            mask = torch.zeros_like(batch, dtype=torch.bool)
            batch.reshape(-1, 64)[:len(part)] = part
            mask.reshape(-1, 64)[:len(part)] = True
            errors.append(((transformer(batch, mask)-batch)**2).mean(-1).reshape(-1)[:len(part)].numpy())
    restored = np.empty(n, dtype=np.float32)
    restored[permutation.numpy()] = np.concatenate(errors)
    return restored


def evaluate():
    pa.set_cpu_count(4)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    frozen = verify_freeze()
    if RESULT.exists():
        old = read_json(RESULT)
        assert old['freeze_sha256'] == sha256(FREEZE)
        for record in old['runs']:
            assert sha256(record['prediction_path']) == record['prediction_sha256']
        return old
    records = []
    manifest = read_json(PROCESSED / 'manifest.json')
    for seed in SEEDS:
        progress('reading_registered_test_graph', seed=seed)
        indices = np.load(PROCESSED / f'split-{seed}.npz')['test']
        frame = read_rows(indices, ['Label', 'Attack']+IPS+manifest['edge_numeric_features'])
        reference = None
        for candidate in [c for c in frozen['candidates'] if c['seed'] == seed]:
            folder = OUTPUT / candidate['id']
            folder.mkdir(parents=True, exist_ok=True)
            old = read_json(folder / 'run.json')
            if old and old['status'] == 'complete':
                assert old['freeze_sha256'] == sha256(FREEZE)
                assert sha256(old['prediction_path']) == old['prediction_sha256']
                records.append(old)
                continue
            progress('evaluating_frozen_candidate', id=candidate['id'], completed=len(records), registered=14)
            started_at = datetime.now(timezone.utc).isoformat()
            started = time.perf_counter()
            if candidate['family'] == 'reference':
                if reference is None:
                    reference = reference_scores(frame, candidate)
                scores = reference
            else:
                model = joblib.load(candidate['model_path'])
                assert model.threshold == candidate['threshold']
                scores = model.anomaly_score(frame)
            seconds = time.perf_counter()-started
            prediction = pd.DataFrame({'source_row': indices, 'truth': frame.Label, 'attack': frame.Attack.astype(str),
                                        'anomaly_score': scores, 'prediction': (scores > candidate['threshold']).astype(np.int8)})
            output = folder / 'test_predictions.parquet'
            prediction.to_parquet(output, index=False)
            per_attack = [{'attack': name, 'support': int((prediction.attack == name).sum()),
                           'detected_fraction': float(prediction.loc[prediction.attack == name, 'prediction'].mean())} for name in sorted(prediction.attack.unique())]
            record = {**candidate, 'benchmark': NAME, 'status': 'complete', 'evaluation': 'test', 'evaluation_rows': len(frame),
                      'metrics': binary_metrics(frame.Label, scores, candidate['threshold']), 'per_attack_detection': per_attack,
                      'prediction_path': str(output), 'prediction_sha256': sha256(output), 'inference_seconds': seconds,
                      'peak_worker_rss_mb': psutil.Process().memory_info().peak_wset / 1024**2,
                      'peak_memory_scope': 'Worker lifetime high-water mark including prior records in this cohort.',
                      'inference_scope': 'Includes saved model load and whole-graph inference; shared input read excluded. Two reference threshold records share one forward pass.',
                      'freeze_sha256': sha256(FREEZE), 'freeze_path': str(FREEZE), 'test_evaluation_round': 1,
                      'started_at': started_at, 'finished_at': datetime.now(timezone.utc).isoformat(), 'sota_claim_allowed': False}
            write_json(folder / 'run.json', record)
            records.append(record)
            print(record['id'], record['metrics']['macro_f1'], flush=True)
        del frame
    primary = [r['metrics']['macro_f1'] for r in records if r['role'] == 'primary']
    assert len(primary) == 3 and len(records) == 14
    result = {'status': 'complete', 'benchmark': NAME, 'cohort_id': COHORT, 'freeze_path': str(FREEZE),
              'freeze_sha256': sha256(FREEZE), 'runs': records, 'registered_metric_records': 14,
              'primary_mean_macro_f1': float(np.mean(primary)), 'primary_sample_std_macro_f1': float(np.std(primary, ddof=1)),
              'test_evaluation_rounds': 1, 'test_performance_evaluated': True, 'sota_claim_allowed': False,
              'finished_at': datetime.now(timezone.utc).isoformat()}
    write_json(RESULT, result)
    progress('complete', primary_mean_macro_f1=result['primary_mean_macro_f1'], evaluated_metric_records=14)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', 'evaluate'])
    args = parser.parse_args()
    freeze() if args.action == 'freeze' else evaluate()
