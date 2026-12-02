"""Released CIC-v3 checkpoint CPU replay on qualified 20% seed42 validation rows."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import io
import time
import numpy as np
import pandas as pd
import torch
from .vendor.graphids_transformer import TransformerAutoencoder
from .nf_graphids_reference import RestrictedScaler
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_extension import binary_metrics, threshold_500
from .io import read_json, write_json, sha256
from .paths import RESEARCH

PLAN = RESEARCH / 'nf_cic2018_paper20_reference_plan.json'


def score_checkpoint(frame, scaler, checkpoint, transformer):
    # Input order is the saved upstream chronological role order; do not sort ties a second time.
    n = len(frame)
    hosts, codes = np.unique(np.concatenate([frame[c].astype(str).to_numpy() for c in IPS]), return_inverse=True)
    src, dst = codes[:n], codes[n:]
    names = list(scaler.feature_names_in_)
    x = np.clip(scaler.transform(frame[names]), -10, 10).astype(np.float32)
    with torch.inference_mode():
        sums = torch.zeros((len(hosts), len(names)), dtype=torch.float32)
        sums.index_add_(0, torch.from_numpy(dst), torch.from_numpy(x))
        count = torch.bincount(torch.from_numpy(dst), minlength=len(hosts)).clamp_min(1).float().reshape(-1, 1)
        state = checkpoint['model_state_dict']
        profile = torch.relu(torch.nn.functional.linear(sums / count, state['encoder.layers.0.fc_neigh.weight'], state['encoder.layers.0.fc_neigh.bias']))
        embedded = torch.nn.functional.linear(torch.cat([profile[src], profile[dst]], dim=1), state['encoder.layers.0.fc_edge.weight'], state['encoder.layers.0.fc_edge.bias'])
        permutation = torch.randperm(n, generator=torch.Generator().manual_seed(42))
        ordered = embedded[permutation]
        errors = []
        for start in range(0, n, 16384):
            write_json(RESEARCH / 'nf_cic2018_paper20_reference_progress.json', {'status': 'released_checkpoint_forward', 'completed_rows': start, 'total_rows': n, 'test_performance_evaluated': False})
            part = ordered[start:start+16384]
            windows = (len(part) + 511) // 512
            batch = torch.zeros((windows, 512, 64))
            mask = torch.zeros_like(batch, dtype=torch.bool)
            batch.reshape(-1, 64)[:len(part)] = part
            mask.reshape(-1, 64)[:len(part)] = True
            outputs = transformer(batch, mask)
            errors.append(((outputs - batch) ** 2).mean(-1).reshape(-1)[:len(part)].numpy())
    return frame.source_row.to_numpy()[permutation.numpy()], frame.Label.to_numpy()[permutation.numpy()], np.concatenate(errors)


def run():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = RESEARCH / 'sources/graphids_cic2018_weights'
    scaler_path = folder / 'scaler_NF-CSE-CIC-IDS2018-v3.pkl'
    checkpoint_path = folder / 'GraphIDS_NF-CSE-CIC-IDS2018-v3.ckpt'
    scaler = RestrictedScaler(io.BytesIO(scaler_path.read_bytes())).load()
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    state = checkpoint['model_state_dict']
    transformer = TransformerAutoencoder(64, 32, 4, 1, .2, 512, 'None', .15)
    transformer.load_state_dict({k[len('transformer.'):]: v for k, v in state.items() if k.startswith('transformer.')}, strict=True)
    transformer.eval()
    upstream = RESEARCH / 'sources/graphids_pinned'
    source_ast = ast.parse((upstream / 'models/GraphIDS.py').read_text('utf-8'))
    local_ast = ast.parse((Path(__file__).parent / 'vendor/graphids_transformer.py').read_text('utf-8'))
    for name in ['TransformerAutoencoder', 'SinusoidalPositionalEncoding', 'LearnablePositionalEncoding']:
        a = next(n for n in source_ast.body if isinstance(n, ast.ClassDef) and n.name == name)
        b = next(n for n in local_ast.body if isinstance(n, ast.ClassDef) and n.name == name)
        assert ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)
    manifest = read_json(PROCESSED / 'manifest.json')
    match = next(c for c in manifest['released_scaler_comparisons'] if c['seed'] == 42)
    assert match['all_numeric_arrays_equal'] and match['feature_names_equal']
    sampler = RESEARCH / 'sources/graphids_current_20261102/dgl_2_3_item_sampler.py'
    plan = {'benchmark': NAME, 'partition_seed': 42, 'sampler_seed': 42, 'sampler_epoch': 0, 'evaluation': 'validation',
            'input_order': 'Exact saved upstream chronological role order; no second sort for timestamp ties.',
            'checkpoint_sha256': sha256(checkpoint_path), 'scaler_sha256': sha256(scaler_path),
            'checkpoint_original_threshold': float(checkpoint['threshold']),
            'encoder': 'One-hop incoming copy_e/mean followed by released affine/ReLU and edge affine operators.',
            'evaluation_neighbors': 'Upstream main.py omits fanout for val/test loaders, whose default is-1; full-neighbor mean is the evaluation contract.',
            'sampler': 'DGL2.3ItemSampler epoch0 uses torch.Generator.manual_seed(seed+epoch) and torch.randperm; source archived separately.',
            'dgl_sampler_sha256': sha256(sampler), 'transformer_ast_unchanged': True,
            'windowing': '16384edge batches,512flow windows,64dim embedding,32dimTransformer,4heads,1layer; unchanged releasedTransformer class.',
            'settings': ['original_checkpoint_threshold', 'same_grid_validation_recalibration'],
            'comparison_scope': 'CPU algebraic checkpoint replay with exact split/scaler/source operator and sampler audit. Native DGL/CUDA arithmetic and library-version bitwise equality are not claimed.',
            'data_manifest_sha256': sha256(PROCESSED / 'manifest.json'), 'source_sha256': sha256(Path(__file__)),
            'test_performance_evaluated': False, 'sota_claim_allowed': False, 'declared_at': datetime.now(timezone.utc).isoformat()}
    if PLAN.exists():
        old = read_json(PLAN)
        assert all(old.get(k) == v for k, v in plan.items() if k != 'declared_at'), 'Checkpoint replay plan changed'
    else:
        write_json(PLAN, plan)
    result_path = RESEARCH / 'nf_cic2018_paper20_reference_validation.json'
    old = read_json(result_path)
    if old and old.get('status') == 'complete':
        assert old['plan_sha256'] == sha256(PLAN)
        for r in old['records']:
            assert sha256(r['prediction_path']) == r['prediction_sha256']
        return old
    ix = np.load(PROCESSED / 'split-42.npz')
    frame = read_rows(ix['validation'], ['Label', 'FLOW_START_MILLISECONDS'] + IPS + list(scaler.feature_names_in_))
    assert frame.FLOW_START_MILLISECONDS.is_monotonic_increasing
    started = time.perf_counter()
    source, truth, score = score_checkpoint(frame, scaler, checkpoint, transformer)
    seconds = time.perf_counter() - started
    assert len(source) == len(np.unique(source)) == len(frame) and set(source) == set(ix['validation'])
    recalibrated, _ = threshold_500(truth, score)
    records = []
    for name, threshold in [('original_checkpoint_threshold', float(checkpoint['threshold'])), ('same_grid_validation_recalibration', recalibrated)]:
        destination = BENCHMARK / 'reference' / name
        destination.mkdir(parents=True, exist_ok=True)
        predictions = destination / 'validation_predictions.parquet'
        pd.DataFrame({'source_row': source, 'truth': truth, 'anomaly_score': score, 'prediction': (score > threshold).astype(np.int8)}).to_parquet(predictions, index=False)
        record = {'id': 'graphids_reference-' + name + '-42', 'benchmark': NAME, 'model': 'released_graphids_checkpoint_cpu', 'seed': 42,
                  'status': 'complete', 'evaluation': 'validation', 'evaluation_rows': len(frame), 'setting': name,
                  'metrics': binary_metrics(truth, score, threshold), 'threshold': threshold,
                  'model_path': str(checkpoint_path), 'model_sha256': sha256(checkpoint_path), 'scaler_path': str(scaler_path), 'scaler_sha256': sha256(scaler_path),
                  'prediction_path': str(predictions), 'prediction_sha256': sha256(predictions), 'plan_sha256': sha256(PLAN),
                  'shared_forward_seconds': seconds, 'test_performance_evaluated': False, 'sota_claim_allowed': False}
        write_json(destination / 'run.json', record)
        records.append(record)
        print(name, record['metrics']['macro_f1'], record['metrics']['pr_auc_average_precision'], flush=True)
    result = {'status': 'complete', 'benchmark': NAME, 'plan_sha256': sha256(PLAN), 'records': records,
              'test_performance_evaluated': False, 'native_dgl_execution': False, 'finished_at': datetime.now(timezone.utc).isoformat()}
    write_json(result_path, result)
    write_json(RESEARCH / 'nf_cic2018_paper20_reference_progress.json', {'status': 'complete', 'test_performance_evaluated': False})
    return result


if __name__ == '__main__':
    from flowscope.nf_cic2018_paper20_reference import run
    run()
