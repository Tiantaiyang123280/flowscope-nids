"""Finite normal-only denoising reconstruction challenge for the weak CIC class."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import os, random, time
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import psutil
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from .nf_cic2018_paper20_prepare import NAME, PROCESSED, BENCHMARK, IPS
from .nf_cic2018_paper20_validate import read_rows
from .nf_cic2018_graph_moments import representation, graph_profiles
from .nf_cic2018_graph_challenge import endpoint_codes
from .nf_cic2018_neural_contrast import ContrastNeuralFusion
from .nf_cic2018_dns_density import component
from .nf_cic2018_rank_calibration import empirical_percentile
from .nf_extension import threshold_500, binary_metrics
from .paths import RESEARCH
from .io import read_json, write_json, sha256

PLAN = RESEARCH / 'nf_cic2018_denoising_plan.json'
STUDY = BENCHMARK / 'denoising'
KINDS = ['raw', 'mean_flow']
SCALES = ['raw', 'percentile']
WEIGHTS = [.025, .05, .1]
PARAMETERS = dict(hidden_width=128, raw_bottleneck=16, graph_bottleneck=32, masking_probability=.2,
                  gaussian_noise=.05, batch_size=1024, epochs=40, patience=6, learning_rate=.001,
                  weight_decay=.0001, fit_timeout_seconds=600, torch_threads=4, inference_batch_size=2048,
                  residual_variance_floor=.001)


def now(): return datetime.now(timezone.utc).isoformat()


def progress(status, **values):
    write_json(RESEARCH / 'nf_cic2018_denoising_progress.json', {'status': status, 'new_test_evaluations': 0, **values})
    print(status, values, flush=True)


def network(width, bottleneck):
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, bottleneck), nn.ReLU(),
                         nn.Linear(bottleneck, 128), nn.ReLU(), nn.Linear(128, width))


def reconstruction_errors(model, x):
    model.eval()
    output = np.empty_like(x, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(x), 2048):
            batch = x[start:start+2048]
            n = len(batch)
            if n < 2048: batch = np.concatenate([batch, np.repeat(batch[-1:], 2048-n, axis=0)])
            reconstruction = model(torch.from_numpy(batch)).numpy()[:n]
            output[start:start+n] = (x[start:start+n]-reconstruction)**2
    return output


@dataclass
class NormalDenoisingModel:
    state: dict
    bottleneck: int
    numeric_scaler: object
    normal_standardizer: object
    residual_variance: np.ndarray
    numeric_features: list
    representation: str
    threshold: float = 0.
    metadata: dict = field(default_factory=dict)
    requires_whole_graph: bool = True

    def __getstate__(self): return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}

    def scores(self, x):
        torch.set_num_threads(4)
        if not hasattr(self, '_cached_model'):
            self._cached_model = network(len(self.residual_variance), self.bottleneck)
            self._cached_model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in self.state.items()})
            self._cached_model.eval()
        x = np.clip(self.normal_standardizer.transform(x), -10, 10).astype(np.float32)
        error = reconstruction_errors(self._cached_model, x)
        return np.mean(error/self.residual_variance, axis=1).astype(np.float32)

    def anomaly_score(self, frame):
        x = np.clip(self.numeric_scaler.transform(frame[self.numeric_features]), -10, 10).astype(np.float32)
        if self.representation != 'raw':
            src, dst, nodes = endpoint_codes(frame)
            x = representation(graph_profiles(src, dst, x, nodes), src, dst, x, 'mean_flow')
        return self.scores(x)


class DenoisingFusion(ContrastNeuralFusion):
    pass


def train(seed, kind):
    folder = STUDY / f'aux-{kind}-{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder/'training.json', {})
    if old:
        assert old['status'] == 'complete' and old['plan_sha256'] == sha256(PLAN)
        assert sha256(old['model_path']) == old['model_sha256']
        return old
    status_path = folder/'training_status.json'
    if status_path.exists():
        raise RuntimeError('Preserve the existing incomplete/failed denoising fit; do not restart silently.')
    write_json(status_path, {'status':'running', 'pid':os.getpid(), 'started_at':now(), 'plan_sha256':sha256(PLAN)})
    try:
        bank_path = BENCHMARK/'graph_moments'/f'bank-{seed}'
        bank_receipt = read_json(bank_path/'bank.json')
        assert sha256(bank_path/'bank.npz') == bank_receipt['bank_sha256']
        bank = np.load(bank_path/'bank.npz')
        split = np.load(PROCESSED/f'split-{seed}.npz')
        ids = split['train_benign'][np.random.default_rng(seed).choice(len(split['train_benign']),50000,replace=False)]
        np.testing.assert_array_equal(ids, bank['training_sample_source_rows'])
        assert not np.intersect1d(ids, np.r_[split['validation'],split['test']]).size
        assert read_rows(ids,['Label']).Label.eq(0).all()
        positive = bank['sample_x'] if kind == 'raw' else representation(bank['training_profiles'],bank['training_src'],bank['training_dst'],bank['sample_x'],'mean_flow')
        inner = np.random.default_rng(seed+41000).permutation(50000)
        fit_positions, holdout_positions = inner[:40000], inner[40000:]
        standardizer = StandardScaler().fit(positive[fit_positions])
        x = np.clip(standardizer.transform(positive),-10,10).astype(np.float32)
        np.savez_compressed(folder/'training_sample.npz',source_row=ids,fit_position=fit_positions,holdout_position=holdout_positions)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        bottleneck = PARAMETERS['raw_bottleneck' if kind == 'raw' else 'graph_bottleneck']
        model = network(x.shape[1],bottleneck)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        inputs = torch.from_numpy(x[fit_positions])
        started = time.perf_counter();best=float('inf');best_epoch=0;state=None;history=[];exhausted=False
        for epoch in range(1,41):
            model.train();total=0.;batches=0
            for positions in torch.randperm(len(inputs)).split(1024):
                if time.perf_counter()-started>600: exhausted=True;break
                target=inputs[positions]
                damaged=target*(torch.rand_like(target)>=.2)+.05*torch.randn_like(target)
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.mse_loss(model(damaged),target)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                total+=float(loss.detach());batches+=1
            if exhausted:break
            holdout_loss=float(reconstruction_errors(model,x[holdout_positions]).mean())
            history.append({'epoch':epoch,'mean_batch_train_loss':total/batches,'normal_holdout_mse':holdout_loss,
                            'elapsed_seconds':time.perf_counter()-started})
            if holdout_loss<best-1e-5:
                best,best_epoch=holdout_loss,epoch
                state={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
            progress('denoising_epoch_complete',seed=seed,representation=kind,**history[-1])
            if epoch-best_epoch>=6:break
        if state is None:raise RuntimeError('No full denoising epoch completed within fixed budget')
        model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in state.items()})
        residual_variance=np.maximum(reconstruction_errors(model,x[holdout_positions]).mean(axis=0),.001).astype(np.float32)
        names=read_json(PROCESSED/'manifest.json')['edge_numeric_features']
        bundle=NormalDenoisingModel(state,bottleneck,joblib.load(PROCESSED/f'scaler-{seed}.joblib'),standardizer,residual_variance,names,kind)
        bundle.metadata={'seed':seed,'plan_sha256':sha256(PLAN),'real_attack_training_rows':0,'normal_sample_rows':50000,
                         'standardizer_fit_rows':40000,'normal_holdout_rows':10000,'input_feature_count':x.shape[1],
                         'normal_holdout_used_for_early_stopping_and_residual_scale':True}
        path=folder/'neural.joblib';joblib.dump(bundle,path,compress=3)
        record={'status':'complete','seed':seed,'representation':kind,'features':x.shape[1],'normal_sample_rows':50000,
                'fit_seconds':time.perf_counter()-started,'best_iteration':best_epoch,'history':history,'budget_exhausted':exhausted,
                'model_path':str(path),'model_sha256':sha256(path),'sample_sha256':sha256(folder/'training_sample.npz'),
                'bank_sha256':bank_receipt['bank_sha256'],'split_sha256':sha256(PROCESSED/f'split-{seed}.npz'),
                'plan_sha256':sha256(PLAN),'process_peak_working_set_gib':psutil.Process().memory_info().peak_wset/2**30,
                'finished_at':now(),'new_test_evaluations':0}
        write_json(folder/'training.json',record);write_json(status_path,{'status':'complete','finished_at':now()})
        return record
    except Exception as exc:
        write_json(status_path,{'status':'failed','error':str(exc),'finished_at':now(),'plan_sha256':sha256(PLAN)})
        raise


def evaluate(seed,kind):
    training=train(seed,kind);model=joblib.load(training['model_path']);names=model.numeric_features
    frame=read_rows(np.load(PROCESSED/f'split-{seed}.npz')['validation'],['Label','Attack']+IPS+names)
    bank=np.load(BENCHMARK/'graph_moments'/f'bank-{seed}'/'bank.npz')
    np.testing.assert_array_equal(bank['validation_source_rows'],frame.source_row)
    x=bank['validation_x'] if kind=='raw' else representation(bank['validation_profiles'],bank['validation_src'],bank['validation_dst'],bank['validation_x'],'mean_flow')
    auxiliary=model.scores(x);percentile=empirical_percentile(auxiliary)
    prior=read_json(BENCHMARK/'copula_fusion'/f'expanded-percentile-w0.2-{seed}'/'run.json')
    assert sha256(prior['model_path'])==prior['model_sha256'] and sha256(prior['prediction_path'])==prior['prediction_sha256']
    base=pd.read_parquet(prior['prediction_path']);np.testing.assert_array_equal(base.source_row,frame.source_row)
    rows=[]
    for scale,weight in [('standalone',1.)]+[(s,w) for s in SCALES for w in WEIGHTS]:
        folder=STUDY/f'{kind}-{scale}-w{weight}-{seed}';folder.mkdir(parents=True,exist_ok=True)
        old=read_json(folder/'run.json',{})
        if old:
            assert old['status']=='complete' and old['plan_sha256']==sha256(PLAN)
            assert sha256(old['model_path'])==old['model_sha256'] and sha256(old['prediction_path'])==old['prediction_sha256']
            rows.append(old);continue
        scores=auxiliary if scale=='standalone' else np.asarray((1-weight)*base.anomaly_score.to_numpy()+weight*(percentile if scale=='percentile' else auxiliary),dtype=np.float32)
        bundle=model if scale=='standalone' else DenoisingFusion(component(prior['model_path']),component(training['model_path']),scale,weight,names)
        bundle.threshold=threshold_500(frame.Label,scores)[0]
        bundle.metadata={**bundle.metadata,'seed':seed,'plan_sha256':sha256(PLAN),'evaluation':'validation'}
        path=folder/'model.joblib';joblib.dump(bundle,path,compress=3)
        predicted=(scores>bundle.threshold).astype(np.int8);output=folder/'validation_predictions.parquet'
        pd.DataFrame({'source_row':frame.source_row,'truth':frame.Label,'attack':frame.Attack.astype(str),
                      'anomaly_score':scores,'prediction':predicted}).to_parquet(output,index=False)
        components={} if scale=='standalone' else {'base':bundle.base_reference,'neural':bundle.neural_reference}
        write_json(folder/'components.json',{'components':components,'required_fields':IPS+names,'classes':['Benign','Attack']})
        record={'id':f'denoising-{kind}-{scale}-w{weight}-{seed}','benchmark':NAME,'model':'normal_denoising_reconstruction',
                'seed':seed,'representation':kind,'neural_scale':scale,'neural_weight':weight,'evaluation':'validation','status':'complete',
                'metrics':binary_metrics(frame.Label,scores,bundle.threshold),'threshold':bundle.threshold,'evaluation_rows':len(frame),
                'infiltration_detection_fraction':float(predicted[frame.Attack.astype(str).eq('Infilteration')].mean()),
                'model_path':str(path),'model_sha256':sha256(path),'prediction_path':str(output),'prediction_sha256':sha256(output),
                'training_source':training,'components':components,'plan_sha256':sha256(PLAN),'new_test_evaluations':0,
                'sota_claim_allowed':False,'finished_at':now()}
        write_json(folder/'run.json',record);rows.append(record)
        print(record['id'],record['metrics']['macro_f1'],record['infiltration_detection_fraction'],flush=True)
    np.testing.assert_allclose(joblib.load(training['model_path']).anomaly_score(frame[IPS+names]),auxiliary,atol=1e-6,rtol=1e-6)
    return rows


def run():
    pa.set_cpu_count(4)
    plan={'benchmark':NAME,'study':'post-first-test-normal-denoising-v1','screening_seed':42,'representations':KINDS,
          'parameters':PARAMETERS,'scales':SCALES,'weights':WEIGHTS,'screening_recipes':14,'maximum_new_fits':2,
          'hypothesis':'Normal-only nonlinear reconstruction can expose joint flow/endpoint violations missed by marginal density and permutation contrast models.',
          'normal_source':'Existing independently audited50kNormal sample from full train_benign graph bank; no real attack training.',
          'inner_split':'seed+41000 permutation;first40000fit,last10000normalholdout; savedsource IDs andpositions.',
          'preprocessing':'ExistingNormaltrainMinMaxandclip[-10,10],raw49orgraph245;StandardScalerfitonlyinner40000;thenclip[-10,10].',
          'training':'CPUAdamW,20%independentmaskingplusGaussian.05,MSEreconstructfullinput;max40epochs,patience6,improvement1e-5;earlystoponlynormalholdout.',
          'score':'Cleanquery reconstruction residuals dividedby normalholdout mean perfeature squared residual, floor.001, thenmeanfeatures. Querybatch2048, padlast.',
          'selection':'14fixedseed42recipes;screenpass onlyfusionMacro-F1>=copulabase+.00025 AND Infilterationrecall>=base+.03. SelectMacro-F1thenAP;register any confirmation separately after independent audit.',
          'threshold':'Exactly500float32min/max validationthresholds,firstmaximum binaryMacro-F1,strictgreater.',
          'method_source':'https://www.jmlr.org/papers/v11/vincent10a.html',
          'scope':'ProjectCPUdenoisingadaptation;notareproductionofGateNIDSorauthorstunedconfiguration;nonewofficialtestevaluation.',
          'source_sha256':sha256(Path(__file__)),'data_manifest_sha256':sha256(PROCESSED/'manifest.json'),
          'dependencies_sha256':{n:sha256(Path(__file__).with_name(n)) for n in ['nf_cic2018_graph_moments.py','nf_cic2018_neural_contrast.py','nf_cic2018_dns_density.py','nf_cic2018_rank_calibration.py','nf_extension.py']},
          'prior_test_rounds':1,'prior_test_metric_records':14,'new_test_evaluations':0,'sota_claim_allowed':False,
          'resource_budget':'4CPUthreads,22GiBprocess-tree,600sperfit,1hourcampaign,no boosting trials or paid resources.', 'declared_at':now()}
    if PLAN.exists():assert all(read_json(PLAN).get(k)==v for k,v in plan.items() if k!='declared_at')
    else:write_json(PLAN,plan)
    rows=[]
    for kind in KINDS:rows.extend(evaluate(42,kind))
    base=read_json(BENCHMARK/'copula_fusion/expanded-percentile-w0.2-42/run.json')
    eligible=[r for r in rows if r['neural_scale']!='standalone' and r['metrics']['macro_f1']>=base['metrics']['macro_f1']+.00025
              and r['infiltration_detection_fraction']>=base['infiltration_detection_fraction']+.03]
    best=max(rows,key=lambda r:(r['metrics']['macro_f1'],r['metrics']['pr_auc_average_precision']))
    result={'status':'screen_passed' if eligible else 'screen_rejected','validation_recipes':14,'new_scientific_model_fits':2,
            'run_ids':[r['id'] for r in rows],'best_id':best['id'],'best_macro_f1':best['metrics']['macro_f1'],
            'eligible_for_separately_registered_confirmation':bool(eligible),'eligible_run_ids':[r['id'] for r in eligible],
            'freeze_eligible':False,'plan_sha256':sha256(PLAN),'new_test_evaluations':0,'sota_claim_allowed':False}
    write_json(RESEARCH/'nf_cic2018_denoising_validation.json',result)
    progress(result['status'],**{k:v for k,v in result.items() if k!='status'})
    return result


if __name__=='__main__':
    from flowscope.nf_cic2018_denoising import run
    run()
