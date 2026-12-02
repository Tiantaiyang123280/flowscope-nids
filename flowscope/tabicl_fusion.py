"""Train-prior corrections and fixed TabICL/reference mixtures, development only."""
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime,timezone
from functools import lru_cache
import time,joblib
import numpy as np,pandas as pd
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import load_development,CLASSES
from .metrics import evaluate
from .tabicl_study import inputs,predict_blocks

BENCH=ARTIFACTS/'benchmarks/unsw-tabicl-v2-development-v1'


@lru_cache(maxsize=1)
def native_model(path,digest):
    from tabicl import TabICLClassifier
    assert sha256(Path(path))==digest
    return TabICLClassifier.load(path,device='cpu')


@lru_cache(maxsize=1)
def reference_model(path,digest):
    from .modeling import load_bundle
    assert sha256(Path(path))==digest
    return load_bundle(path)


@dataclass
class TabICLPriorFusion:
    native_path:str
    native_sha256:str
    reference_path:str
    reference_sha256:str
    prior_multiplier:np.ndarray
    tabicl_weight:float
    raw_features:list
    categorical:list
    padding:pd.DataFrame
    classes:list
    engineered:bool=False
    def predict_proba(self,frame):
        x=inputs(frame,{'features':self.raw_features,'categorical':self.categorical});model=native_model(self.native_path,self.native_sha256)
        p=np.asarray(predict_blocks(model,x,self.padding),dtype=float)*self.prior_multiplier
        p/=p.sum(axis=1,keepdims=True)
        if self.tabicl_weight<1:p=(1-self.tabicl_weight)*reference_model(self.reference_path,self.reference_sha256).predict_proba(frame)+self.tabicl_weight*p
        return p


def develop():
    full=read_json(RESEARCH/'tabicl_development_validation.json');assert full['status']=='complete' and len(full['runs'])==2
    reference=read_json(ARTIFACTS/'runs/retrieval_fusion-42-5840236/run.json');powers=[0.,.25,.5,.75,1.];weights=[1.,.02,.05,.1,.2,.35,.5]
    plan={'phase':'post_first_official_test_development','contexts':[r['context_rows'] for r in full['runs']],'prior_powers':powers,'tabicl_weights':weights,'recipes':70,
          'prior_rule':'Training-only target distribution proportional to full development-training class frequency raised to power. Multiply native posterior by target prior / context prior. Context prior uses add0.5 smoothing; no validation/test class frequency used.',
          'fusion':'Fixed convex native/reference probability coefficients; no OOF claim, no learned stacking weights. Actual two parents and encoders already fitted on training only.',
          'reference_id':reference['id'],'reference_macro_f1':reference['metrics']['macro_f1'],'reference_model_sha256':reference['model_sha256'],'reference_prediction_sha256':reference['prediction_sha256'],
          'native_model_sha256':[r['model_sha256'] for r in full['runs']],'native_prediction_sha256':[r['prediction_sha256'] for r in full['runs']],
          'selection':'Full fixed35069-row validation Macro-F1; all70recipes retained. Need gain>=.002 over reference before strict group/order and seed confirmation. No main official test scoring.',
          'source_sha256':sha256(Path(__file__)),'native_inference_source_sha256':sha256(Path(__file__).with_name('tabicl_study.py')),
          'declared_at':datetime.now(timezone.utc).isoformat(),'official_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False}
    file=RESEARCH/'tabicl_fusion_plan.json'
    if not file.exists():write_json(file,plan)
    elif any(read_json(file).get(k)!=v for k,v in plan.items() if k!='declared_at'):raise ValueError('TabICL postprocessing plan changed')
    train,val,manifest=load_development();labelmap={c:i for i,c in enumerate(CLASSES)};y=train.attack_cat.map(labelmap).to_numpy(dtype=int);truth=val.attack_cat.map(labelmap).to_numpy(dtype=int)
    ref=pd.read_parquet(reference['prediction_path']);assert sha256(Path(reference['prediction_path']))==reference['prediction_sha256'];np.testing.assert_array_equal(ref.source_id,val.id);np.testing.assert_array_equal(ref.truth,truth)
    refp=ref[['p_'+c for c in CLASSES]].to_numpy(dtype=float);freq=np.bincount(y,minlength=10).astype(float);freq/=freq.sum();rows=[]
    for parent in full['runs']:
        assert sha256(Path(parent['model_path']))==parent['model_sha256'] and sha256(Path(parent['prediction_path']))==parent['prediction_sha256']
        native=pd.read_parquet(parent['prediction_path']);np.testing.assert_array_equal(native.source_row,val.index.to_numpy());np.testing.assert_array_equal(native.truth,truth)
        nativep=native[[f'proba_{i}' for i in range(10)]].to_numpy(dtype=float);source_rows=np.load(Path(parent['model_path']).with_name('context_training_source_rows.npy'))
        context_y=train.loc[source_rows].attack_cat.map(labelmap).to_numpy(dtype=int);prior=np.bincount(context_y,minlength=10).astype(float)+.5;prior/=prior.sum()
        padding=inputs(train.loc[source_rows[:1]],manifest).reset_index(drop=True)
        for power in powers:
            target=np.power(freq,power);target/=target.sum();multiplier=target/prior;corrected=nativep*multiplier;corrected/=corrected.sum(axis=1,keepdims=True)
            for weight in weights:
                id=f'tabicl_ctx{parent["context_rows"]}_prior{power}_weight{weight}-42';dest=BENCH/'postprocess'/id;dest.mkdir(parents=True,exist_ok=True);old=read_json(dest/'run.json')
                if old and old.get('status')=='complete' and old['plan_sha256']==sha256(file):rows.append(old);continue
                started=time.perf_counter();probability=corrected if weight==1 else (1-weight)*refp+weight*corrected;metrics=evaluate(truth,probability,CLASSES)
                bundle=TabICLPriorFusion(parent['model_path'],parent['model_sha256'],reference['model_path'],reference['model_sha256'],multiplier,weight,manifest['features'],manifest['categorical'],padding,CLASSES)
                model=dest/'model-recipe.joblib';joblib.dump(bundle,model,compress=3)
                prediction=dest/'validation_predictions.parquet';pd.DataFrame({'source_row':val.index.to_numpy(),'truth':truth,'prediction':probability.argmax(1),'confidence':probability.max(1),**{f'proba_{i}':probability[:,i] for i in range(10)}}).to_parquet(prediction,index=False)
                record={'id':id,'model':'TabICLv2 prior/fixed fusion','benchmark':'unsw-tabicl-v2-development-v1','status':'complete','seed':42,'evaluation':'validation','context_rows':parent['context_rows'],'prior_power':power,'tabicl_weight':weight,
                        'metrics':metrics,'model_path':str(model),'model_sha256':sha256(model),'model_contract':'Recipe refers to checksum-verified two parent packages; run in optional TabICL environment. Native checkpoint and all training encoders/caches are retained.',
                        'prediction_path':str(prediction),'prediction_sha256':sha256(prediction),'plan_sha256':sha256(file),'new_base_fits':0,'elapsed_seconds':time.perf_counter()-started,
                        'official_test_already_opened':True,'test_performance_evaluated':False,'sota_claim_allowed':False,'finished_at':datetime.now(timezone.utc).isoformat()}
                write_json(dest/'run.json',record);rows.append(record)
            print('Prior grid completed',parent['context_rows'],power,flush=True)
    ranking=sorted(rows,key=lambda r:r['metrics']['macro_f1'],reverse=True);best=ranking[0];model=joblib.load(best['model_path']);expected=pd.read_parquet(best['prediction_path']).iloc[:64]
    actual=model.predict_proba(val.iloc[:64]);saved=expected[[f'proba_{i}' for i in range(10)]].to_numpy(dtype=float)
    np.testing.assert_allclose(actual,saved,rtol=1e-5,atol=1e-7);np.testing.assert_array_equal(actual.argmax(1),expected.prediction)
    result={'status':'complete','recipes':len(rows),'best_development_id':best['id'],'best_macro_f1':best['metrics']['macro_f1'],'reference_macro_f1':reference['metrics']['macro_f1'],
            'margin':best['metrics']['macro_f1']-reference['metrics']['macro_f1'],'eligible_for_group_order_confirmation':best['metrics']['macro_f1']>=reference['metrics']['macro_f1']+.002,
            'best_actual_inference_max_difference':float(np.max(abs(actual-saved))),'best_actual_inference_class_predictions_equal':True,'runs':rows,'test_performance_evaluated':False,'sota_claim_allowed':False}
    write_json(RESEARCH/'tabicl_fusion_validation.json',result);print({k:v for k,v in result.items() if k!='runs'});return result


if __name__=='__main__':
    from flowscope.tabicl_fusion import develop
    develop()
