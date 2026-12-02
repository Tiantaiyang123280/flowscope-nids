"""Fixed-parameter feature experiment; development only after disclosed round2."""
from pathlib import Path
from datetime import datetime,timezone
import shutil,os
import joblib
import numpy as np
import pandas as pd
import psutil
from .paths import ROOT,ARTIFACTS,RESEARCH
from .io import read_json,write_json,sha256
from .data import load_development,CLASSES
from .modeling import HierarchicalBundle,make_estimator
from .ensembles import fixed_fold_fit
from .hierarchical import weighted_fit
from .robust_hierarchy_focus import stage_fit
from .tabm_embedding_focus import prevent_test_files
from .tcp_precision import build_precision_features,PrecisionBaseBundle
from .metrics import evaluate

NAME='tcp_precision_focus';STUDY='unsw-tcp-precision-focus-v1'
PLAN=RESEARCH/(NAME+'_plan.json');FOLDER=ARTIFACTS/'benchmarks'/STUDY
ROLES=['validation','group_validation','order_validation']


def now():return datetime.now(timezone.utc).isoformat()


def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw))
    print(status,kw,flush=True)


def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for path,digest in plan['source_sha256'].items():assert sha256(ROOT/path)==digest
        return plan
    parent=read_json(RESEARCH/'robust_hierarchy_focus_plan.json')
    assert read_json(RESEARCH/'robust_hierarchy_focus_validation.json')['passed']
    assert read_json(RESEARCH/'robust_hierarchy_final_official_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/tcp_precision.py',ROOT/'flowscope/tcp_precision_focus_runner.py',ROOT/'scripts/run_tcp_precision_guard.py',
        ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/ensembles.py',ROOT/'flowscope/hierarchical.py',ROOT/'flowscope/robust_hierarchy_focus.py',ROOT/'scripts/research_tree_guard.py']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    refs={role:{kind:f'robust_hierarchy-v1-{role}-{kind}-42' for kind in ['control','hierarchy']} for role in ROLES}
    plan=dict(study=STUDY,roles=ROLES,seed=42,development_recipes=6,new_tree_fit_attempts=9,
        base_template_id=parent['base_template_id'],base_template_sha256=sha256(ARTIFACTS/'runs'/parent['base_template_id']/'run.json'),
        base_rounds=77,gate_attack_params=parent['gate_attack_params'],weight_power=.5,mix=.5,source_sha256=hashes,
        reference_ids=refs,reference_record_sha256={identity:sha256(ARTIFACTS/'runs'/identity/'run.json') for r in refs.values() for identity in r.values()},
        representation='42raw+13existingengineered+8TCPsequencefeatures:eachunsigned32sequencehigh16,low16,low8;modulo65536signeddifference;low16equality.InvalidsequencevaluesyieldNaN;fittrainmedianonly.',
        hypothesis='Float32 quantizes uint32 TCP initial-sequence low bits. Preserve low/high integer components before conversion; verify on random/group/order development, without using test rows.',
        promotion='Onlyhierarchyeligible:randomMacro-F1>=matchingseed42hierarchy+.001;group>=matching-.002;order>=matching+.002;meanF1ofAnalysis/Backdoor/DoS/Fuzzers>=matching+.005onbothrandomandorder.Thenaseparate3seedconfirmation.Nodirecttestscoring.',
        prior_official_test_metric_records=54,exposure='Previous54testmetricsandaggregateerrorresultsalreadyseen;thisdevelopmentprocessblocksallofficialtestfiles.',
        budget='9fixedLightGBMfits,4CPUthreads,22GiBprocess-tree,1hour.0newboostinghyperparametersearchtrials;representationonly.',
        new_boosting_hyperparameter_trials=0,new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    snapshot=RESEARCH/'code_snapshots/tcp-precision-focus-v1-20261108'
    for relative,digest in hashes.items():
        dest=snapshot/relative;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/relative,dest)
    write_json(snapshot/'manifest.json',dict(source_sha256=hashes,saved_at=now()));write_json(PLAN,plan);return plan


def run():
    prevent_test_files();plan=seal();template=read_json(ARTIFACTS/'runs'/plan['base_template_id']/'run.json');records=[];precision=[]
    from . import robust_hierarchy_focus as parent
    original=parent.PLAN;parent.PLAN=PLAN
    try:
        for role in ROLES:
            train,val,schema=load_development(role);built=build_precision_features(train,schema['features']);assert len(built.columns)==63
            for name in ['stcpb','dtcpb']:
                x=train[name].to_numpy(dtype=float);lost=x.astype(np.float32).astype(float)!=x
                precision.append(dict(role=role,field=name,training_rows=len(train),rows_changed_by_float32=int(lost.sum()),fraction=float(lost.mean())))
            y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();attack=y!=0
            folder=FOLDER/role;folder.mkdir(parents=True,exist_ok=True)
            source={**template,'seed':42,'engineered':False,'best_iteration':77,'params':{**template['params'],'n_estimators':77,'n_jobs':4}}
            progress('fitting_precision_features',outer=role,completed_recipes=len(records))
            bare,b=stage_fit(folder,'base',lambda:fixed_fold_fit(source,built,y,list(built)))
            base=PrecisionBaseBundle(bare,schema['features'],metadata=dict(study=STUDY,pointwise_input_contract=True,plan_sha256=sha256(PLAN)))
            x=base.transform(train)
            gate,g=stage_fit(folder,'gate',lambda:weighted_fit(make_estimator('lightgbm',42,plan['gate_attack_params']),x,attack.astype(int),.5))
            head,h=stage_fit(folder,'attack',lambda:weighted_fit(make_estimator('lightgbm',42,plan['gate_attack_params']),x[attack],y[attack]-1,.5))
            hierarchy=HierarchicalBundle(base,gate,head,.5,schema['features'],engineered=True,metadata=dict(study=STUDY,pointwise_input_contract=True,plan_sha256=sha256(PLAN)))
            for kind,model,seconds in [('control',base,b['train_seconds']),('hierarchy',hierarchy,sum(v['train_seconds'] for v in [b,g,h]))]:
                identity=f'tcp_precision-v1-{role}-{kind}-42';target=ARTIFACTS/'runs'/identity/'run.json'
                assert not target.exists(),'No silent recipe replay in this one-shot study.'
                p=model.predict_proba(val[schema['features']]);path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3)
                np.testing.assert_allclose(joblib.load(path).predict_proba(val[schema['features']].iloc[:131].iloc[::-1]),p[:131][::-1],rtol=1e-10,atol=1e-12)
                frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
                pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame.to_parquet(pred,index=False)
                row=dict(id=identity,model='tcp_precision_hierarchy' if kind=='hierarchy' else 'tcp_precision_control',study=STUDY,status='complete',evaluation=role,seed=42,variant=kind,
                    metrics=evaluate(truth,p,CLASSES),train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=63,train_seconds=seconds,
                    model_path=str(path),model_sha256=sha256(path),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),
                    official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,sota_status='not_verified',finished_at=now())
                write_json(target,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    finally:parent.PLAN=original
    comparison=[];conditions=[]
    for role in ROLES:
        row=next(r for r in records if r['evaluation']==role and r['variant']=='hierarchy');ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]['hierarchy']/'run.json')
        weak=lambda r:float(np.mean([v['f1'] for v in r['metrics']['per_class'] if v['class'] in ['Analysis','Backdoor','DoS','Fuzzers']]))
        delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref)
        comparison.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],reference_macro_f1=ref['metrics']['macro_f1'],delta_macro_f1=delta,weak_mean_f1=weak(row),weak_delta_f1=wd))
        conditions.append(delta>=dict(validation=.001,group_validation=-.002,order_validation=.002)[role])
        if role!='group_validation':conditions.append(wd>=.005)
    result=dict(status='complete',study=STUDY,development_recipes=6,new_tree_fit_attempts=9,run_ids=[r['id'] for r in records],training_precision_diagnosis=precision,
        hierarchy_comparison=comparison,eligible_for_separate_seed_confirmation=bool(all(conditions)),freeze_eligible=False,new_official_test_evaluations=0,sota_claim_allowed=False,plan_sha256=sha256(PLAN))
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',**{k:v for k,v in result.items() if k not in ['status','new_official_test_evaluations']})
