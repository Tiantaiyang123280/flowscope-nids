"""Prospective arithmetic/geometric fusion of two fixed training-OOF decoders."""
from pathlib import Path
from datetime import datetime,timezone
import shutil,time
import joblib
import numpy as np
import pandas as pd
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .modeling import VotingBundle,AdjustedBundle
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='weak_hierarchy_fusion_refinement';STUDY='unsw-weak-hierarchy-refinement-v1'
PLAN=RESEARCH/(NAME+'_plan.json');WEIGHTS=[.55,.6,.65]
ROLES=['validation','group_validation','order_validation'];KINDS=['arithmetic','geometric']


def now():return datetime.now(timezone.utc).isoformat()


def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for relative,digest in plan['source_sha256'].items():assert sha256(ROOT/relative)==digest
        return plan
    audit=read_json(RESEARCH/'weak_hierarchy_decoder_focus_validation.json');assert audit['passed'] and len(audit['checks'])==6
    sources={role:{method:f'weak_hierarchy_decode-v1-{role}-{method}-42' for method in ['ordinary_weak4','synthetic_prior_weak4']} for role in ROLES}
    refs={role:f'robust_hierarchy-v1-{role}-hierarchy-42' for role in ROLES}
    paths=[Path(__file__),ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py']
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}
    plan=dict(study=STUDY,roles=ROLES,kinds=KINDS,synthetic_prior_weights=WEIGHTS,seed=42,development_recipes=18,new_tree_fits=0,new_decoder_fits=0,
        source_ids=sources,reference_ids=refs,source_record_sha256={i:sha256(ARTIFACTS/'runs'/i/'run.json') for r in sources.values() for i in r.values()},
        reference_record_sha256={i:sha256(ARTIFACTS/'runs'/i/'run.json') for i in refs.values()},
        parent_audit_sha256=sha256(RESEARCH/'weak_hierarchy_decoder_focus_validation.json'),source_sha256=hashes,
        methods='Arithmeticprobabilitysoftvoteorweightedbias(geometricprobabilitypool).Weightwmeansexistingstressdecoder;1-wmeansexistingordinarydecoder.Nofittedparameters.',
        promotion='Originalgateunchanged:orderMacro-F1>=rawhierarchy+.003;random/group>=rawhierarchy-.005;weakmeanF1Analysis/Backdoor/DoS/Fuzzers>=rawhierarchy+.003onrandomandorder.Thenseparatethreeseedconfirmation.IfmultipleeligiblechoosehighestworsttrackMacro-F1,tieskind/weightlexicographic.Nodirecttest.',
        existing_failed_decoders_preserved=True,prior_official_test_metric_records=54,new_official_test_evaluations=0,
        budget='18fixedrecipes,0newmodels/optimizersfits,4CPUthreads,30minutes,22GiB;allsourcefitsandpriorattemptsretained.',sota_claim_allowed=False,declared_at=now())
    snapshot=RESEARCH/'code_snapshots/weak-hierarchy-refinement-v1-20261108'
    for relative,digest in hashes.items():
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copyfile(ROOT/relative,target)
    write_json(snapshot/'manifest.json',dict(source_sha256=hashes,saved_at=now()));write_json(PLAN,plan);return plan


def run():
    prevent_test_files();plan=seal();records=[]
    for role in ROLES:
        train,val,schema=load_development(role);truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        parents=[read_json(ARTIFACTS/'runs'/plan['source_ids'][role][m]/'run.json') for m in ['ordinary_weak4','synthetic_prior_weak4']]
        models=[joblib.load(r['model_path']) for r in parents];prob=[]
        for r in parents:
            for key in ['model','prediction']:assert sha256(r[key+'_path'])==r[key+'_sha256']
            frame=pd.read_parquet(r['prediction_path']);np.testing.assert_array_equal(frame.source_id,val.id);np.testing.assert_array_equal(frame.truth,truth)
            prob.append(frame[['p_'+c for c in CLASSES]].to_numpy())
        ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');refp=pd.read_parquet(ref['prediction_path'])[['p_'+c for c in CLASSES]].to_numpy()
        for kind in KINDS:
            for weight in WEIGHTS:
                identity=f'weak_hierarchy_refine-v1-{role}-{kind}-w{weight}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists(),'Existingattemptsnotrepeated.'
                meta=dict(study=STUDY,pointwise_input_contract=True,plan_sha256=sha256(PLAN),probability_semantics='Normalizeddecisionadjustedscores;notindependentlycalibrated')
                if kind=='arithmetic':
                    model=VotingBundle(models,schema['features'],weights=[1-weight,weight],metadata=meta,engineered=True);p=(1-weight)*prob[0]+weight*prob[1]
                else:
                    bias=(1-weight)*models[0].bias+weight*models[1].bias
                    model=AdjustedBundle(models[0].base,bias,schema['features'],metadata=meta,engineered=True)
                    p=refp*np.exp(bias);p/=p.sum(1,keepdims=True)
                start=time.perf_counter();cold=model.predict_proba(val[schema['features']]);seconds=time.perf_counter()-start
                np.testing.assert_allclose(cold,p,rtol=1e-10,atol=1e-12)
                path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3)
                out=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES):out['p_'+c]=p[:,i]
                pred=ARTIFACTS/'predictions'/(identity+'.parquet');out.to_parquet(pred,index=False)
                row=dict(id=identity,study=STUDY,model='hierarchy_decoder_fusion',status='complete',evaluation=role,seed=42,variant=kind,stress_weight=weight,
                    metrics=evaluate(truth,p,CLASSES),train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=55,
                    train_seconds=0,train_seconds_scope='Noadditionalfits;sourceOOF/headcostsintheparentrecords',inference_seconds=seconds,
                    model_path=str(path),model_sha256=sha256(path),prediction_path=str(pred),prediction_sha256=sha256(pred),source_run_ids=[r['id'] for r in parents],
                    plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,sota_status='not_verified',finished_at=now())
                write_json(dest,row);records.append(row)
                write_json(RESEARCH/(NAME+'_progress.json'),dict(status='recipe_complete',id=identity,completed_recipes=len(records),total_recipes=18,new_official_test_evaluations=0))
                print('complete',identity,row['metrics']['macro_f1'],flush=True)
    ranking=[];weak=lambda r:float(np.mean([c['f1'] for c in r['metrics']['per_class'] if c['class'] in ['Analysis','Backdoor','DoS','Fuzzers']]))
    for kind in KINDS:
        for weight in WEIGHTS:
            conditions=[];tracks=[]
            for role in ROLES:
                row=next(r for r in records if r['evaluation']==role and r['variant']==kind and r['stress_weight']==weight);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json')
                delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref)
                tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_mean_f1=weak(row),weak_delta_f1=wd))
                conditions.append(delta>=(.003 if role=='order_validation' else -.005))
                if role!='group_validation':conditions.append(wd>=.003)
            ranking.append(dict(kind=kind,stress_weight=weight,tracks=tracks,worst_track_macro_f1=min(t['macro_f1'] for t in tracks),eligible_for_separate_seed_confirmation=bool(all(conditions))))
    eligible=sorted([r for r in ranking if r['eligible_for_separate_seed_confirmation']],key=lambda r:(-r['worst_track_macro_f1'],r['kind'],r['stress_weight']))
    result=dict(status='complete',study=STUDY,development_recipes=18,new_tree_fits=0,new_decoder_fits=0,run_ids=[r['id'] for r in records],ranking=ranking,eligible_candidates=eligible,
        primary_confirmation_candidate=eligible[0] if eligible else None,freeze_eligible=False,new_official_test_evaluations=0,sota_claim_allowed=False,plan_sha256=sha256(PLAN))
    write_json(RESEARCH/(NAME+'_development.json'),result);write_json(RESEARCH/(NAME+'_progress.json'),dict(status='complete',completed_recipes=18,eligible=len(eligible),new_official_test_evaluations=0))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):run()
