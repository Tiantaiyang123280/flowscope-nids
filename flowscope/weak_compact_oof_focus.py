"""Cross-fitted six-feature weak expert followed by train-only four-class decisions."""
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil
import joblib,numpy as np,pandas as pd,psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .metrics import evaluate
from .compact_feature_focus import representation
from .weak_compact_expert_focus import WeakCompactExpertBundle,COLUMNS,WEAK,ROLES
from .weak_hierarchy_decoder_focus import fit_decoder
from .modeling import AdjustedBundle
from .tabm_embedding_focus import prevent_test_files

NAME='weak_compact_oof_focus';STUDY='unsw-weak-compact-oof-v1';PLAN=RESEARCH/(NAME+'_plan.json');FOLDER=ARTIFACTS/'benchmarks'/STUDY
VARIANTS=['reordered_control','ordinary','stress','geometric065']
def now():return datetime.now(timezone.utc).isoformat()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for path,digest in plan['source_sha256'].items():assert sha256(ROOT/path)==digest
        return plan
    assert read_json(RESEARCH/'weak_compact_expert_focus_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/weak_compact_oof_runner.py',ROOT/'scripts/run_weak_compact_oof_guard.py',ROOT/'scripts/verify_weak_compact_oof_focus.py',ROOT/'flowscope/weak_compact_expert_focus.py',ROOT/'flowscope/compact_feature_focus.py',ROOT/'flowscope/weak_hierarchy_decoder_focus.py',ROOT/'scripts/verify_weak_hierarchy_decoder_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'scripts/research_tree_guard.py']
    refs={r:f'weak_hierarchy_refine-v1-{r}-geometric-w0.65-42' for r in ROLES};experts={r:f'weak_compact-v1-{r}-random_forest-m0.25-42' for r in ROLES};inputs={}
    for role in ROLES:
        for identity in [refs[role],experts[role]]:
            p=ARTIFACTS/'runs'/identity/'run.json';r=read_json(p);inputs[str(p)]=sha256(p);inputs[r['model_path']]=sha256(r['model_path'])
        folder=ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role
        for p in [folder/'oof.npz']+[folder/f'fold{f}/indices.npz' for f in range(3)]:inputs[str(p)]=sha256(p)
    parent=read_json(RESEARCH/'weak_compact_expert_focus_plan.json')
    plan=dict(study=STUDY,roles=ROLES,seed=42,reference_ids=refs,expert_ids=experts,forest_params=parent['forest_params'],expert_columns=COLUMNS,weak_indices=WEAK,mix=.25,decision_stress_weight=.65,variants=VARIANTS,development_recipes=12,new_fold_forest_fits=9,new_decoder_fits=6,new_full_outer_forest_fits=0,
        hypothesis='OriginalcompactexpertimprovesorderbutrandomweakF1gaininsufficient. Strongerweightsfailedgate. Fitweakdecisionsafterconditionalredistributionusingfold-isolatedexpertprobabilities;separateoldbiased-before-expertandreorderedcontrol.',
        training='ReuseauditedhierarchythreefoldindicesandrawOOF. EachnewRFfitsonlyfourweakclassesinsidefoldfit;6featuremedianandweightsfitonthatsubset. Predictallheldclasses. Noheldroworfoldgroupinpreprocessingorforestfit. CombinewithrawhierarchyOOFthenfitordinary/stressweak4biasesusingexistingunchangeddecoder.',
        inference='Fullouterrawhierarchy -> reusedfullweak6featureRF(.25mass-preservingmix) -> 4classbias. Geometric.65isfixedweightedbiasmean. NoID,label,sequenceorcontextinput.',
        promotion='Sameprospectivegateagainstweak-onlygeometric.65:orderMacro>=+.003;random/group>=-.005;weak4meanF1>=+.003onrandomANDorder.Then separate3seedconfirmation;nobudgetresetorautomaticofficialscoring.',
        budget='9fixed300treeRFfits,6biasfits,12metricrecords;4threads,22GiB,1hour;0boostingtrials.',source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,prior_official_metric_records=58,exposure='Postround3and54compactdevelopmentrecipes;earlierfailedgatesretained. Officialtestfilesblocked.',new_official_test_evaluations=0,sota_claim_allowed=False,declared_at=now())
    snap=RESEARCH/'code_snapshots/weak-compact-oof-v1-20261108'
    for relative,digest in plan['source_sha256'].items():
        dest=snap/relative;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/relative,dest)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def run():
    prevent_test_files();plan=seal();records=[]
    for path,digest in plan['input_sha256'].items():assert sha256(path)==digest
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();parent=ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role;folder=FOLDER/role;folder.mkdir(parents=True,exist_ok=True)
        with np.load(parent/'oof.npz') as saved:np.testing.assert_array_equal(saved['source_id'],train.id);np.testing.assert_array_equal(saved['truth'],y);raw_oof=saved['probabilities'].copy();assign=saved['fold'].copy()
        conditional=np.zeros((len(train),4));seconds=0.
        for fold in range(3):
            with np.load(parent/f'fold{fold}/indices.npz') as split:fit=split['fit'];hold=split['hold'];np.testing.assert_array_equal(split['training_source_id'],train.id)
            selected=fit[np.isin(y[fit],WEAK)];assert not np.intersect1d(selected,hold).size;place=folder/f'fold{fold}';place.mkdir(parents=True,exist_ok=True);marker=place/'fit.json';assert not marker.exists(),'Do not silently retry existing fold fits.'
            imputer=SimpleImputer(strategy='median',keep_empty_features=True);x=imputer.fit_transform(representation(train.iloc[selected],COLUMNS));target=y[selected];counts=np.bincount(target,minlength=10);weights=(len(target)/(4*counts[target]))**.5;weights/=weights.mean()
            info=dict(status='running',plan_sha256=sha256(PLAN),started_at=now(),fit_source_id=train.id.to_numpy()[selected].tolist(),held_source_id=train.id.to_numpy()[hold].tolist(),input_sha256=__import__('hashlib').sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),target_sha256=__import__('hashlib').sha256(target.tobytes()).hexdigest(),weight_sha256=__import__('hashlib').sha256(weights.tobytes()).hexdigest())
            write_json(marker,info);progress('training_compact_oof',outer=role,fold=fold+1,fit_rows=len(target),completed_recipes=len(records));start=time.perf_counter();forest=RandomForestClassifier(**plan['forest_params']).fit(x,target,sample_weight=weights);elapsed=time.perf_counter()-start;seconds+=elapsed
            weights_path=place/'forest.joblib';joblib.dump(dict(estimator=forest,imputer=imputer),weights_path,compress=3);q=forest.predict_proba(imputer.transform(representation(train.iloc[hold],COLUMNS)));conditional[hold]=q
            np.savez_compressed(place/'held.npz',source_id=train.id.to_numpy()[hold],truth=y[hold],probabilities=q)
            write_json(marker,{**info,'status':'complete','finished_at':now(),'fit_seconds':elapsed,'model_sha256':sha256(weights_path)})
        np.savez_compressed(folder/'conditional_oof.npz',source_id=train.id.to_numpy(),truth=y,fold=assign,probabilities=conditional)
        combined=raw_oof.copy();old=raw_oof[:,WEAK].copy();combined[:,WEAK]=.75*old+.25*old.sum(1,keepdims=True)*conditional
        reference=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');ref=joblib.load(reference['model_path']);expert_record=read_json(ARTIFACTS/'runs'/plan['expert_ids'][role]/'run.json');expert=joblib.load(expert_record['model_path']);core=WeakCompactExpertBundle(ref.base,expert.expert,expert.imputer,.25,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN)))
        biases={'reordered_control':ref.bias.copy()}
        for name,stress in [('ordinary',False),('stress',True)]:
            marker=folder/(name+'_decoder.json');assert not marker.exists();write_json(marker,dict(status='running',plan_sha256=sha256(PLAN),started_at=now()));start=time.perf_counter();bias,detail=fit_decoder(y,combined,stress);fit_seconds=time.perf_counter()-start
            write_json(marker,dict(status='complete',plan_sha256=sha256(PLAN),bias=bias.tolist(),detail=detail,fit_seconds=fit_seconds,conditional_oof_sha256=sha256(folder/'conditional_oof.npz')));biases[name]=bias
        biases['geometric065']=.35*biases['ordinary']+.65*biases['stress']
        for variant in VARIANTS:
            identity=f'weak_compact_oof-v1-{role}-{variant}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();model=AdjustedBundle(core,biases[variant],schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),bias_fit_scope='outer_training_combined_oof_only',pointwise_input_contract=True),engineered=True);p=model.predict_proba(val[schema['features']]);path=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,path,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
            for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
            frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='weak_compact_oof_decision',status='complete',evaluation=role,seed=42,variant=variant,metrics=evaluate(truth,p,CLASSES),train_rows=len(train),evaluation_rows=len(val),raw_feature_count=42,feature_count=6,bias=biases[variant].tolist(),train_seconds=seconds,model_path=str(path),model_sha256=sha256(path),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    ranking=[];weak=lambda r:float(np.mean([r['metrics']['per_class'][i]['f1'] for i in WEAK]))
    for variant in VARIANTS:
        tracks=[];conditions=[]
        for role in ROLES:
            row=next(r for r in records if r['evaluation']==role and r['variant']==variant);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref);conditions.append(delta>=(.003 if role=='order_validation' else -.005))
            if role!='group_validation':conditions.append(wd>=.003)
            tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
        ranking.append(dict(variant=variant,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    result=dict(status='complete',study=STUDY,development_recipes=12,new_fold_forest_fits=9,new_decoder_fits=6,run_ids=[r['id'] for r in records],ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False)
    write_json(RESEARCH/(NAME+'_development.json'),result);progress('complete',completed_recipes=len(records))
