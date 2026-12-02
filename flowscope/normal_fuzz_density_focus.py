"""Cross-fitted generative Normal/Fuzzers specialists on packet-profile features."""
from dataclasses import dataclass,field
from pathlib import Path
from datetime import datetime,timezone
import os,time,shutil,hashlib
import joblib,numpy as np,pandas as pd,psutil
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler,StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
from .paths import ROOT,RESEARCH,ARTIFACTS
from .io import read_json,write_json,sha256
from .data import CLASSES,load_development
from .metrics import evaluate
from .tabm_embedding_focus import prevent_test_files

NAME='normal_fuzz_density_focus';STUDY='unsw-normal-fuzz-density-v1';PLAN=RESEARCH/(NAME+'_plan.json');ROLES=['validation','group_validation','order_validation'];PAIR=[0,5];WEAK=[1,2,3,5]
COLUMNS=['dur','spkts','dpkts','sbytes','dbytes','rate','sload','dload','sloss','dloss','sinpkt','dinpkt','sjit','djit','smean','dmean','trans_depth','response_body_len']
def now():return datetime.now(timezone.utc).isoformat()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def progress(status,**kw):
    write_json(RESEARCH/(NAME+'_progress.json'),dict(status=status,pid=os.getpid(),process_created_at=psutil.Process().create_time(),updated_at=now(),new_official_test_evaluations=0,**kw));print(status,kw,flush=True)
def raw_values(frame):return frame[COLUMNS].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).clip(lower=0).to_numpy(float)
def transform(frame,imputer,scaler):return np.clip(scaler.transform(np.log1p(imputer.transform(raw_values(frame)))),-12,12)
def likelihood(x,models):return np.column_stack([m.score_samples(x) for m in models])

@dataclass
class DensityPairBundle:
    base:object
    imputer:object
    scaler:object
    densities:list
    calibration_scaler:object
    calibrator:object
    mix:float
    raw_features:list
    classes:list=field(default_factory=lambda:CLASSES.copy())
    metadata:dict=field(default_factory=dict)
    engineered:bool=True
    def predict_proba(self,frame):
        p=self.base.predict_proba(frame[self.raw_features]).copy()
        if not len(frame):return p
        x=transform(frame,self.imputer,self.scaler);score=likelihood(x,self.densities);q=self.calibrator.predict_proba(self.calibration_scaler.transform(score));old=p[:,PAIR].copy();p[:,PAIR]=(1-self.mix)*old+self.mix*old.sum(1,keepdims=True)*q;return p

def seal():
    if PLAN.exists():
        plan=read_json(PLAN)
        for r,d in plan['source_sha256'].items():assert sha256(ROOT/r)==d
        return plan
    assert read_json(RESEARCH/'flow_consistency_focus_validation.json')['passed']
    paths=[Path(__file__),ROOT/'flowscope/normal_fuzz_density_runner.py',ROOT/'scripts/run_normal_fuzz_density_guard.py',ROOT/'scripts/verify_normal_fuzz_density_focus.py',ROOT/'flowscope/modeling.py',ROOT/'flowscope/data.py',ROOT/'flowscope/metrics.py',ROOT/'scripts/research_tree_guard.py'];refs={r:f'weak_hierarchy_refine-v1-{r}-geometric-w0.65-42' for r in ROLES};inputs={}
    for role,identity in refs.items():
        p=ARTIFACTS/'runs'/identity/'run.json';row=read_json(p)
        files=[p,Path(row['model_path']),Path(row['prediction_path'])]+[ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role/f'fold{fold}/indices.npz' for fold in range(3)]
        for f in files:inputs[str(f)]=sha256(f)
    for name in ['weak_signature_error_diagnosis.json','flow_consistency_focus_validation.json']:inputs[str(RESEARCH/name)]=sha256(RESEARCH/name)
    plan=dict(study=STUDY,roles=ROLES,seed=42,reference_ids=refs,pair_indices=PAIR,columns=COLUMNS,mixes=[.25,.5,1.],development_recipes=9,new_gmm_fits=24,new_calibration_fits=3,
        density_params=dict(n_components=8,covariance_type='diag',tol=.001,reg_covar=.05,max_iter=100,n_init=1,init_params='kmeans',random_state=42),
        calibration_params=dict(C=1.,max_iter=1000,solver='lbfgs',random_state=42),
        hypothesis='Priorforestspecialistsand15physicalrelationsdidnotimproveorderedweakF1. Testacomplementarygenerativepacket-profilemodelonlyforNormal/Fuzzers,whichaccountsfor401orderedFuzzersfalseNegatives. ExcludeTTL,TCPinitialnumbers,contextcountsandcategoricals.',
        preprocessing='Eachfold/fullouterfitonlyNormal/Fuzzersinsideitsallowedtrainingindices:nonnegative18numericvalues,medianimputation,log1p,RobustScaler25/75,clip+-12. Fitone8componentdiagonalGMMperclass. AllGMMiterations/convergenceandattemptsrecorded;neverretryorrelabelnonconvergence.',
        fitting='Reusetheindependentlyaudited3innerfoldindices;SGKFwith42featuregroupsforthegroupoutertrack. GMMsofeachfoldonlyfitthefoldtrainingNormal/Fuzzers. ScoreonlyheldNormal/Fuzzers;fit2scoreStandardScalerandbinaryLRusingalltrainingOOFscoreswithsqrtinversefrequencyweights. Refit2fullouterGMMs;calibratorneverfitsfullin-samplescores.',
        inference='Pointwise42rawcontract;conditionalNormal/Fuzzersprobabilityredistributiononly;theircombinedmassandallother8rawclassprobabilitiesunchanged.',
        promotion='Unchanged:orderMacro>=reference+.003;random/group>=reference-.005;weak4meanF1>=reference+.003onrandomANDorder;all24GMMsconverged.Then separate3seedconfirmation;noautomaticofficialscoring.',
        budget='24fixedGMMfits+3fixedLRfits,9developmentrecords;4threads,22GiB,1hour;nonewboostingtrials. Noincreasediterationsorretrybudget.',prior_verified_development_recipes=711,prior_official_metric_records=58,exposure='Postround3and102newdevelopmentrecipes;earlierfailedgatespreserved.',
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths},input_sha256=inputs,declared_at=now(),new_official_test_evaluations=0,sota_claim_allowed=False)
    snap=RESEARCH/'code_snapshots/normal-fuzz-density-v1-20261108'
    for r,d in plan['source_sha256'].items():
        dest=snap/r;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists();shutil.copyfile(ROOT/r,dest)
    write_json(snap/'manifest.json',dict(source_sha256=plan['source_sha256'],saved_at=now()));write_json(PLAN,plan);return plan

def fit_density(folder,train,indices,y,plan,role,stage):
    folder.mkdir(parents=True,exist_ok=True);marker=folder/'fit.json';assert not marker.exists(),'Never silently retry existing density fits.';subset=train.iloc[indices];target=(y[indices]==5).astype(int);imputer=SimpleImputer(strategy='median',keep_empty_features=True);logged=np.log1p(imputer.fit_transform(raw_values(subset)));scaler=RobustScaler(quantile_range=(25,75));x=np.clip(scaler.fit_transform(logged),-12,12);info=dict(status='running',source_id=subset.id.to_numpy().tolist(),target_sha256=digest(target),input_sha256=digest(x),plan_sha256=sha256(PLAN),started_at=now());write_json(marker,info);models=[];details=[]
    for c in range(2):
        attempt=folder/f'class{c}_attempt.json';assert not attempt.exists();write_json(attempt,dict(status='running',source_id=subset.id.to_numpy()[target==c].tolist(),input_sha256=digest(x[target==c]),plan_sha256=sha256(PLAN)));progress('training_class_density',outer=role,stage=stage,binary_class=c,rows=int((target==c).sum()));start=time.perf_counter();model=GaussianMixture(**plan['density_params']).fit(x[target==c]);details.append(dict(binary_class=c,seconds=time.perf_counter()-start,iterations=model.n_iter_,converged=bool(model.converged_)));models.append(model);write_json(attempt,dict(status='complete',source_id=subset.id.to_numpy()[target==c].tolist(),input_sha256=digest(x[target==c]),plan_sha256=sha256(PLAN),**details[-1]))
    saved=dict(imputer=imputer,scaler=scaler,densities=models);weights=folder/'density.joblib';joblib.dump(saved,weights,compress=3);write_json(marker,{**info,'status':'complete','details':details,'model_sha256':sha256(weights),'finished_at':now()});return saved,details

def run():
    prevent_test_files();plan=seal();records=[];all_details=[]
    for f,d in plan['input_sha256'].items():assert sha256(f)==d
    for role in ROLES:
        train,val,schema=load_development(role);y=train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();truth=val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy();pair=np.flatnonzero(np.isin(y,PAIR));binary=(y[pair]==5).astype(int);scores=np.zeros((len(train),2));fold_assignment=np.full(len(train),-1,dtype=int);folder=ARTIFACTS/'benchmarks'/STUDY/role;seconds=0.
        for fold in range(3):
            with np.load(ARTIFACTS/'benchmarks/unsw-hierarchy-oof-focus-v1'/role/f'fold{fold}/indices.npz') as split:np.testing.assert_array_equal(split['training_source_id'],train.id);fit=split['fit'];held=split['hold']
            fit=fit[np.isin(y[fit],PAIR)];held=held[np.isin(y[held],PAIR)];saved,details=fit_density(folder/f'fold{fold}',train,fit,y,plan,role,f'fold{fold}');all_details.extend(details);seconds+=sum(d['seconds'] for d in details);scores[held]=likelihood(transform(train.iloc[held],saved['imputer'],saved['scaler']),saved['densities']);fold_assignment[held]=fold
        assert np.all(fold_assignment[pair]>=0);np.savez_compressed(folder/'oof.npz',source_id=train.id.to_numpy()[pair],indices=pair,truth=binary,fold=fold_assignment[pair],log_likelihood=scores[pair]);scaler=StandardScaler();z=scaler.fit_transform(scores[pair]);counts=np.bincount(binary,minlength=2);weight=(len(binary)/(2*counts[binary]))**.5;weight/=weight.mean();marker=folder/'calibration_fit.json';assert not marker.exists();info=dict(status='running',plan_sha256=sha256(PLAN),source_id=train.id.to_numpy()[pair].tolist(),input_sha256=digest(z),target_sha256=digest(binary),weight_sha256=digest(weight),fit_scope='training_held_fold_likelihoods_only');write_json(marker,info);start=time.perf_counter();calibrator=LogisticRegression(**plan['calibration_params']).fit(z,binary,sample_weight=weight);seconds+=time.perf_counter()-start;write_json(marker,{**info,'status':'complete','iterations':calibrator.n_iter_.tolist()});joblib.dump(dict(scaler=scaler,calibrator=calibrator),folder/'calibration.joblib',compress=3)
        full,details=fit_density(folder/'full',train,pair,y,plan,role,'full');all_details.extend(details);seconds+=sum(d['seconds'] for d in details);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');base=joblib.load(ref['model_path'])
        for mix in plan['mixes']:
            identity=f'normal_fuzz_density-v1-{role}-m{mix}-42';dest=ARTIFACTS/'runs'/identity/'run.json';assert not dest.exists();model=DensityPairBundle(base,full['imputer'],full['scaler'],full['densities'],scaler,calibrator,mix,schema['features'],metadata=dict(study=STUDY,plan_sha256=sha256(PLAN),pointwise_input_contract=True,calibration_scope='training_OOF_likelihoods_only'));p=model.predict_proba(val[schema['features']]);weights=ARTIFACTS/'models'/(identity+'.joblib');joblib.dump(model,weights,compress=3);pred=ARTIFACTS/'predictions'/(identity+'.parquet');frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
            for i,c in enumerate(CLASSES):frame['p_'+c]=p[:,i]
            frame.to_parquet(pred,index=False);row=dict(id=identity,study=STUDY,model='normal_fuzz_generative_pair',status='complete',evaluation=role,seed=42,mix=mix,train_rows=len(train),pair_train_rows=len(pair),evaluation_rows=len(val),raw_feature_count=42,feature_count=18,metrics=evaluate(truth,p,CLASSES),train_seconds=seconds,model_path=str(weights),model_sha256=sha256(weights),prediction_path=str(pred),prediction_sha256=sha256(pred),plan_sha256=sha256(PLAN),official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now());write_json(dest,row);records.append(row);progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
    ranking=[];converged=all(d['converged'] for d in all_details);weak=lambda r:float(np.mean([r['metrics']['per_class'][i]['f1'] for i in WEAK]))
    for mix in plan['mixes']:
        conditions=[converged];tracks=[]
        for role in ROLES:
            row=next(r for r in records if r['evaluation']==role and r['mix']==mix);ref=read_json(ARTIFACTS/'runs'/plan['reference_ids'][role]/'run.json');delta=row['metrics']['macro_f1']-ref['metrics']['macro_f1'];wd=weak(row)-weak(ref);conditions.append(delta>=(.003 if role=='order_validation' else -.005))
            if role!='group_validation':conditions.append(wd>=.003)
            tracks.append(dict(role=role,macro_f1=row['metrics']['macro_f1'],delta_macro_f1=delta,weak_delta_f1=wd))
        ranking.append(dict(mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=9,new_gmm_fits=24,new_calibration_fits=3,all_gmms_converged=converged,density_fit_details=all_details,ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],run_ids=[r['id'] for r in records],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False));progress('complete',completed_recipes=len(records))
