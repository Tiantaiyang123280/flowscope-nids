"""Finite, forward-only class-transition filtering in the ordered-file protocol."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import hashlib, os, shutil, time
import joblib
import numpy as np
import pandas as pd
import psutil
from .paths import ROOT, RESEARCH, ARTIFACTS
from .io import read_json, write_json, sha256
from .data import CLASSES, load_development
from .modeling import load_bundle
from .metrics import evaluate
from .sequence_hybrid_focus import BANKS
from .sequence_raw_fusion_focus import TEACHERS
from .tabm_embedding_focus import prevent_test_files

NAME = 'sequence_markov_focus'
STUDY = 'sequence-unsw-markov-v1'
PLAN = RESEARCH / (NAME + '_plan.json')
ROLES = ['validation', 'group_validation', 'order_validation']
WINDOW = 16

def now(): return datetime.now(timezone.utc).isoformat()
def digest(array): return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
def progress(status, **kw):
    write_json(RESEARCH / (NAME + '_progress.json'), dict(status=status, pid=os.getpid(), process_created_at=psutil.Process().create_time(), updated_at=now(), new_official_test_evaluations=0, **kw))
    print(status, kw, flush=True)

def estimate_transition(truth, source_id, assignment):
    """Count labels only inside each original source-bank held-fold stream."""
    truth = np.asarray(truth, dtype=int)
    counts = np.zeros((10, 10), dtype=np.int64)
    for fold in range(3):
        rows = np.flatnonzero(assignment == fold)
        rows = rows[np.argsort(np.asarray(source_id)[rows], kind='stable')]
        y = truth[rows]
        np.add.at(counts, (y[:-1], y[1:]), 1)
    prior = (np.bincount(truth, minlength=10) + 1.) / (len(truth) + 10.)
    # Ten prior-weighted pseudo-observations per origin state, fixed in advance.
    transition = counts.astype(float) + 10. * prior[None, :]
    transition /= transition.sum(1, keepdims=True)
    return prior, transition, counts

def mean_observations(logp):
    p = np.exp(np.asarray(logp, dtype=np.float64).reshape(-1, 3, 10))
    p /= p.sum(2, keepdims=True)
    return p.mean(1)

def causal_filter(observation, prior, transition, strength, window=WINDOW):
    """Reset a forward filter for every target; it sees at most 16 past rows."""
    observation = np.asarray(observation, dtype=float)
    if not len(observation): return np.empty((0, 10))
    if strength == 0: return observation.copy()
    likelihood = np.clip(observation, 1e-8, 1) / prior[None, :]
    matrix = strength * transition + (1. - strength) * prior[None, :]
    state = np.broadcast_to(prior, observation.shape).copy()
    # Vectorise over target windows, never over the direction of time.
    for lag in range(window, -1, -1):
        if lag >= len(state): continue
        current = state[lag:] @ matrix
        current *= likelihood[:len(state)-lag]
        current /= current.sum(1, keepdims=True)
        state[lag:] = current
    return state

@dataclass
class MarkovContextBundle:
    prior: object
    transition: object
    strength: float
    mix: float
    source_paths: list
    source_sha256: list
    teacher: object
    raw_features: list
    classes: list = field(default_factory=lambda: CLASSES.copy())
    metadata: dict = field(default_factory=dict)
    engineered: bool = True
    def __getstate__(self): return {k:v for k,v in self.__dict__.items() if not k.startswith('_cached')}
    def predict_proba(self, frame):
        if not len(frame): return np.empty((0, 10))
        if not hasattr(self, '_cached_sources'):
            for path, value in zip(self.source_paths, self.source_sha256): assert sha256(path) == value
            self._cached_sources = [load_bundle(path) for path in self.source_paths]
        current = frame[self.raw_features]
        p = np.stack([source.predict_proba(current) for source in self._cached_sources], axis=1)
        # Match the audited source-bank precision before filtering.
        logp = np.log(np.clip(p, 1e-8, 1)).reshape(len(frame), 30).astype(np.float32)
        filtered = causal_filter(mean_observations(logp), self.prior, self.transition, self.strength)
        return filtered if self.mix == 1 else self.mix*filtered + (1-self.mix)*self.teacher.predict_proba(current)

def seal():
    if PLAN.exists():
        plan = read_json(PLAN)
        for path, value in plan['source_sha256'].items(): assert sha256(ROOT/path) == value
        return plan
    assert read_json(RESEARCH/'sequence_joint_focus_validation.json')['passed']
    assert read_json(RESEARCH/'sequence_markov_preflight_20261125.json')['passed']
    paths = [Path(__file__), ROOT/'flowscope/sequence_markov_runner.py', ROOT/'scripts/run_sequence_markov_guard.py', ROOT/'scripts/verify_sequence_markov_focus.py', ROOT/'scripts/preflight_sequence_markov_20261125.py', ROOT/'flowscope/sequence_hybrid_focus.py', ROOT/'flowscope/sequence_raw_fusion_focus.py', ROOT/'flowscope/sequence_context.py', ROOT/'flowscope/sequence_confirmation.py', ROOT/'flowscope/modeling.py', ROOT/'flowscope/data.py', ROOT/'flowscope/metrics.py', ROOT/'scripts/research_tree_guard.py']
    inputs = {}; sources = {}
    for role, identity in TEACHERS.items():
        record = ARTIFACTS/'runs'/identity/'run.json'; row = read_json(record); teacher = joblib.load(row['model_path'])
        sources[role] = dict(paths=teacher.source_paths, sha256=teacher.source_sha256)
        for path in [record, Path(row['model_path']), Path(row['prediction_path']), ARTIFACTS/'benchmarks'/BANKS[role], *[Path(p) for p in teacher.source_paths]]: inputs[str(path)] = sha256(path)
    for name in ['sequence_causal_focus_validation.json', 'sequence_confirmation_validation.json', 'sequence_joint_focus_validation.json', 'sequence_markov_preflight_20261125.json']:
        path = RESEARCH/name; inputs[str(path)] = sha256(path)
    plan = dict(study=STUDY, roles=ROLES, teacher_ids=TEACHERS, source_models=sources, input_banks=BANKS, seed=42, strengths=[0., .5, 1.], mixes=[.5, 1.], window=WINDOW, transition_pseudocount_mass=10., new_supervised_transition_estimates=3, new_source_fits=0, development_recipes=18,
        hypothesis='Analysis/Backdoorconflictingidenticalflowsmaybedistinguishedbyprecedingclasspersistence. Fixedprobabilityaveragesandrawhistorymissorderedshift. Testforward-onlytransitionfiltering,withzero-transitionmatchedcontrol.',
        fitting='Onlyouter-traininglabelsestimatetransitions. For eachoriginalauditedsourceOOFheldfold,sortbyfilepositionandcountadjacentlabelpairswithinthefold;neverlinkfoldends. Laplaceprior=(labelcount+1)/(n+10). T=(counts+10*prior)/(rowcount+10). Sourceweightsareloaded,notfit.',
        filtering='Arithmeticmeanofthreeauditedfloat32logscorebanks,renormalisepersource. Emissionlikelihood=clip(meanposterior,1e-8,1)/trainingprior. T_strength=strength*T+(1-strength)*prior. Everytargetresetstotrainingprior,thenprocessesatmost16precedingobservationsandcurrentobservationforward,normalisingeachstep. NoViterbi/backwardsmoothing/validationlabels. Strength0returnsownposteriorsexactly.',
        comparison='Separatelyorderedfileprotocol;fileorderisnotverifiedcapturetime. Validationstreamsareindependentoftrainingstreams. SourceIDsorderrecordsonlyandarenotmodelinputs. Threealreadyreuseddevelopmentsplits;officialtestremainclosed.',
        promotion='Onefixednonzerostrength/mixmustbeatmatchedstrength0controlby.003onrandomANDorder;random>=.703812092334834;order>=.6551897872131603;group>=matchedcontrol-.005;weak4random>=teacher-.005andorder>=teacher+.02. Then separate3seedconfirmation;noautomaticofficialtestscoring.',
        budget='3deterministictransitioncounts,18developmentmetrics,3fixedpermutationdiagnostics;0newboostingfits/tuningtrials. CPU4threads,12GiB,1hour;allpriorbudgetsunchanged.',
        method_source='https://hmmlearn.readthedocs.io/en/stable/tutorial.html', method_note='Forwardfilteringrecursiononly;ourownfinite-windowdiscriminativeemissions,notanauthorbenchmarkimplementation.',
        source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in paths}, input_sha256=inputs, declared_at=now(), prior_official_metric_records=58, new_official_test_evaluations=0, sota_claim_allowed=False)
    snapshot = RESEARCH/'code_snapshots/sequence-markov-v1-20261125'
    for path, value in plan['source_sha256'].items():
        target = snapshot/path; target.parent.mkdir(parents=True, exist_ok=True); assert not target.exists(); shutil.copyfile(ROOT/path, target)
    write_json(snapshot/'manifest.json', dict(source_sha256=plan['source_sha256'], saved_at=now())); write_json(PLAN, plan)
    return plan

def run():
    prevent_test_files(); plan = seal(); records=[]; diagnostics=[]
    for path, value in plan['input_sha256'].items(): assert sha256(path) == value
    for role in ROLES:
        train, val, schema = load_development(role); truth = val.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy(); y = train.attack_cat.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
        with np.load(ARTIFACTS/'benchmarks'/BANKS[role]) as bank:
            np.testing.assert_array_equal(bank['training_source_id'], train.id); np.testing.assert_array_equal(bank['validation_source_id'], val.id)
            np.testing.assert_array_equal(bank['training_truth'], y); np.testing.assert_array_equal(bank['validation_truth'], truth)
            assignment=bank['fold_assignment']; observations=mean_observations(bank['validation_log_probabilities'])
        prior, transition, counts = estimate_transition(y, train.id.to_numpy(), assignment)
        folder=ARTIFACTS/'benchmarks'/STUDY/role; folder.mkdir(parents=True,exist_ok=True); matrix_path=folder/'training_transition.npz'; np.savez_compressed(matrix_path,prior=prior,transition=transition,counts=counts,training_source_id=train.id.to_numpy(),fold_assignment=assignment)
        order=np.argsort(val.id.to_numpy(),kind='stable'); teacher_row=read_json(ARTIFACTS/'runs'/TEACHERS[role]/'run.json'); teacher=joblib.load(teacher_row['model_path']); teacher_prediction=pd.read_parquet(teacher_row['prediction_path']); np.testing.assert_array_equal(teacher_prediction.source_id,val.id); teacher_p=teacher_prediction[['p_'+c for c in CLASSES]].to_numpy()
        for strength in plan['strengths']:
            started=time.perf_counter(); sorted_p=causal_filter(observations[order],prior,transition,strength); filtered=np.empty_like(sorted_p); filtered[order]=sorted_p; seconds=time.perf_counter()-started
            for mix in plan['mixes']:
                identity=f'sequence_markov-v1-{role}-s{strength}-m{mix}-42'; record_path=ARTIFACTS/'runs'/identity/'run.json'; assert not record_path.exists()
                model=MarkovContextBundle(prior,transition,strength,mix,plan['source_models'][role]['paths'],plan['source_models'][role]['sha256'],teacher,schema['features'],metadata=dict(study=STUDY,requires_ordered_batch=True,context_window=16,ordering='submittedfileorder;notverifiedcapturetime',feature_count=30,transition_labels='outertrainingonly'))
                p=filtered if mix==1 else mix*filtered+(1-mix)*teacher_p; weight_path=ARTIFACTS/'models'/(identity+'.joblib'); joblib.dump(model,weight_path,compress=3); prediction=ARTIFACTS/'predictions'/(identity+'.parquet')
                frame=pd.DataFrame(dict(source_id=val.id.to_numpy(),truth=truth,prediction=p.argmax(1),confidence=p.max(1)))
                for i,c in enumerate(CLASSES): frame['p_'+c]=p[:,i]
                frame.to_parquet(prediction,index=False)
                row=dict(id=identity,study=STUDY,model='causal_transition_filter',status='complete',evaluation='ordered_file_'+role,development_role=role,strength=strength,mix=mix,seed=42,raw_feature_count=42,feature_count=30,train_rows=len(train),evaluation_rows=len(val),train_seconds=seconds,metrics=evaluate(truth,p,CLASSES),model_path=str(weight_path),model_sha256=sha256(weight_path),prediction_path=str(prediction),prediction_sha256=sha256(prediction),transition_path=str(matrix_path),transition_sha256=sha256(matrix_path),plan_sha256=sha256(PLAN),ordered_context_protocol=True,official_test_opened_in_this_campaign=False,new_official_test_evaluations=0,finished_at=now())
                write_json(record_path,row); records.append(row); progress('recipe_complete',id=identity,macro_f1=row['metrics']['macro_f1'],completed_recipes=len(records))
            if strength==1:
                permutation=np.random.default_rng(2026).permutation(len(val)); permuted=causal_filter(observations[permutation],prior,transition,strength); diagnostics.append(dict(role=role,kind='fixed2026permutedtransition',metrics=evaluate(truth[permutation],permuted,CLASSES)))
    weak=lambda m:float(np.mean([m['per_class'][i]['f1'] for i in [1,2,3,5]])); ranking=[]
    for strength in [.5,1.]:
        for mix in plan['mixes']:
            tracks=[]; conditions=[]
            for role in ROLES:
                row=next(r for r in records if r['development_role']==role and r['strength']==strength and r['mix']==mix); control=next(r for r in records if r['development_role']==role and r['strength']==0 and r['mix']==mix); ref=read_json(ARTIFACTS/'runs'/TEACHERS[role]/'run.json'); macro=row['metrics']['macro_f1']; delta=macro-control['metrics']['macro_f1']; wd=weak(row['metrics'])-weak(ref['metrics']); conditions.append(delta >= (-.005 if role=='group_validation' else .003))
                if role!='group_validation': conditions.extend([macro >= (.703812092334834 if role=='validation' else .6551897872131603), wd >= (-.005 if role=='validation' else .02)])
                tracks.append(dict(role=role,macro_f1=macro,delta_macro_f1=delta,weak_delta_vs_teacher=wd))
            ranking.append(dict(strength=strength,mix=mix,tracks=tracks,eligible_for_separate_seed_confirmation=bool(all(conditions))))
    write_json(RESEARCH/(NAME+'_development.json'),dict(status='complete',study=STUDY,development_recipes=18,new_supervised_transition_estimates=3,new_source_fits=0,ranking=ranking,eligible=[r for r in ranking if r['eligible_for_separate_seed_confirmation']],diagnostics=diagnostics,run_ids=[r['id'] for r in records],freeze_eligible=False,plan_sha256=sha256(PLAN),new_official_test_evaluations=0,sota_claim_allowed=False)); progress('complete',completed_recipes=len(records))
