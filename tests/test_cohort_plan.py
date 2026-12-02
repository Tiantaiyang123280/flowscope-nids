from flowscope import cohort
from flowscope.data import CLASSES


def test_freeze_predeclares_all_seeds_and_derived_components_without_test_access(monkeypatch,tmp_path):
    rows=[]
    for i,name in enumerate(cohort.FAMILIES):
        rows.append({'id':name+'-baseline','model':name,'seed':42,'status':'complete','evaluation':'validation',
                     'engineered':False,'weight_power':0,'params':{},'started_at':str(i),'best_iteration':5,'metrics':{'macro_f1':.5+i/100}})
    candidate={**rows[4],'id':'tuned-lgb','engineered':True,'params':{'n_estimators':20},'metrics':{'macro_f1':.7}}
    fusion={'id':'oof-adjusted','model':'decision_adjusted','seed':42,'status':'complete','evaluation':'validation','metrics':{'macro_f1':.8},
            'source_run_ids':[candidate['id'],rows[5]['id'],rows[2]['id']],
            'ensemble_metadata':{'bias':[0]*10,'decision_tuning_uses_outer_validation_labels':False,'oof_sha256':'oof-evidence'}}
    rows += [candidate,fusion]
    monkeypatch.setattr(cohort,'RESEARCH',tmp_path/'research');monkeypatch.setattr(cohort,'ARTIFACTS',tmp_path/'artifacts')
    monkeypatch.setattr(cohort,'ensure_dirs',lambda:None);monkeypatch.setattr(cohort,'all_runs',lambda:rows)
    monkeypatch.setattr(cohort,'select_and_evaluate',lambda source:None)
    monkeypatch.setattr(cohort,'development_confirmation',lambda source,seed,evaluation:{**source,'id':f'confirmation-{seed}','seed':seed})
    def read(path,*args):
        if path.name=='manifest.json':return {'features':['feature-'+str(i) for i in range(42)],'source_manifest':{'files':{}}}
        return next(r for r in rows if r['id']==path.parent.name)
    monkeypatch.setattr(cohort,'read_json',read);monkeypatch.setattr(cohort,'sha256',lambda path:'audited-hash')
    def forbidden(*args,**kwargs):raise AssertionError('Freeze construction must never open test data')
    monkeypatch.setattr(cohort.pd,'read_parquet',forbidden)
    file,freeze=cohort.make_freeze()
    assert file.exists()
    cohort.validate_freeze(freeze)
    assert freeze['classes']==CLASSES
    assert freeze['primary_design']=='fusion-seed-voting'
    assert len(freeze['derived_specs'])==3
    for family in cohort.FAMILIES:
        assert sorted(c['seed'] for c in freeze['configs'].values() if c['name']==family and 'baseline' in c['roles'])==[42,2025,2026]
