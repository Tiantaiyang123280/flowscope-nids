from flowscope import cic_rebuild_platform as platform
from flowscope.io import write_json,sha256


def make_files(tmp_path,monkeypatch):
    research=tmp_path/'research';research.mkdir();scripts=tmp_path/'scripts';scripts.mkdir();source=scripts/'acquire_cic_pcaps_v2_20261125.py';source.write_text('pinned transport')
    target=tmp_path/'raw';target.mkdir();(target/'Friday.pcap').write_bytes(b'12345')
    name='cic_pcap_acquisition_20261125_v2';plan={'source_sha256':sha256(source),'target':str(target),'total_bytes':10,'official_dataset_page':'https://example.test/dataset','files':[{'name':day+'.pcap','bytes':5,'sha256':day+'-digest'} for day in ['Friday','Monday']]};path=research/(name+'_plan.json');write_json(path,plan)
    monkeypatch.setattr(platform,'ROOT',tmp_path);monkeypatch.setattr(platform,'RESEARCH',research)
    return research,name,path,source


def test_completed_receipt_cannot_hide_missing_or_changed_file(tmp_path,monkeypatch):
    research,name,plan,source=make_files(tmp_path,monkeypatch)
    write_json(research/(name+'_validation.json'),{'passed':True,'plan_sha256':sha256(plan),'files':[{'path':str(tmp_path/'raw'/f'{day}.pcap'),'bytes':5,'sha256':day+'-digest'} for day in ['Friday','Monday']]})
    result=platform.summary();assert result['full_identity_verified'] is False and result['verified_files']==1
    (tmp_path/'raw/Monday.pcap').write_bytes(b'12345');assert platform.summary()['full_identity_verified'] is True
    (tmp_path/'raw/Monday.pcap').write_bytes(b'12');assert platform.summary()['full_identity_verified'] is False


def test_one_verified_file_is_visible_before_whole_batch_finishes(tmp_path,monkeypatch):
    research,name,plan,source=make_files(tmp_path,monkeypatch)
    write_json(research/(name+'_progress.json'),{'files':{'Friday.pcap':{'status':'verified','received_bytes':5,'sha256':'Friday-digest'},'Monday.pcap':{'status':'downloading','received_bytes':2}}})
    result=platform.summary();assert result['verified_files']==1 and result['received_bytes']==7 and result['full_identity_verified'] is False and result['controller_live'] is False
    source.write_text('changed transport');assert platform.summary()['verified_files']==0


def test_vote_scores_require_audit_and_independent_result_digest(tmp_path,monkeypatch):
    monkeypatch.setattr(platform,'RESEARCH',tmp_path)
    audit=tmp_path/'cic_rebuilt_protocol_audit_20261126.json'
    plan=tmp_path/'cic_author_vote_validation_20261126_plan.json'
    result=tmp_path/'cic_author_vote_validation_20261126.json'
    proof=tmp_path/'cic_author_vote_independent_validation_20261126.json'
    write_json(audit,dict(passed=True,rows=100,paper_rows=100,paper_features=1,feature_names=['p'],paper_test_class_counts={'a':15},
                          common_test_rows_between_candidates=15,split_candidates={'one':{'status':'complete'}}))
    write_json(plan,dict(audit_sha256=sha256(audit)))
    write_json(result,dict(passed=True,evaluation='development_validation',new_official_test_evaluations=0,plan_sha256=sha256(plan),
                           split_scheme='one',train_rows=70,validation_rows=15,members=[],voting_metrics={'macro_f1':.76,'per_class':[]}))
    assert platform.benchmark_results()['validation'] is None
    write_json(proof,dict(passed=True,validation_macro_f1=.76,result_sha256=sha256(result)))
    assert platform.benchmark_results()['validation']['macro_f1']==.76
    specialist=tmp_path/'cic_rare_specialists_20261127_development.json'
    inputs=tmp_path/'cic_rare_specialists_20261127_inputs.json'
    specialist_proof=tmp_path/'cic_rare_specialists_independent_validation_20261127.json'
    write_json(inputs,dict(baseline_result_sha256=sha256(result)))
    write_json(specialist,dict(passed=True,new_official_test_evaluations=0,input_freeze_sha256=sha256(inputs),
                              development_outcomes={'bot_only':{'metrics':{'macro_f1':.77},'gate':{'eligible_for_confirmation':True}}}))
    assert platform.benchmark_results()['specialists'] is None
    write_json(specialist_proof,dict(passed=True,result_sha256=sha256(specialist)))
    assert platform.benchmark_results()['specialists']==[{'id':'bot_only','macro_f1':.77,'eligible_for_confirmation':True}]
    write_json(inputs,dict(baseline_result_sha256='different baseline'))
    assert platform.benchmark_results()['specialists'] is None
    write_json(plan,dict(audit_sha256='different split audit'))
    assert platform.benchmark_results()['validation'] is None
