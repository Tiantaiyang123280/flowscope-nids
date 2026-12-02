from flowscope import service
from flowscope.io import write_json


def test_latest_audited_primary_and_failed_audit_fallback(tmp_path,monkeypatch):
    monkeypatch.setattr(service,'RESEARCH',tmp_path)
    write_json(tmp_path/'official_confirmation.json',{'primary_run_id':'original','primary_macro_f1':.4})
    for stem,score in [('robust_hierarchy_final',.5),('weak_hierarchy_final',.6)]:
        candidate={'status':'complete','study':stem,'primary_id':stem,'primary_macro_f1':score,'freeze_sha256':'frozen',
                   'finished_at':'now','total_unsw_official_metric_records':58,'total_official_test_rounds':3}
        write_json(tmp_path/(stem+'_official_confirmation.json'),candidate)
        write_json(tmp_path/(stem+'_official_validation.json'),{'passed':True,'freeze_sha256':'frozen','checks':[{'id':stem,'macro_f1':score}]})
    assert service.confirmed_official_result()['primary_macro_f1']==.6
    write_json(tmp_path/'weak_hierarchy_final_official_validation.json',{'passed':False})
    assert service.confirmed_official_result()['primary_macro_f1']==.5
    write_json(tmp_path/'robust_hierarchy_final_official_validation.json',{'passed':True,'freeze_sha256':'different','checks':[{'id':'robust_hierarchy_final','macro_f1':.5}]})
    assert service.confirmed_official_result()=={'primary_run_id':'original','primary_macro_f1':.4}
