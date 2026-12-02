from flowscope import focus_platform
from flowscope.io import sha256

def test_live_focus_summary_exposes_only_matching_adapter_packages(tmp_path,monkeypatch):
    adapter=tmp_path/'flowscope/portable_ordered.py';adapter.parent.mkdir();adapter.write_text('adapter')
    monkeypatch.setattr(focus_platform,'ROOT',tmp_path)
    proof={'passed':True,'adapter_sha256':sha256(adapter),'checks':[{'run_id':'verified'}]}
    monkeypatch.setattr(focus_platform,'read_json',lambda path,default=None:proof if path.name=='portable_ordered_validation.json' else (default if default is not None else {}))
    assert focus_platform._with_tabm_live({})['complete_inference_packages']==['verified']
    adapter.write_text('changed')
    assert focus_platform._with_tabm_live({})['complete_inference_packages']==[]
