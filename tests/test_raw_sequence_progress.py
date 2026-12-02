from flowscope import focus_platform
from flowscope.io import sha256
import pytest


def test_raw_sequence_progress_rejects_stale_worker_and_changed_plan(tmp_path,monkeypatch):
    research=tmp_path/'research';research.mkdir();adapter=tmp_path/'flowscope/portable_ordered.py';adapter.parent.mkdir();adapter.write_text('adapter')
    plan=research/'sequence_raw_feature_focus_plan.json';plan.write_text('frozen plan')
    data={'evidence.json':{'latest_weak_research_rounds':{'unsw_verified_weak_recipes':720,'ordered_context_verified_recipes':24}},
        'sequence_raw_feature_focus_progress.json':{'status':'training','pid':123,'process_created_at':2.},
        'sequence_raw_feature_focus_validation.json':{'passed':True,'plan_sha256':sha256(plan)}}
    monkeypatch.setattr(focus_platform,'ROOT',tmp_path);monkeypatch.setattr(focus_platform,'RESEARCH',research)
    monkeypatch.setattr(focus_platform,'read_json',lambda path,default=None:data.get(path.name,default if default is not None else {}))
    class ReusedProcess:
        def __init__(self,pid):self.pid=pid
        def is_running(self):return True
        def create_time(self):return 3.
        def cmdline(self):return ['python','-m','flowscope.sequence_raw_feature_runner']
    monkeypatch.setattr(focus_platform.psutil,'Process',ReusedProcess)
    result=focus_platform._with_tabm_live({});assert result['verified_pointwise_count']==720 and result['verified_ordered_count']==24
    assert result['raw_sequence_focus']['controller_live'] is False
    assert result['raw_sequence_focus']['independently_verified'] is True
    plan.write_text('changed plan')
    assert focus_platform._with_tabm_live({})['raw_sequence_focus']['independently_verified'] is False


def test_tcn_progress_checks_worker_command_birth_and_audit_plan(tmp_path,monkeypatch):
    research=tmp_path/'research';research.mkdir();adapter=tmp_path/'flowscope/portable_ordered.py';adapter.parent.mkdir();adapter.write_text('adapter')
    plan=research/'sequence_tcn_focus_plan.json';plan.write_text('frozen tcn plan')
    progress={'status':'training_tcn','outer':'order_validation','epoch':12,'pid':123,'process_created_at':2.}
    data={'sequence_tcn_focus_progress.json':progress,'sequence_tcn_focus_validation.json':{'passed':True,'plan_sha256':sha256(plan)}}
    monkeypatch.setattr(focus_platform,'ROOT',tmp_path);monkeypatch.setattr(focus_platform,'RESEARCH',research)
    monkeypatch.setattr(focus_platform,'read_json',lambda path,default=None:data.get(path.name,default if default is not None else {}))
    class Worker:
        def __init__(self,pid):self.pid=pid
        def is_running(self):return True
        def create_time(self):return 2.
        def cmdline(self):return ['python','-m','flowscope.sequence_tcn_runner']
    monkeypatch.setattr(focus_platform.psutil,'Process',Worker)
    result=focus_platform._with_tabm_live({})['tcn_sequence_focus'];assert result['controller_live'] is True and result['independently_verified'] is True and result['progress']['epoch']==12
    progress['process_created_at']=1.;plan.write_text('changed tcn plan')
    result=focus_platform._with_tabm_live({})['tcn_sequence_focus'];assert result['controller_live'] is False and result['independently_verified'] is False


@pytest.mark.parametrize('name,label,count',[('sequence_joint_focus','joint_sequence_focus',12),('sequence_markov_focus','markov_sequence_focus',18)])
def test_followup_progress_requires_complete_matching_audit(tmp_path,monkeypatch,name,label,count):
    research=tmp_path/'research';research.mkdir();adapter=tmp_path/'flowscope/portable_ordered.py';adapter.parent.mkdir();adapter.write_text('adapter')
    plan=research/(name+'_plan.json');plan.write_text('frozen followup plan');proof=sha256(plan)
    data={name+'_development.json':{'status':'complete','plan_sha256':proof},name+'_validation.json':{'passed':True,'plan_sha256':proof,'checks':[{}]*(count-1)}}
    monkeypatch.setattr(focus_platform,'ROOT',tmp_path);monkeypatch.setattr(focus_platform,'RESEARCH',research)
    monkeypatch.setattr(focus_platform,'read_json',lambda path,default=None:data.get(path.name,default if default is not None else {}))
    assert focus_platform._with_tabm_live({})[label]['independently_verified'] is False
    data[name+'_validation.json']['checks'].append({})
    assert focus_platform._with_tabm_live({})[label]['independently_verified'] is True
    data[name+'_development.json']['plan_sha256']='another experiment'
    assert focus_platform._with_tabm_live({})[label]['independently_verified'] is False
