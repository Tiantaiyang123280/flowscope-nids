"""Compact, real experiment evidence for the weak-class UNSW campaign."""
from .confusion_focus import WEAK, SOURCES
from pathlib import Path
from threading import RLock
import hashlib,json,uuid
from .io import read_json,write_json,sha256
from .paths import ARTIFACTS, RESEARCH,RUNTIME,ROOT
import psutil

_SOURCE_SHA256=sha256(Path(__file__))
_SUMMARY_LOCK=RLock()
_MEMORY_CACHE={}
_CACHE_PATH=RUNTIME/'unsw-focus-summary-cache.json'


def _summary_uncached():
    reference = read_json(ARTIFACTS / 'runs/retrieval_fusion-42-5840236/run.json')
    methods = []
    completed = []
    definitions = [
        ('confusion_forest-v1-', '平衡采样条件森林', 108),
        ('macro_decoder-v1-', '折外概率与 Macro-F1 决策', 20),
        ('signature_posterior-v1-', '相同特征的训练标签后验', 24),
        ('weak_thresholds-v1-', '弱类决策门槛', 16),
        ('pairwise_focus-v1-', '成对攻击类别专家', 18),
        ('classwise_focus-v1-', '按类别能力融合', 11),
        ('group_oof_focus-v1-', '重复组隔离的折外学习', 8),
        ('weak_loss_focus-v1-', '交叉熵与弱类Soft-F1训练', 6),
        ('fresh_loss_focus-v1-', '从头训练弱类Soft-F1', 6),
        ('native_categories_focus-v1-', '原生类别字段分裂', 3),
        ('conditional_svc_focus-v1-', 'Analysis/Backdoor精确SVM', 18),
        ('ambiguity_focus-v1-', '冲突过滤与已知冲突回退', 36),
        ('consensus_focus-v1-', '组内标签一致性加权', 36),
        ('blocked_oof_focus-v1-', '顺序分块与最坏块决策', read_json(RESEARCH/'blocked_oof_focus_development.json',{}).get('total_development_recipes',8)),
    ]
    for prefix, name, expected in definitions:
        rows = [read_json(p) for p in (ARTIFACTS / 'runs').glob(prefix + '*/run.json')]
        rows = [r for r in rows if r.get('status') == 'complete']
        completed.extend(rows)
        random = [r for r in rows if r['evaluation'] == 'validation']
        methods.append({'name': name, 'completed': len(rows), 'expected': expected,
            'status': 'complete' if len(rows) == expected else 'incomplete',
            'best_random_macro_f1': max((r['metrics']['macro_f1'] for r in random), default=None),
            'best_order_macro_f1':max((r['metrics']['macro_f1'] for r in rows if r['evaluation']=='order_validation'),default=None),
            'best_group_macro_f1':max((r['metrics']['macro_f1'] for r in rows if r['evaluation']=='group_validation'),default=None)})
    known={r['id'] for r in completed};extra={}
    for p in (ARTIFACTS/'runs').glob('*/run.json'):
        r=read_json(p)
        if r.get('status')=='complete' and str(r.get('study','')).startswith('unsw-') and r['id'] not in known:
            extra.setdefault(r['study'],[]).append(r)
    labels={'unsw-sequence-distillation-focus-v1':'序列教师到单流量学生的知识迁移','unsw-tabm-embedding-focus-v1':'TabM原生数值嵌入对照','unsw-meta-resampling-focus-v1':'折外特征少数类重采样','unsw-tabr-memory-focus-v1':'TabR完整与去重检索记忆','unsw-tabm-weight-focus-v1':'TabM类别加权与强基线融合','unsw-context-stack-focus-v1':'服务条件概率融合','unsw-nonlinear-stack-focus-v1':'非线性折外特征融合',
        'unsw-nonlinear-stack-v2-focus':'统一折外协议的非线性融合',
        'unsw-compact-feature-focus-v1':'公开4特征与6特征扩展',
        'unsw-fold-consistent-focus-v1':'折外训练与推理规模一致化',
        'unsw-order-weight-focus-v1':'类内文件顺序样本加权',
        'unsw-conditional-stack-focus-v1':'仅调整易混淆攻击类的融合',
        'unsw-group-risk-focus-v1':'类内最坏数据块稳健损失',
        'unsw-nonlinear-seed-focus-v1':'非线性融合三种子复验','unsw-meta-family-focus-v1':'跨架构非线性折外元模型',
        'unsw-invariant-flow-focus-v1':'TTL跳数与相对握手特征','unsw-domain-random-focus-v1':'TTL与时延域随机化',
        'unsw-nonlinear-group-probe-v1':'固定非线性融合的分组诊断',
        'unsw-purged-nonlinear-focus-v1':'重复组隔离的非线性融合',
        'unsw-membership-router-focus-v1':'已知与新特征组分流',
        'unsw-membership-order-confirm-v1':'特征组分流的顺序划分复核',
        'unsw-normal-modes-v2-focus':'正常子模式加权与子类学习',
        'unsw-benign-filter-focus-v1':'正常锚定排序与冗余过滤',
        'unsw-normal-fuzzers-focus-v1':'正常与Fuzzers成对专家',
        'unsw-robust-hierarchy-focus-v1':'统一配方的正常/攻击分层模型',
        'unsw-tcp-precision-focus-v1':'TCP序列号低位信息保留',
        'unsw-hierarchy-oof-focus-v1':'分层模型的折外类别决策',
        'unsw-hierarchy-decoder-fusion-v1':'两种类别决策固定融合',
        'unsw-weak-hierarchy-decoder-v1':'仅调整四个薄弱类别',
        'unsw-weak-hierarchy-fusion-v1':'弱类决策固定融合',
        'unsw-weak-hierarchy-refinement-v1':'弱类融合比例细化',
        'unsw-weak-hierarchy-confirmation-v1':'弱类融合三种子确认',
        'unsw-hierarchy-logit-focus-v1':'分层概率关系学习',
        'unsw-weak-compact-expert-v1':'六特征弱类条件专家',
        'unsw-weak-compact-weight075-v1':'六特征弱类专家加权0.75',
        'unsw-weak-compact-weight1-v1':'六特征弱类专家加权1.0',
        'unsw-weak-compact-oof-v1':'六特征专家折外决策',
        'unsw-weak-feature-v1':'弱类互信息特征筛选',
        'unsw-weak-affine-v1':'弱类阈值与分数联合优化',
        'unsw-flow-consistency-v1':'流量物理关系特征优化',
        'unsw-normal-fuzz-density-v1':'正常与Fuzzers流量分布专家'}
    for study,rows in extra.items():
        expected=18 if study in ['unsw-weak-compact-expert-v1','unsw-weak-compact-weight075-v1','unsw-weak-compact-weight1-v1'] else len(rows)
        for path in RESEARCH.glob('*_plan.json'):
            plan=read_json(path)
            if plan.get('study')!=study:continue
            result=read_json(path.with_name(path.stem.removesuffix('_plan')+'_development.json'),{})
            expected=result.get('total_development_recipes',result.get('development_recipes',
                plan.get('maximum_development_recipes',plan.get('total_development_recipes',plan.get('development_recipes',plan.get('screening_recipes',len(rows)))))))
            break
        methods.append({'name':labels.get(study,study),'completed':len(rows),'expected':expected,
            'status':'complete' if len(rows)==expected else 'incomplete',
            'best_random_macro_f1':max((r['metrics']['macro_f1'] for r in rows if r['evaluation']=='validation'),default=None),
            'best_order_macro_f1':max((r['metrics']['macro_f1'] for r in rows if r['evaluation']=='order_validation'),default=None),
            'best_group_macro_f1':max((r['metrics']['macro_f1'] for r in rows if r['evaluation']=='group_validation'),default=None)})
        completed.extend(rows)
    if 'unsw-nonlinear-group-probe-v1' not in extra and (RESEARCH/'nonlinear_group_probe_plan.json').is_file() and not read_json(RESEARCH/'nonlinear_group_probe_development.json',{}).get('status')=='complete':
        methods.append({'name':'固定非线性融合的分组诊断','completed':0,'expected':2,'status':'incomplete',
            'best_random_macro_f1':None,'best_order_macro_f1':None,'best_group_macro_f1':None})
    if 'unsw-tabr-memory-focus-v1' not in extra and (RESEARCH/'tabr_memory_focus_plan.json').is_file() and read_json(RESEARCH/'tabr_memory_focus_development.json',{}).get('status')!='complete':
        methods.append({'name':'TabR完整与去重检索记忆','completed':0,'expected':8,'status':'incomplete',
            'best_random_macro_f1':None,'best_order_macro_f1':None,'best_group_macro_f1':None})
    if 'unsw-meta-resampling-focus-v1' not in extra and (RESEARCH/'meta_resampling_focus_plan.json').is_file() and read_json(RESEARCH/'meta_resampling_focus_development.json',{}).get('status')!='complete':
        methods.append({'name':'折外特征少数类重采样','completed':0,'expected':24,'status':'incomplete',
            'best_random_macro_f1':None,'best_order_macro_f1':None,'best_group_macro_f1':None})
    if 'unsw-tabm-embedding-focus-v1' not in extra and (RESEARCH/'tabm_embedding_focus_plan.json').is_file() and read_json(RESEARCH/'tabm_embedding_focus_development.json',{}).get('status')!='complete':
        methods.append({'name':'TabM原生数值嵌入对照','completed':0,'expected':24,'status':'incomplete',
            'best_random_macro_f1':None,'best_order_macro_f1':None,'best_group_macro_f1':None})
    candidates = [r for r in completed if r['evaluation'] == 'validation']
    best = max(candidates, key=lambda r: r['metrics']['macro_f1'], default=reference)
    per_class = []
    class_candidates = []
    for name in WEAK:
        previous = next(r for r in reference['metrics']['per_class'] if r['class'] == name)
        current = next(r for r in best['metrics']['per_class'] if r['class'] == name)
        per_class.append({'class': name, 'reference_f1': previous['f1'], 'current_f1': current['f1'],
            'reference_recall': previous['recall'], 'current_recall': current['recall'],
            'delta_f1': current['f1'] - previous['f1'], 'support': current['support']})
        eligible = [reference] + [r for r in candidates if r['metrics']['macro_f1'] >= reference['metrics']['macro_f1'] - .002]
        champion = max(eligible, key=lambda r: next(v['f1'] for v in r['metrics']['per_class'] if v['class'] == name))
        champion_f1 = next(v['f1'] for v in champion['metrics']['per_class'] if v['class'] == name)
        class_candidates.append({'class': name, 'id': champion['id'], 'f1': champion_f1,
            'delta_f1': champion_f1 - previous['f1'], 'macro_f1': champion['metrics']['macro_f1']})
    diagnosis = read_json(RESEARCH / 'confusion_focus_diagnosis.json', {})
    same_candidate_tracks=[]
    for role in ['validation','group_validation','order_validation']:
        identity=best['id'] if role=='validation' else best['id'].replace('-validation-', '-'+role+'-',1)
        candidate=read_json(ARTIFACTS/'runs'/identity/'run.json')
        control=reference if role=='validation' else read_json(ARTIFACTS/'runs'/SOURCES[role]/'run.json')
        if not candidate or candidate.get('evaluation')!=role:
            same_candidate_tracks.append({'evaluation':role,'id':None,'macro_f1':None,'reference_macro_f1':control['metrics']['macro_f1'],'delta':None,'status':'not_evaluated'})
            continue
        same_candidate_tracks.append({'evaluation':role,'id':identity,'macro_f1':candidate['metrics']['macro_f1'],
            'reference_macro_f1':control['metrics']['macro_f1'],'delta':candidate['metrics']['macro_f1']-control['metrics']['macro_f1']})
    return {'task': 'UNSW-NB15 官方十分类 · 弱类专项', 'evaluation': 'validation',
        'reference_id': reference['id'], 'reference_macro_f1': reference['metrics']['macro_f1'],
        'best_development_id': best['id'], 'best_development_macro_f1': best['metrics']['macro_f1'],
        'delta_macro_f1': best['metrics']['macro_f1'] - reference['metrics']['macro_f1'],
        'reference_false_positive_rate': reference['metrics']['false_positive_rate'],
        'current_false_positive_rate': best['metrics']['false_positive_rate'],
        'completed_recipes': len(completed), 'expected_recipes': sum(x['expected'] for x in methods),
        'portable_package_supported':best['model'] in ['conflict_filtered_expert','consensus_weighted_expert','nonlinear_oof_stack','nonlinear_oof_stack_v2','nonlinear_seed_voting'],
        'methods': methods, 'weak_classes': per_class,
        'class_candidates': class_candidates, 'class_candidate_scope': 'Development selection; total Macro-F1 at least reference minus.002',
        'same_candidate_tracks':same_candidate_tracks,
        'diagnosis': diagnosis.get('tracks', {}).get('validation', {}).get('weak_classes', []),
        'pairwise_progress': read_json(RESEARCH / 'pairwise_focus_progress.json', {}),
        'group_oof_progress': read_json(RESEARCH / 'group_oof_focus_progress.json', {}),
        'group_oof_guard': read_json(RESEARCH / 'group_oof_focus_guard_progress.json', {}),
        'weak_loss_progress': read_json(RESEARCH / 'weak_loss_focus_progress.json', {}),
        'fresh_loss_progress': read_json(RESEARCH / 'fresh_loss_focus_progress.json', {}),
        'blocked_oof_progress': read_json(RESEARCH / 'blocked_oof_focus_progress.json', {}),
        'standard_oof_progress': read_json(RESEARCH/'standard_oof_bank_progress.json',{}),
        'nonlinear_progress': read_json(RESEARCH/'nonlinear_stack_focus_progress.json',{}),
        'uniform_nonlinear_confirmation': read_json(RESEARCH/'nonlinear_stack_v2_focus_development.json',{}),
        'compact_feature_progress': read_json(RESEARCH/'compact_feature_focus_progress.json',{}),
        'fold_consistent_progress': read_json(RESEARCH/'fold_consistent_focus_progress.json',{}),
        'seed_progress':read_json(RESEARCH/'nonlinear_seed_focus_progress.json',{}),
        'seed_confirmation':read_json(RESEARCH/'nonlinear_seed_focus_development.json',{}),
        'invariant_flow_progress':read_json(RESEARCH/'invariant_flow_focus_progress.json',{}),
        'group_probe_progress':read_json(RESEARCH/'nonlinear_group_probe_progress.json',{}),
        'purged_nonlinear_progress':read_json(RESEARCH/'purged_nonlinear_focus_progress.json',{}),
        'membership_router_progress':read_json(RESEARCH/'membership_router_focus_progress.json',{}),
        'membership_order_confirmation':read_json(RESEARCH/'membership_order_confirm_development.json',{}),
        'normal_modes_progress':read_json(RESEARCH/'normal_modes_v2_focus_progress.json',{}),
        'benign_filter_progress':read_json(RESEARCH/'benign_filter_focus_progress.json',{}),
        'normal_fuzzers_progress':read_json(RESEARCH/'normal_fuzzers_focus_progress.json',{}),
        'official_test_evaluations_added': 0}


def _state_signature():
    paths=list((ARTIFACTS/'runs').glob('*/run.json'))+list(RESEARCH.glob('*_plan.json'))+list(RESEARCH.glob('*_development.json'))
    paths+=[RESEARCH/name for name in ['confusion_focus_diagnosis.json','pairwise_focus_progress.json','group_oof_focus_progress.json',
        'group_oof_focus_guard_progress.json','weak_loss_focus_progress.json','fresh_loss_focus_progress.json','blocked_oof_focus_progress.json',
        'standard_oof_bank_progress.json','nonlinear_stack_focus_progress.json','nonlinear_seed_focus_progress.json','invariant_flow_focus_progress.json','nonlinear_group_probe_progress.json',
        'purged_nonlinear_focus_progress.json','membership_router_focus_progress.json','membership_order_confirm_progress.json',
        'normal_modes_v2_focus_progress.json','benign_filter_focus_progress.json','normal_fuzzers_focus_progress.json']]
    values=[]
    for path in sorted(set(paths)):
        try:stat=path.stat();values.append((str(path),stat.st_mtime_ns,stat.st_size))
        except FileNotFoundError:continue
    return hashlib.sha256(json.dumps([_SOURCE_SHA256,values],ensure_ascii=False).encode()).hexdigest()


def _with_tabm_live(payload):
    progress=read_json(RESEARCH/'tabm_weight_focus_progress.json',{})
    guard=read_json(RESEARCH/'tabm_weight_focus_guard_progress.json',{})
    try:
        controller=psutil.Process(guard['controller_pid'])
        live=controller.is_running() and abs(controller.create_time()-guard['controller_created_at'])<.01 and any(m in controller.cmdline() for m in ['flowscope.tabm_weight_focus','flowscope.tabm_weight_focus_runner'])
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):live=False
    record=read_json(ARTIFACTS/'runs'/str(progress.get('run_id',''))/'run.json',{}) if progress.get('run_id') else {}
    history=record.get('history',[])
    result={**payload,'tabm_weight_focus':{'progress':progress,'controller_live':live,'latest_epoch':history[-1] if history else None,
            'result':read_json(RESEARCH/'tabm_weight_focus_development.json',{}),
            'independently_verified':read_json(RESEARCH/'tabm_weight_focus_validation.json',{}).get('passed',False)}}
    tabr_progress=read_json(RESEARCH/'tabr_memory_focus_progress.json',{})
    tabr_guard=read_json(RESEARCH/'tabr_memory_focus_guard_progress.json',{})
    try:
        controller=psutil.Process(tabr_guard['controller_pid'])
        tabr_live=controller.is_running() and abs(controller.create_time()-tabr_guard['controller_created_at'])<.01 and 'flowscope.tabr_memory_focus' in controller.cmdline()
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):tabr_live=False
    tabr_record=read_json(ARTIFACTS/'runs'/str(tabr_progress.get('run_id',''))/'run.json',{}) if tabr_progress.get('run_id') else {}
    tabr_history=tabr_record.get('history',[])
    result['tabr_memory_focus']={'progress':tabr_progress,'controller_live':tabr_live,'latest_epoch':tabr_history[-1] if tabr_history else None,
        'result':read_json(RESEARCH/'tabr_memory_focus_development.json',{}),'guard_result':read_json(RESEARCH/'tabr_memory_focus_guard_validation.json',{}),
        'independently_verified':read_json(RESEARCH/'tabr_memory_focus_validation.json',{}).get('passed',False)}
    meta_guard=read_json(RESEARCH/'meta_resampling_focus_guard_progress.json',{})
    try:
        controller=psutil.Process(meta_guard['controller_pid'])
        meta_live=controller.is_running() and abs(controller.create_time()-meta_guard['controller_created_at'])<.01 and 'flowscope.meta_resampling_focus' in controller.cmdline()
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):meta_live=False
    result['meta_resampling_focus']={'progress':read_json(RESEARCH/'meta_resampling_focus_progress.json',{}),'controller_live':meta_live,
        'result':read_json(RESEARCH/'meta_resampling_focus_development.json',{}),
        'independently_verified':read_json(RESEARCH/'meta_resampling_focus_validation.json',{}).get('passed',False)}
    embedding_guard=read_json(RESEARCH/'tabm_embedding_focus_guard_progress.json',{})
    recovery_guard=read_json(RESEARCH/'tabm_embedding_recovery_guard_progress.json',{})
    if recovery_guard.get('controller_created_at',0)>embedding_guard.get('controller_created_at',0):embedding_guard=recovery_guard
    try:
        controller=psutil.Process(embedding_guard['controller_pid'])
        embedding_live=controller.is_running() and abs(controller.create_time()-embedding_guard['controller_created_at'])<.01 and any(m in controller.cmdline() for m in ['flowscope.tabm_embedding_focus_runner','flowscope.tabm_embedding_recovery'])
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):embedding_live=False
    embedding_audit=read_json(RESEARCH/'tabm_embedding_focus_validation.json',{})
    embedding_plan=RESEARCH/'tabm_embedding_focus_plan.json'
    partial=read_json(RESEARCH/'tabm_embedding_focus_partial_validation.json',{})
    result['tabm_embedding_focus']={'progress':read_json(RESEARCH/'tabm_embedding_focus_progress.json',{}),
        'controller_live':embedding_live,'result':read_json(RESEARCH/'tabm_embedding_focus_development.json',{}),
        'guard_result':read_json(RESEARCH/'tabm_embedding_recovery_guard_validation.json',read_json(RESEARCH/'tabm_embedding_focus_guard_validation.json',{})),
        'partial_verified_recipes':partial.get('verified_recipes',0) if partial.get('passed') and embedding_plan.exists() and partial.get('plan_sha256')==sha256(embedding_plan) else 0,
        'recovery_plan':read_json(RESEARCH/'tabm_embedding_recovery_plan.json',{}),
        'independently_verified':bool(embedding_audit.get('passed') and embedding_plan.exists() and embedding_audit.get('plan_sha256')==sha256(embedding_plan))}
    sequence_guard=read_json(RESEARCH/'sequence_causal_focus_guard_progress.json',{})
    try:
        controller=psutil.Process(sequence_guard['controller_pid'])
        sequence_live=controller.is_running() and abs(controller.create_time()-sequence_guard['controller_created_at'])<.01 and 'flowscope.sequence_causal_focus_runner' in controller.cmdline()
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):sequence_live=False
    sequence_result=read_json(RESEARCH/'sequence_causal_focus_development.json',{})
    sequence_audit=read_json(RESEARCH/'sequence_causal_focus_validation.json',{})
    sequence_plan=RESEARCH/'sequence_causal_focus_plan.json'
    candidate=None
    if sequence_result.get('eligible_weights'):
        weight=sequence_result['eligible_weights'][0]
        candidate={'weight':weight}
        for role in ['validation','order_validation']:
            row=read_json(ARTIFACTS/'runs'/f'sequence_causal-v1-{role}-causal16-w{weight}-42'/'run.json',{})
            candidate[role]=row.get('metrics',{}).get('macro_f1')
    result['sequence_context_focus']={'progress':read_json(RESEARCH/'sequence_causal_focus_progress.json',{}),
        'controller_live':sequence_live,'result':sequence_result,'selected_candidate':candidate,
        'independently_verified':bool(sequence_audit.get('passed') and sequence_plan.exists() and sequence_audit.get('plan_sha256')==sha256(sequence_plan)),
        'confirmation':read_json(RESEARCH/'sequence_confirmation_development.json',{}),
        'confirmation_independently_verified':read_json(RESEARCH/'sequence_confirmation_validation.json',{}).get('passed',False),
        'scope':'Original-file-order causal context; separately reported from pointwise input studies.'}
    result['sequence_distillation_focus']={'progress':read_json(RESEARCH/'sequence_distillation_focus_progress.json',{}),
        'result':read_json(RESEARCH/'sequence_distillation_focus_development.json',{}),
        'independently_verified':read_json(RESEARCH/'sequence_distillation_focus_validation.json',{}).get('passed',False)}
    result['robust_hierarchy_focus']={
        'result':read_json(RESEARCH/'robust_hierarchy_focus_development.json',{}),
        'independently_verified':read_json(RESEARCH/'robust_hierarchy_focus_validation.json',{}).get('passed',False),
        'final_progress':read_json(RESEARCH/'robust_hierarchy_final_progress.json',{}),
        'official_result':read_json(RESEARCH/'robust_hierarchy_final_official_confirmation.json',{}),
        'official_independently_verified':read_json(RESEARCH/'robust_hierarchy_final_official_validation.json',{}).get('passed',False)}
    result['tcp_precision_focus']={'result':read_json(RESEARCH/'tcp_precision_focus_development.json',{}),
        'independently_verified':read_json(RESEARCH/'tcp_precision_focus_validation.json',{}).get('passed',False)}
    for name in ['hierarchy_oof_focus','hierarchy_decoder_fusion_focus']:
        result[name]={'progress':read_json(RESEARCH/(name+'_progress.json'),{}),
            'result':read_json(RESEARCH/(name+'_development.json'),{}),
            'independently_verified':read_json(RESEARCH/(name+'_validation.json'),{}).get('passed',False)}
    for name in ['weak_hierarchy_decoder_focus','weak_hierarchy_fusion_focus','weak_hierarchy_fusion_refinement','weak_hierarchy_confirmation']:
        result[name]={'progress':read_json(RESEARCH/(name+'_progress.json'),{}),'result':read_json(RESEARCH/(name+'_development.json'),{}),
            'independently_verified':read_json(RESEARCH/(name+'_validation.json'),{}).get('passed',False)}
    portable=read_json(RESEARCH/'portable_ordered_validation.json',{})
    result['complete_inference_packages']=[v['run_id'] for v in portable.get('checks',[])] if portable.get('passed') and portable.get('adapter_sha256')==sha256(ROOT/'flowscope/portable_ordered.py') else []
    result['weak_hierarchy_final']={'progress':read_json(RESEARCH/'weak_hierarchy_final_progress.json',{}),
        'chain':read_json(RESEARCH/'weak_hierarchy_final_chain_progress.json',{}),'official_result':read_json(RESEARCH/'weak_hierarchy_final_official_confirmation.json',{}),
        'official_independently_verified':read_json(RESEARCH/'weak_hierarchy_final_official_validation.json',{}).get('passed',False)}
    latest=read_json(RESEARCH/'evidence.json',{}).get('latest_weak_research_rounds',{})
    result['verified_pointwise_count']=latest.get('unsw_verified_weak_recipes',0)
    result['verified_ordered_count']=latest.get('ordered_context_verified_recipes',24)
    raw_progress=read_json(RESEARCH/'sequence_raw_feature_focus_progress.json',{})
    try:
        worker=psutil.Process(raw_progress['pid']);raw_live=worker.is_running() and abs(worker.create_time()-raw_progress['process_created_at'])<.01 and 'flowscope.sequence_raw_feature_runner' in worker.cmdline()
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):raw_live=False
    raw_plan=RESEARCH/'sequence_raw_feature_focus_plan.json';raw_audit=read_json(RESEARCH/'sequence_raw_feature_focus_validation.json',{})
    result['raw_sequence_focus']={'progress':raw_progress,'controller_live':raw_live,'result':read_json(RESEARCH/'sequence_raw_feature_focus_development.json',{}),
        'independently_verified':bool(raw_audit.get('passed') and raw_plan.exists() and raw_audit.get('plan_sha256')==sha256(raw_plan))}
    tcn_progress=read_json(RESEARCH/'sequence_tcn_focus_progress.json',{})
    try:
        worker=psutil.Process(tcn_progress['pid']);tcn_live=worker.is_running() and abs(worker.create_time()-tcn_progress['process_created_at'])<.01 and 'flowscope.sequence_tcn_runner' in worker.cmdline()
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):tcn_live=False
    tcn_plan=RESEARCH/'sequence_tcn_focus_plan.json';tcn_audit=read_json(RESEARCH/'sequence_tcn_focus_validation.json',{})
    result['tcn_sequence_focus']={'progress':tcn_progress,'controller_live':tcn_live,'chain':read_json(RESEARCH/'sequence_tcn_focus_chain_progress.json',{}),'result':read_json(RESEARCH/'sequence_tcn_focus_development.json',{}),
        'independently_verified':bool(tcn_audit.get('passed') and tcn_plan.exists() and tcn_audit.get('plan_sha256')==sha256(tcn_plan))}
    hybrid_progress=read_json(RESEARCH/'sequence_hybrid_focus_progress.json',{})
    try:
        worker=psutil.Process(hybrid_progress['pid']);hybrid_live=worker.is_running() and abs(worker.create_time()-hybrid_progress['process_created_at'])<.01 and 'flowscope.sequence_hybrid_runner' in worker.cmdline()
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):hybrid_live=False
    hybrid_plan=RESEARCH/'sequence_hybrid_focus_plan.json';hybrid_audit=read_json(RESEARCH/'sequence_hybrid_focus_validation.json',{})
    result['hybrid_sequence_focus']={'progress':hybrid_progress,'controller_live':hybrid_live,'chain':read_json(RESEARCH/'sequence_hybrid_focus_chain_progress.json',{}),'result':read_json(RESEARCH/'sequence_hybrid_focus_development.json',{}),
        'independently_verified':bool(hybrid_audit.get('passed') and hybrid_plan.exists() and hybrid_audit.get('plan_sha256')==sha256(hybrid_plan))}
    for label,name,module,expected in [('joint_sequence_focus','sequence_joint_focus','flowscope.sequence_joint_runner',12),('markov_sequence_focus','sequence_markov_focus','flowscope.sequence_markov_runner',18)]:
        stage=read_json(RESEARCH/(name+'_progress.json'),{});live=False
        try:
            worker=psutil.Process(stage['pid']);live=worker.is_running() and abs(worker.create_time()-stage['process_created_at'])<.01 and module in worker.cmdline()
        except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):pass
        plan=RESEARCH/(name+'_plan.json');audit=read_json(RESEARCH/(name+'_validation.json'),{});study=read_json(RESEARCH/(name+'_development.json'),{})
        result[label]={'progress':stage,'controller_live':live,'chain':read_json(RESEARCH/(name+'_chain_progress.json'),{}),'result':study,
            'independently_verified':bool(audit.get('passed') and plan.exists() and audit.get('plan_sha256')==study.get('plan_sha256')==sha256(plan) and len(audit.get('checks',[]))==expected)}
    return result


def summary():
    # Large per-run ROC/PR arrays stay on disk between unchanged dashboard polls.
    # Cache identity includes every source record and every displayed progress file.
    with _SUMMARY_LOCK:
        signature=_state_signature()
        if _MEMORY_CACHE.get('signature')==signature:return _with_tabm_live(_MEMORY_CACHE['payload'])
        try:cached=read_json(_CACHE_PATH,{})
        except (ValueError,OSError):cached={}
        if cached.get('signature')==signature and cached.get('source_sha256')==_SOURCE_SHA256:
            _MEMORY_CACHE.update(cached);return _with_tabm_live(cached['payload'])
        payload=_summary_uncached()
        if _state_signature()==signature:
            cached={'signature':signature,'source_sha256':_SOURCE_SHA256,'payload':payload};_MEMORY_CACHE.update(cached)
            temporary=_CACHE_PATH.with_name(_CACHE_PATH.name+'.'+uuid.uuid4().hex[:8]+'.partial')
            try:write_json(temporary,cached);temporary.replace(_CACHE_PATH)
            except OSError:pass
            finally:temporary.unlink(missing_ok=True)
        return _with_tabm_live(payload)
