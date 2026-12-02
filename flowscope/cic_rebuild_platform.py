"""Read-only, process-checked progress of original CIC data reconstruction."""
from pathlib import Path
import psutil
from .paths import ARTIFACTS, DATA, ROOT, RESEARCH
from .io import read_json, sha256


def published_connection_study():
    result_path = RESEARCH / 'cic_conn5tuple_full_refit_20261202_confirmation.json'
    proof = read_json(RESEARCH / 'cic_conn5tuple_full_refit_20261202_validation.json', {})
    if not (proof.get('passed') and result_path.is_file() and proof.get('result_sha256') == sha256(result_path)):
        return None
    result = read_json(result_path)
    return {
        'mean': result['mean_macro_f1'], 'reference': result['reference_macro_f1'],
        'ci95': result['paired_seed_ci95'], 'partitions': result['test_evaluations'],
        'source': 'https://www.mdpi.com/2079-9292/15/18/4074',
        'records': [dict(seed=row['seed'], test_rows=row['rows'], macro_f1=row['metrics']['macro_f1'],
                         reference_macro_f1=row['reference_macro_f1'], u2r_f1=row['metrics']['u2r_f1'])
                    for row in result['runs']],
    }


def process_live(progress, script, *, child=False):
    try:
        worker = psutil.Process(progress['pid'])
        processes = [worker, *worker.parents()] if child else [worker]
        return (worker.is_running() and abs(worker.create_time()-progress['process_created_at']) < .01
                and Path(worker.cwd()).resolve() == ROOT.resolve()
                and any(arg.endswith(script) for process in processes for arg in process.cmdline()))
    except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError):
        return False


def benchmark_results():
    """Display saved metrics only when their split and independent check are linked."""
    path = RESEARCH/'cic_rebuilt_protocol_audit_20261126.json'
    audit = read_json(path, {})
    output = {'split_audit': None, 'validation': None, 'specialists': None, 'web_development': None, 'purged_split': None,
              'flow_profile': None, 'anchored_fusion': None, 'weak_class_comparison': None, 'seed_instability': None,
              'heldout': None, 'xss_confirmation': None, 'published_connection_study': published_connection_study()}
    if not audit.get('passed'):
        return output
    output['split_audit'] = {
        'rows': audit['rows'], 'paper_rows': audit['paper_rows'], 'feature_count': len(audit['feature_names']),
        'paper_features': audit['paper_features'], 'paper_test_class_counts': audit['paper_test_class_counts'],
        'common_test_rows': audit['common_test_rows_between_candidates'],
        'candidates': {name: {key: candidate[key] for key in ('status', 'rows', 'exact_paper_test_support_match',
                                'paper_test_label_count_deltas') if key in candidate}
                       for name, candidate in audit['split_candidates'].items()}
    }
    parquet = read_json(RESEARCH/'cic_rebuild_parquet_20261128_validation.json', {})
    flow_table = DATA/'processed/cic2017-author-rebuild-v1/rows.parquet'
    if (parquet.get('passed') and parquet.get('source_csv_sha256') == audit.get('flow_table_sha256')
            and parquet.get('independently_compared_rows') == audit['rows'] and flow_table.is_file()
            and parquet.get('parquet_bytes') == flow_table.stat().st_size):
        output['flow_profile'] = {key: parquet[key] for key in ('rows', 'parquet_bytes', 'protocol_counts',
                                  'top_destination_ports', 'flows_by_utc_hour')}
    purged = read_json(RESEARCH/'cic_rebuild_purged_split_20261127.json', {})
    fine = audit['split_candidates'].get('repository_fine_stratification', {})
    if (purged.get('passed') and purged.get('official_reconstruction_split_sha256') == fine.get('indices_sha256')
            and purged.get('identical_test_membership') and not any(purged['remaining_cross_role_raw_feature_groups'].values())):
        output['purged_split'] = purged['row_counts']
    web_proof = read_json(RESEARCH/'cic_web_development_independent_validation_20261128.json', {})
    gate_path = RESEARCH/'cic_web_detection_gate_20261127_fit.json'
    subtypes_path = RESEARCH/'cic_web_subtypes_20261127_development.json'
    if (web_proof.get('passed') and web_proof.get('new_official_test_evaluations') == 0
            and gate_path.is_file() and subtypes_path.is_file()
            and web_proof.get('gate_result_sha256') == sha256(gate_path)
            and web_proof.get('subtypes_result_sha256') == sha256(subtypes_path)):
        output['web_development'] = {key: web_proof[key] for key in ('gate', 'conditional_subtypes')}
    result_path = RESEARCH/'cic_author_vote_validation_20261126.json'
    result = read_json(result_path, {})
    proof = read_json(RESEARCH/'cic_author_vote_independent_validation_20261126.json', {})
    plan_path = RESEARCH/'cic_author_vote_validation_20261126_plan.json'
    plan = read_json(plan_path, {})
    if not (result.get('passed') and proof.get('passed') and proof.get('result_sha256') == sha256(result_path)
            and plan and plan.get('audit_sha256') == sha256(path) and result.get('plan_sha256') == sha256(plan_path)
            and result.get('evaluation') == 'development_validation' and result.get('new_official_test_evaluations') == 0):
        return output
    metrics = result['voting_metrics']
    assert abs(proof['validation_macro_f1'] - metrics['macro_f1']) <= 1e-13
    output['validation'] = {
        'split_scheme': result['split_scheme'], 'train_rows': result['train_rows'], 'validation_rows': result['validation_rows'],
        'macro_f1': metrics['macro_f1'], 'per_class': sorted(metrics['per_class'], key=lambda row:row['f1']),
        'members': [{'id':row['id'], 'macro_f1':row['metrics']['macro_f1'], 'train_seconds':row['train_seconds']}
                    for row in result['members']]
    }
    anchored_path = RESEARCH/'cic_lightgbm_anchored_vote_20261128_development.json'
    anchored_plan_path = RESEARCH/'cic_lightgbm_anchored_vote_20261128_plan.json'
    anchored = read_json(anchored_path, {})
    anchored_plan = read_json(anchored_plan_path, {})
    anchored_proof = read_json(RESEARCH/'cic_lightgbm_anchored_vote_20261128_validation.json', {})
    if (anchored.get('passed') and anchored_proof.get('passed') and anchored.get('new_official_test_evaluations') == 0
            and anchored_proof.get('result_sha256') == sha256(anchored_path)
            and anchored_plan.get('original_result_sha256') == sha256(result_path)
            and anchored.get('plan_sha256') == sha256(anchored_plan_path)):
        output['anchored_fusion'] = [{'id':name, 'macro_f1':case['metrics']['macro_f1'], 'eligible':case['eligible'],
                                      'macro_delta':case['macro_delta'], 'benign_fpr_delta':case['benign_fpr_delta']}
                                     for name, case in anchored['cases'].items()]
        candidate_f1 = anchored['cases']['protect_sparse_web']['metrics']['by_class']
        lightgbm_f1 = anchored['control']['by_class']
        focused = {'Bot', 'Web Attack Brute Force', 'Web Attack XSS', 'Web Attack Sql Injection', 'Infiltration', 'Heartbleed'}
        output['weak_class_comparison'] = [
            {'class':row['class'], 'support':row['support'], 'equal_vote':row['f1'],
             'lightgbm':lightgbm_f1[row['class']], 'anchored':candidate_f1[row['class']]}
            for row in metrics['per_class'] if row['class'] in focused
        ]
    hold = read_json(RESEARCH/'cic_heldout_instability_hold_20261128.json', {})
    if hold.get('passed') and hold.get('training_jobs_preserved') and hold.get('new_test_scores') == 0:
        output['seed_instability'] = {'seed':hold['affected_seed'], 'macro_f1':hold['macro_f1'], 'normal_fpr':hold['benign_fpr']}
        recovery = read_json(RESEARCH/'cic_lgb_2025_inference_recovery_20261128.json', {})
        if recovery.get('passed') and recovery.get('hold_sha256') == sha256(RESEARCH/'cic_heldout_instability_hold_20261128.json'):
            output['seed_instability']['recovery'] = {'rounds':recovery['retained_rounds'], **recovery['truncated']}
    heldout_path = RESEARCH/'cic_guarded_first_heldout_20261128.json'
    heldout = read_json(heldout_path, {})
    final_proof = read_json(RESEARCH/'cic_guarded_first_heldout_20261128_independent_validation.json', {})
    freeze_path = RESEARCH/'freezes/cic2017-rebuilt-guarded-20261128.json'
    freeze = read_json(freeze_path, {})
    if (heldout.get('passed') and final_proof.get('passed') and final_proof.get('result_sha256') == sha256(heldout_path)
            and freeze.get('reconstruction_audit_sha256') == sha256(path)
            and heldout.get('freeze_sha256') == final_proof.get('freeze_sha256') == sha256(freeze_path)):
        records = [dict(seed=row['seed'], candidate=row['results']['candidate']['metrics']['macro_f1'],
                        equal_vote=row['results']['guarded_equal_vote']['metrics']['macro_f1'],
                        equal_vote_paired_ci95=row['paired_intervals']['guarded_equal_vote']['ci95']) for row in heldout['by_seed']]
        output['heldout'] = dict(records=records, rows=heldout['test_rows'], evaluated=heldout['heldout_evaluations'],
                                 candidate_mean=heldout['mean_macro_f1'], candidate_sd=heldout['sample_std_macro_f1'],
                                 equal_vote_mean=sum(record['equal_vote'] for record in records)/len(records),
                                 paper_macro_f1=freeze['published_macro_f1'], exact_paper_test_rows_verified=heldout['exact_paper_test_rows_verified'])
        from .cic_vote_inference import BOT_PROOF, BOT_RESULT, verified_bot_scope
        if verified_bot_scope() is not None:
            bot=read_json(BOT_RESULT)
            bot_proof=read_json(BOT_PROOF)
            output['bot_confirmation'] = dict(rows=bot['test_rows'], evaluated=bot['new_heldout_scores'],
                                              mean=bot['mean_macro_f1'], sd=bot['sample_std_macro_f1'],
                                              ci95=bot_proof['paired_ci95']['guarded_equal_vote'],
                                              records=[dict(seed=row['seed'], macro_f1=row['metrics']['macro_f1'],
                                                            bot_f1_gain=row['differences']['bot_f1'],
                                                            fpr_change=row['differences']['false_positive_rate'],
                                                            changed_rows=row['changed_rows']) for row in bot['runs']])
    xss_path = RESEARCH / 'cic_joint_port_shape_20261201_confirmation.json'
    xss = read_json(xss_path, {})
    xss_proof = read_json(RESEARCH / 'cic_joint_port_shape_20261201_confirmation_validation.json', {})
    xss_freeze = RESEARCH / 'freezes/cic_joint_port_shape_20261201_confirmation.json'
    if (xss.get('passed') and xss_proof.get('passed') and xss_freeze.is_file()
            and xss_proof.get('result_sha256') == sha256(xss_path)
            and xss.get('freeze_sha256') == xss_proof.get('freeze_sha256') == sha256(xss_freeze)):
        output['xss_confirmation'] = dict(
            rows=xss['test_rows'], evaluated=xss['new_heldout_scores'], baseline=xss_proof['baseline_macro_f1'],
            mean=xss['mean_macro_f1'], ci95=xss_proof['paired_ci95']['project_bot_equal'],
            records=[dict(seed=row['seed'], macro_f1=row['candidate']['macro_f1'], baseline=row['baseline']['macro_f1'],
                          xss_f1_gain=row['xss_gain'], changed_rows=row['changed']) for row in xss['runs']])
    specialist_path = RESEARCH/'cic_rare_specialists_20261127_development.json'
    specialist = read_json(specialist_path, {})
    specialist_proof = read_json(RESEARCH/'cic_rare_specialists_independent_validation_20261127.json', {})
    inputs_path = RESEARCH/'cic_rare_specialists_20261127_inputs.json'
    inputs = read_json(inputs_path, {})
    if (specialist.get('passed') and specialist_proof.get('passed')
            and specialist_proof.get('result_sha256') == sha256(specialist_path)
            and inputs.get('baseline_result_sha256') == sha256(result_path)
            and specialist.get('input_freeze_sha256') == sha256(inputs_path)
            and specialist.get('new_official_test_evaluations') == 0):
        output['specialists'] = [
            {'id':name, 'macro_f1':outcome['metrics']['macro_f1'], **outcome['gate']}
            for name, outcome in specialist['development_outcomes'].items()]
    return output

def summary():
    transports = (
        ('cic_pcap_acquisition_20261127_v4', 'acquire_cic_pcaps_v4_20261127.py'),
        ('cic_pcap_acquisition_20261126_v3', 'acquire_cic_pcaps_v3_20261126.py'),
        ('cic_pcap_acquisition_20261125_v2', 'acquire_cic_pcaps_v2_20261125.py'),
        ('cic_pcap_acquisition_20261125', 'acquire_cic_pcaps_20261125.py'),
    )
    match = next(((name, script) for name, script in transports if (RESEARCH/(name+'_plan.json')).exists()
                  and ((RESEARCH/(name+'_progress.json')).exists() or (RESEARCH/(name+'_validation.json')).exists())), None)
    if match is None:return {'status':'not_started','files':[]}
    name, script = match
    plan_path=RESEARCH/(name+'_plan.json');plan=read_json(plan_path,{})
    if not plan:return {'status':'not_started','files':[]}
    progress=read_json(RESEARCH/(name+'_progress.json'),{});validation=read_json(RESEARCH/(name+'_validation.json'),{})
    source=ROOT/'scripts'/script;source_matches=source.is_file() and sha256(source)==plan.get('source_sha256')
    live=process_live(progress,script)
    verified=bool(validation.get('passed') and validation.get('plan_sha256')==sha256(plan_path))
    validated={Path(x['path']).name:x for x in validation.get('files',[])};files=[]
    for item in plan['files']:
        state=progress.get('files',{}).get(item['name'],{});record=validated.get(item['name'],{});path=Path(plan['target'])/item['name']
        stage_verified=source_matches and state.get('status')=='verified' and state.get('sha256')==item['sha256']
        receipt_verified=verified and record.get('sha256')==item['sha256'] and record.get('bytes')==item['bytes']
        valid=bool((stage_verified or receipt_verified) and path.is_file() and path.stat().st_size==item['bytes'])
        files.append({'name':item['name'],'expected_bytes':item['bytes'],'received_bytes':item['bytes'] if valid else min(state.get('received_bytes',0),item['bytes']),'status':'verified' if valid else state.get('status','queued'),'sha256':item['sha256'],'independently_hash_verified':valid})
    complete=verified and all(item['independently_hash_verified'] for item in files)
    failed=any(item['status']=='failed' for item in files)
    rebuild = read_json(RESEARCH/'cic_capture_rebuild_20261125_progress.json', {})
    audit = read_json(RESEARCH/'cic_protocol_audit_chain_20261126.json', {})
    pilot = read_json(RESEARCH/'cic_protocol_audit_preflight_20261126.json', {})
    rebuild_plan = RESEARCH/'cic_capture_rebuild_20261125_plan.json'
    finished = []
    if rebuild_plan.is_file():
        digest = sha256(rebuild_plan)
        for item in plan['files']:
            receipt = read_json(DATA/'processed/cic2017-author-rebuild-v1'/Path(item['name']).stem/'manifest.json', {})
            if receipt.get('passed') and receipt.get('plan_sha256') == digest and receipt.get('input_sha256') == item['sha256']:
                finished.append(receipt['rows'])
    rebuild_status = rebuild.get('status', 'not_started')
    if rebuild_status in {'extracting_capture', 'waiting_for_verified_capture'} and not process_live(rebuild, 'run_cic_capture_rebuild_20261125.py'):
        rebuild_status = 'interrupted'
    audit_status = audit.get('status', 'not_started')
    if audit_status in {'waiting_for_rebuild', 'auditing_split'} and not process_live(audit, 'run_cic_protocol_after_rebuild_20261126.py'):
        audit_status = 'rebuild_incomplete'
    baseline_chain = read_json(RESEARCH/'cic_author_vote_chain_20261126.json', {})
    baseline = read_json(RESEARCH/'cic_author_vote_validation_20261126_progress.json', {})
    baseline_status = baseline_chain.get('status', 'not_started')
    benchmark = benchmark_results()
    if baseline_status in {'waiting_for_split_audit', 'running_validation'} and not process_live(baseline_chain, 'run_cic_author_vote_chain_20261126.py'):
        baseline_status = 'interrupted'
    if baseline_status == 'complete' and benchmark['validation'] is None:
        baseline_status = 'checking_validation'
    specialists_chain = read_json(RESEARCH/'cic_rare_specialists_chain_20261127.json', {})
    specialists_status = specialists_chain.get('status', 'not_started')
    if specialists_status in {'waiting_for_audited_baseline', 'training_development_specialists'} and not process_live(
            specialists_chain, 'run_cic_rare_specialists_chain_20261127.py'):
        specialists_status = 'interrupted'
    if specialists_status == 'complete' and benchmark['specialists'] is None:
        specialist_audit = read_json(RESEARCH/'cic_rare_specialists_audit_chain_20261127.json', {})
        specialists_status = 'audit_failed' if specialist_audit.get('passed') is False else 'checking_validation'
    preparation = {'status': rebuild_status, 'completed_files': len(finished), 'completed_rows': sum(finished),
                   'current_file': rebuild.get('current_file') if rebuild_status == 'extracting_capture' else None,
                   'audit_status': audit_status, 'baseline_status': baseline_status,
                   'baseline_completed_members': baseline.get('completed_members', 0),
                   'baseline_active_member': baseline.get('member') if baseline.get('status') == 'fitting_voting_member' else None,
                   'baseline_validation_macro_f1': benchmark['validation']['macro_f1'] if benchmark['validation'] else None,
                   'specialists_status': specialists_status,
                   'pilot_features': len(pilot.get('features', [])) if pilot.get('passed') else None}
    repeat_dir = ARTIFACTS/'benchmarks/cic2017-source-rebuild-v1/anchored-vote-seed-repeats'
    preparation['seed_repeats'] = []
    for seed in (2025, 2026):
        folder = repeat_dir/f'seed-{seed}'
        current = read_json(folder/'progress.json', {})
        if current and current.get('status') != 'complete' and process_live(current, 'repeat_cic_anchored_vote_20261128.py', child=True):
            preparation['seed_repeats'].append({'seed':seed, 'active_member':current.get('member')})
    packet_progress = read_json(RESEARCH/'cic_author_packet_cache_progress_20261127.json', {})
    flow_progress = read_json(RESEARCH/'cic_capture_cache_recovery_20261127_progress.json', {})
    if 0 < packet_progress.get('total_chunks', 0) and len(finished) < len(plan['files']):
        preparation['packet_recovery'] = {
            'completed_chunks': packet_progress['completed_chunks'], 'total_chunks': packet_progress['total_chunks'],
            'decoded_packets': packet_progress['emitted_packets'],
            'aggregated_chunks': flow_progress.get('completed_chunks'), 'flow_status': flow_progress.get('status')}
    completed_fits = 3 if benchmark['validation'] else baseline.get('completed_members', 0)
    if benchmark['specialists'] is not None:
        completed_fits += 2
    return {'status':'complete' if complete else 'partial_failure' if failed else 'downloading' if live else 'saved', 'controller_live':live,
        'phase':'原始流量包下载与身份校验','files':files,'total_bytes':plan['total_bytes'],'received_bytes':sum(x['received_bytes'] for x in files),'verified_files':sum(x['independently_hash_verified'] for x in files),
        'plan_sha256':sha256(plan_path),'full_identity_verified':complete,'updated_at':progress.get('updated_at'),'source_url':plan['official_dataset_page'],
        'reconstruction': preparation, 'benchmark':benchmark, 'next_step':'重建完整流量特征表后，核对十五类样本数和两种分层划分。',
        'new_model_fits':completed_fits,'new_official_test_evaluations':0,
        'heldout_reconstruction_evaluations':benchmark['heldout']['evaluated'] if benchmark['heldout'] else 0}
