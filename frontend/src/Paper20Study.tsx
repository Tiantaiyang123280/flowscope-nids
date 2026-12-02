import {useEffect,useState} from 'react';
import CIC20Detection from './CIC20Detection';

const base='/api/benchmarks/nf-cic2018-paper20';
const score=(v:any)=>v==null?'—':Number(v).toFixed(6);
const percent=(v:any)=>v==null?'—':(Number(v)*100).toFixed(3)+'%';
const orderedStudies: Record<string,string> = {
  ordered_alerts:'近邻告警', normal_fingerprints:'正常指纹过滤',
  wilson_alerts:'近邻告警率下界', response_alerts:'双向包确认', shape_veto:'正常流量形态过滤',
  endpoint_history:'目的端点历史', distinct_peers:'不同来源告警',
};
type OrderedAlertStudy = {
  id:string; screened:number; eligible:boolean;
  gain:{macro:number; infiltration:number; fpr:number};
};
type OrderedAlertTest = {
  seed:number; original_macro_f1:number; macro_f1:number;
  infiltration_before:number; infiltration_after:number;
  false_positive_before:number; false_positive_after:number;
};
const names:any={normal_service_density:'正常通信与服务统计',pair_novelty:'正常通信对支持集',service_density_without_ip:'无IP服务统计',numeric_copula_extra_trees:'正常流量与列置换对照',released_graphids_checkpoint_cpu:'作者权重CPU回放',normal_response_density:'正常请求响应密度',normal_density_veto:'正常证据误报抑制',isolation_normal_density_fusion:'孤立森林与正常证据融合'};
function name(r:any){
 if(r.model==='short_probe_gated_isolation')return `短流量与服务条件融合 · ${r.probe_gate} · w=${r.isolation_weight}`;
 if(r.model==='conditional_probe_offset')return `局部分数调整 · ${r.probe_gate} · +${r.score_offset}`;
 if(r.model==='normal_neural_contrast')return `正常流量MLP · ${r.representation==='raw'?'49':'245'}维 · ${r.neural_scale} · w=${r.neural_weight}`;
 if(r.model==='normal_denoising_reconstruction')return `正常去噪自编码器 · ${r.representation==='raw'?'49':'245'}维 · ${r.neural_scale} · w=${r.neural_weight}`;
 return r.family==='fusion'?'冻结图与通信统计融合 · w=0.2':r.family==='graph'?'冻结图均值与原始流量 · 245维':r.family==='statistics'?'冻结正常通信与服务统计':r.family==='reference'?'冻结作者权重CPU回放':r.model==='normal_isolation'||r.model==='normal_isolation_fusion'?`正常孤立森林 · ${r.representation==='raw'?'49':'245'}维${r.isolation_weight==null?'':` · w=${r.isolation_weight}`}`:r.model==='dns_gated_density_fusion'?`DNS请求响应密度融合 · ${r.identity} · w=${r.density_weight}`:r.model==='service_conditional_graph_context'?`服务关系图 · ${r.feature_count}维 · w=${r.statistic_weight}`:r.model==='graph_copula_fusion'?`${r.base_family==='expanded'?'扩样':'原始'}图与数值模型融合 · w=${r.copula_weight}`:r.model==='service_conditional_specialist'?`服务内流量学习 · ${r.kind==='semantic'?'65':'49'}维`:r.model==='service_conditional_graph_fusion'?`服务内流量与图融合 · ${r.kind==='semantic'?'65':'49'}维 · w=${r.conditional_weight}`:r.model==='scaled_normal_graph_fusion'?`扩样${r.sample_size?.toLocaleString()} · ${r.graph_scale==='percentile'?'百分位':'原始'}图融合 · w=${r.statistic_weight}`:r.model==='graph_rank_fusion'?`${r.graph_scale==='percentile'?'百分位':'原始'}图融合 · w=${r.statistic_weight}`:r.model==='graph_statistical_fusion'?`图与通信统计融合 · w=${r.statistic_weight}`:r.representation==='mean_flow'?'图均值与原始流量 · 245维':r.representation==='moments_degree_flow'?'图均值、标准差与度 · 445维':names[r.model]||r.model}
function useResource(path:string,interval=0){const[d,setD]=useState<any>(null);const[e,setE]=useState('');useEffect(()=>{let active=true;const load=()=>fetch(path).then(r=>{if(!r.ok)throw new Error(`HTTP ${r.status}`);return r.json()}).then(v=>{if(active){setD(v);setE('')}}).catch(x=>{if(active)setE(String(x.message))});load();const t=interval?setInterval(load,interval):null;return()=>{active=false;if(t)clearInterval(t)}},[path,interval]);return{data:d,error:e}}

export default function Paper20Study({Panel,Confusion,TablePager,Chart}:any){
 const study=useResource(base,10000);const d=study.data;const runs:any[]=d?.runs||[];
 const[selected,setSelected]=useState(''),[page,setPage]=useState(0),[rowPage,setRowPage]=useState(0);
 const active=runs.find(r=>r.id===selected)||runs.find(r=>r.family==='fusion'&&r.seed===42)||runs.find(r=>r.model==='graph_statistical_fusion'&&r.seed===42&&r.statistic_weight===d?.fusion_confirmation?.selected_statistic_weight)||runs.find(r=>r.representation)||d?.reference_seed42||runs[0];
 const rows=useResource(active?`${base}/runs/${active.id}/predictions?offset=${rowPage*10}&limit=10`:'/api/health');
 if(study.error)return <Panel title="CIC2018论文抽样协议"><p className="notice danger">{study.error}</p></Panel>;
 if(!d?.sampled_rows)return null;
 const progress=d.graph_progress||{};
 const followups=[{title:'同服务通信图',result:d.context_confirmation,verified:d.context_models_verified},{title:'正常请求响应密度',result:d.dns_density_confirmation,verified:d.dns_density_models_verified},{title:'正常证据误报抑制',result:d.density_veto_confirmation,verified:d.density_veto_models_verified},{title:'正常孤立森林',result:d.isolation_confirmation,verified:d.isolation_models_verified},{title:'孤立森林与正常证据融合',result:d.isolation_density_confirmation,verified:d.isolation_density_models_verified},{title:'短流量与服务条件融合',result:d.probe_gating_confirmation,verified:d.probe_gating_models_verified},{title:'局部分数调整筛选',result:d.probe_offsets_confirmation,verified:d.probe_offsets_models_verified},{title:'固定局部调整消融确认',result:{...d.probe_offset_ablation,validation_recipes:d.probe_offset_ablation?.new_validation_recipes},verified:d.probe_offsets_models_verified},{title:'正常流量MLP对照',result:d.neural_contrast_confirmation,verified:d.neural_contrast_models_verified},{title:'正常去噪重构对照',result:d.denoising_confirmation,verified:d.denoising_models_verified}].filter(s=>s.result?.validation_recipes);
 return <section id="paper20-study"><Panel title="CIC2018-v3 · 论文20%抽样协议" subtitle={`${d.sampled_rows.toLocaleString()} 条流量 · 正常流训练 · Benign / Attack 二分类`}>
  <div className="result-metrics"><div><span>图与统计融合 · 三种子验证均值</span><strong>{score(d.fusion_confirmation?.project_mean_macro_f1)}</strong><small>± {score(d.fusion_confirmation?.project_sample_std_macro_f1)}</small></div><div><span>作者权重回放 · 种子42验证</span><strong>{score(d.reference_seed42?.metrics.macro_f1)}</strong></div><div><span>已保存实验记录</span><strong>{runs.length}</strong></div></div>
  <p className="helper">{d.protocol_description} 三种子为42、2025、2026，另记录作者默认种子24。作者权重按原缩放器与源码算子在CPU回放。每条记录标明验证或冻结测试用途。</p>
  {d.test_confirmation?.status==='complete'?<p className="notice"><span>冻结融合模型三种子测试 Macro-F1：<strong>{score(d.test_confirmation.primary_mean_macro_f1)} ± {score(d.test_confirmation.primary_sample_std_macro_f1)}</strong> · 第{d.test_confirmation.test_evaluation_rounds}轮 · 共{d.test_confirmation.registered_metric_records}条预登记评分。</span></p>:<p className="helper">冻结测试：{d.test_progress?.status||'尚未评分'}。</p>}
  {d.fixed_partition_repeat && <details>
    <summary>同一批测试流量的三种子复核</summary>
    <p className="helper">固定原划分。{d.fixed_partition_repeat.test_rows.toLocaleString()} 条测试流 · 复用种子 42 · 新增 {d.fixed_partition_repeat.new_test_evaluations} 项评分。</p>
    <div className="comparison-summary">
      <span>项目均值 <strong>{score(d.fixed_partition_repeat.mean_macro_f1)}</strong></span>
      <span>作者公开权重 <strong>{score(d.fixed_partition_repeat.matched_author_checkpoint_macro_f1)}</strong></span>
      <span>配对 95% 增益 <strong>{d.fixed_partition_repeat.paired_ci95.map(score).join(' 至 ')}</strong></span>
    </div>
    <div className="table-wrap"><table><thead><tr><th>训练种子</th><th>Macro-F1</th></tr></thead>
      <tbody>{d.fixed_partition_repeat.scores.map((row: {seed: number; macro_f1: number}) => <tr key={row.seed}><td>{row.seed}</td><td>{score(row.macro_f1)}</td></tr>)}</tbody>
    </table></div>
  </details>}
  {d.ordered_alert_studies?.length > 0 && <details>
    <summary>Infiltration 漏报与误报复核</summary>
    <p className="helper">沿用公开流量顺序，通过此前的近邻告警补漏。表中数值来自种子 42 的开发筛选，晋级结论合并复验。</p>
    <div className="table-wrap"><table>
      <thead><tr><th>方法</th><th>筛选项</th><th>Macro-F1 变化</th><th>Infiltration 召回变化</th><th>正常误报率变化</th><th>晋级</th></tr></thead>
      <tbody>{d.ordered_alert_studies.map((row: OrderedAlertStudy) => <tr key={row.id}>
        <td>{orderedStudies[row.id] ?? row.id}</td><td>{row.screened}</td>
        <td>{score(row.gain.macro)}</td><td>{(row.gain.infiltration*100).toFixed(2)} 个百分点</td>
        <td>{(row.gain.fpr*100).toFixed(3)} 个百分点</td><td>{row.eligible?'通过':'未通过'}</td>
      </tr>)}</tbody>
    </table></div>
  </details>}
  {d.ordered_alert_confirmation && <details>
    <summary>补充测试 · 不同来源告警</summary>
    <p className="helper">沿用已评估过的固定划分，共 {d.ordered_alert_confirmation.test_rows.toLocaleString()} 条流量。冻结规则后新增 {d.ordered_alert_confirmation.new_test_evaluations} 项评分。</p>
    <div className="toolbar">
      <span>三种子 Macro-F1 <strong>{score(d.ordered_alert_confirmation.mean_macro_f1)}</strong></span>
      <span>相对项目原模型的配对 95% 增益 <strong>{d.ordered_alert_confirmation.paired_own_ci95.map(score).join(' 至 ')}</strong></span>
    </div>
    <div className="table-wrap"><table>
      <thead><tr><th>种子</th><th>原 Macro-F1</th><th>补充 Macro-F1</th><th>渗透攻击检出数</th><th>正常误报数</th><th>逐样本预测</th></tr></thead>
      <tbody>{d.ordered_alert_confirmation.scores.map((row:OrderedAlertTest)=><tr key={row.seed}>
        <td>{row.seed}</td><td>{score(row.original_macro_f1)}</td><td>{score(row.macro_f1)}</td>
        <td>{row.infiltration_before} → {row.infiltration_after}</td><td>{row.false_positive_before} → {row.false_positive_after}</td>
        <td><a href={`${base}/ordered-alerts/${row.seed}/export`}>下载 Parquet</a></td>
      </tr>)}</tbody>
    </table></div>
  </details>}
  <p className="helper">{d.partition_verified?'划分与缩放器逐行核验通过':'划分核验进行中'} · {d.fixed_models_verified?'固定模型完整重载核验通过':'固定模型独立重载核验进行中'}。{d.corpus_reuse}</p>
  {progress.status&&progress.status!=='complete'&&<p className="research-progress">图邻域统计研究：{({building_partition_topology:'建立分区拓扑',aggregating_partition_moments:'聚合邻域统计',fitting_graph_auxiliary_classifier:'拟合正常流量辅助分类器',verifying_cold_whole_graph_inference:'核对完整图推理'} as any)[progress.status]||progress.status} · 种子{progress.seed} · {progress.feature_count||'—'}维</p>}
  {d.graph_confirmation?.project_mean_macro_f1!=null&&<p className="helper">图均值方案三种子验证：{score(d.graph_confirmation.project_mean_macro_f1)} ± {score(d.graph_confirmation.project_sample_std_macro_f1)}；固定统计对照：{score(d.fixed_transfer?.primary_project_mean_macro_f1)}。</p>}
  {d.rank_confirmation?.status==='complete'&&<p className="helper">后续百分位开发：{d.rank_confirmation.validation_recipes}项验证，所选融合三种子 {score(d.rank_confirmation.project_mean_macro_f1)}，{d.rank_confirmation.main_freeze_eligible?'通过主模型晋级门槛':'未通过主模型晋级门槛'}。本轮未新增测试评分。</p>}
  {d.scale_confirmation?.status==='complete'?<p className="helper">正常样本扩样：{d.scale_confirmation.validation_recipes}项开发验证，三种子 Macro-F1 {score(d.scale_confirmation.project_mean_macro_f1)} ± {score(d.scale_confirmation.project_sample_std_macro_f1)}，{d.scale_confirmation.freeze_eligible?'通过晋级门槛':'未达到晋级门槛'}。{d.scale_models_verified?'19个完整模型重载已核对。':''}</p>:d.scale_progress?.status&&<p className="research-progress">正常样本扩样研究：{d.scale_controller_live?'正在运行':'查看保存进度'} · {({reading_normal_training_topology:'读取正常训练图',fitting_normal_corruption_classifier:'训练正常流辅助分类器',evaluating_whole_validation_graph:'计算开发验证图'} as any)[d.scale_progress.status]||d.scale_progress.status}{d.scale_progress.seed!=null?` · 种子${d.scale_progress.seed}`:''}{d.scale_progress.sample_size!=null?` · ${d.scale_progress.sample_size.toLocaleString()}条正常样本`:''}</p>}
  {d.copula_confirmation?.status==='complete'&&<p className="helper">图与数值模型补漏：{d.copula_confirmation.validation_recipes}项开发验证，三种子 Macro-F1 {score(d.copula_confirmation.project_mean_macro_f1)} ± {score(d.copula_confirmation.project_sample_std_macro_f1)}。渗透攻击检测率平均提升{(100*d.copula_confirmation.mean_infiltration_recall_gain).toFixed(2)}个百分点，{d.copula_confirmation.freeze_eligible?'通过晋级门槛':'未达到晋级门槛'}。</p>}
  {d.conditional_progress?.status&&<p className="research-progress">服务内流量学习：{d.conditional_controller_live?'正在运行':d.conditional_confirmation?.status==='screen_rejected'?'筛选结束':d.conditional_confirmation?.status==='complete'?'已完成':'查看保存进度'} · {({creating_service_conditioned_normal_corruption:'准备同服务正常流量',fitting_service_conditional_classifier:'训练服务内流量模型',cold_replaying_conditional_model:'重载核对验证预测',complete:'验证完成',screen_rejected:'本轮未达到渗透检测率门槛'} as any)[d.conditional_progress.status]||d.conditional_progress.status}{d.conditional_progress.seed!=null?` · 种子${d.conditional_progress.seed}`:''}</p>}
  {d.conditional_confirmation?.status==='complete'&&<p className="helper">本轮{d.conditional_confirmation.validation_recipes}项开发验证，三种子 Macro-F1 {score(d.conditional_confirmation.project_mean_macro_f1)} ± {score(d.conditional_confirmation.project_sample_std_macro_f1)}，{d.conditional_confirmation.freeze_eligible?'通过晋级门槛':'未达到晋级门槛'}。{d.conditional_models_verified?'训练采样与模型重载已核对。':''}</p>}
  {d.context_controller_live&&<p className="research-progress">服务关系图研究正在运行 · 种子{d.context_progress?.seed} · {d.context_progress?.feature_count}维</p>}
  {d.isolation_controller_live&&<p className="research-progress">正常流量孤立森林正在运行 · 种子{d.isolation_progress?.seed}</p>}
  {followups.length>0&&<details><summary>最新弱类攻关 · {followups.reduce((n,s)=>n+s.result.validation_recipes,0)}项验证</summary><p className="helper">所有方案依据开发验证筛选，本轮未新增测试评分。频数模型只拟合正常训练流量，模型重载及逐样本指标分别核验。</p><div className="table-wrap"><table><thead><tr><th>研究方案</th><th>验证项</th><th>晋级结论</th><th>独立核验</th></tr></thead><tbody>{followups.map(s=><tr key={s.title}><td>{s.title}</td><td>{s.result.validation_recipes}</td><td>{s.result.freeze_eligible?'通过':s.result.status==='screen_rejected'?'未通过':s.result.role==='supplementary_ablation_confirmation'?'仅作消融':'待确认'}</td><td>{s.verified?'已通过':'待完成'}</td></tr>)}</tbody></table></div></details>}
  {d.isolation_error_diagnosis?.groups?.['service-b8']&&<p className="notice"><span>种子42验证 · 孤立森林补漏：渗透攻击召回率从<strong>{percent(d.isolation_error_diagnosis.base_infiltration_recall)}</strong>提高至<strong>{percent(d.isolation_error_diagnosis.isolation_infiltration_recall)}</strong>，新增检出{d.isolation_error_diagnosis.groups['service-b8'].new_infiltration_true_positives.rows}条渗透攻击，同时新增{d.isolation_error_diagnosis.groups['service-b8'].new_false_positives.rows}条误报。</span></p>}
  {d.isolation_score_movement_diagnosis?.base_threshold!=null&&<p className="helper">该融合同时把阈值从{score(d.isolation_score_movement_diagnosis.base_threshold)}调整到{score(d.isolation_score_movement_diagnosis.isolation_fusion_threshold)}，新增检出包含阈值变化的影响。</p>}
  {d.probe_offset_ablation?.status==='complete'&&<p className="helper">固定局部调整的三种子消融：Macro-F1 {score(d.probe_offset_ablation.project_mean_macro_f1)} ± {score(d.probe_offset_ablation.project_sample_std_macro_f1)}，渗透召回平均增加{(100*d.probe_offset_ablation.mean_infiltration_recall_gain).toFixed(2)}个百分点；种子2026整体下降，本轮保留为消融结果。</p>}
  {d.weak_class_diagnosis?.per_attack?.length>0&&<details><summary>当前漏报集中在哪些攻击</summary><p className="helper">固定融合模型的三种子开发验证。渗透攻击占攻击漏报的99%以上，后续研究优先提高其检测率。</p><div className="table-wrap"><table><thead><tr><th>攻击</th><th>种子</th><th>样本数</th><th>检测率</th><th>漏报数</th></tr></thead><tbody>{d.weak_class_diagnosis.per_attack.filter((r:any)=>r.model_family==='frozen_fusion'&&['Infilteration','Brute_Force_-XSS','SQL_Injection'].includes(r.attack)).map((r:any)=><tr key={`${r.attack}-${r.seed}`}><td>{r.attack==='Infilteration'?'渗透攻击（Infilteration）':r.attack}</td><td>{r.seed}</td><td>{r.support.toLocaleString()}</td><td>{percent(r.predicted_attack_fraction)}</td><td>{r.missed_attacks.toLocaleString()}</td></tr>)}</tbody></table></div></details>}
  <div className="table-wrap"><table><thead><tr><th>模型</th><th>评估</th><th>种子</th><th>Macro-F1</th><th>AP</th><th>误报率</th><th>漏报</th></tr></thead><tbody>{runs.slice(page*10,(page+1)*10).map(r=><tr key={r.id} className={active?.id===r.id?'selected-row':''} onClick={()=>{setSelected(r.id);setRowPage(0)}}><td><strong>{name(r)}</strong><small className="table-sub">{r.setting==='same_grid_validation_recalibration'?'同网格验证校准':r.setting==='original_checkpoint_threshold'?'原检查点阈值':r.id}</small></td><td>{r.evaluation==='test'?'冻结测试':'开发验证'}</td><td>{r.seed}</td><td className="mono">{score(r.metrics.macro_f1)}</td><td>{score(r.metrics.pr_auc_average_precision)}</td><td>{percent(r.metrics.false_positive_rate)}</td><td>{r.metrics.confusion_matrix[1][0].toLocaleString()}</td></tr>)}</tbody></table></div>
  <TablePager total={runs.length} page={page} size={10} onChange={setPage}/>
  {active&&<><div className="section-label"><span>选择抽样协议实验</span><select aria-label="选择论文抽样实验" value={active.id} onChange={e=>{setSelected(e.target.value);setRowPage(0)}}>{runs.map(r=><option key={r.id} value={r.id}>{name(r)} · {r.evaluation==='test'?'测试':'验证'} · {r.seed} · {score(r.metrics.macro_f1)} · {r.id}</option>)}</select></div><Confusion run={active}/><div className="toolbar"><a className="button" href={`${base}/runs/${active.id}/export`}>导出该实验预测Parquet</a></div>
   <div className="table-wrap"><table><thead><tr><th>原始行位置</th><th>真实标签</th><th>模型判断</th><th>异常分数</th></tr></thead><tbody>{rows.data?.rows?.map((r:any)=><tr key={r.source_row}><td>{r.source_row}</td><td>{r.truth?'Attack':'Benign'}</td><td>{r.prediction?'Attack':'Benign'}</td><td>{Number(r.anomaly_score).toPrecision(7)}</td></tr>)}</tbody></table></div><TablePager total={rows.data?.total||0} page={rowPage} size={10} onChange={setRowPage}/>
   {active.per_attack_detection&&<details><summary>各攻击类别被判为攻击的比例</summary><div className="table-wrap"><table><thead><tr><th>原始类别</th><th>样本数</th><th>被判为攻击</th></tr></thead><tbody>{active.per_attack_detection.map((r:any)=><tr key={r.attack}><td>{r.attack}</td><td>{r.support}</td><td>{percent(r.detected_fraction)}</td></tr>)}</tbody></table></div><p className="helper">Benign行对应误报率，攻击行对应检测召回率。模型输出为二分类异常分数。</p></details>}
  </>}
 </Panel><CIC20Detection Panel={Panel} TablePager={TablePager} Chart={Chart}/></section>
}
