import {useEffect,useState} from 'react';
import CicRebuildResults from './CicRebuildResults';
import type { ResearchChart } from './CicRebuildResults';

const size=(bytes:number)=>`${(bytes/1e9).toFixed(2)} GB`;
const states:Record<string,string>={verified:'完整校验通过',downloading:'下载中',queued:'等待下载',failed:'下载失败',retry_pending:'准备续传'};
const rebuildStates:Record<string,string>={waiting_for_verified_capture:'等待下载校验',extracting_capture:'正在提取流量特征',complete:'全量特征已提取',failed:'特征提取中断',interrupted:'等待恢复特征提取'};
const auditStates:Record<string,string>={waiting_for_rebuild:'等待完整流表',auditing_split:'正在复核样本与划分',complete:'划分核对完成',audit_failed:'划分核对中断',rebuild_incomplete:'等待重建恢复'};
const baselineStates:Record<string,string>={waiting_for_split_audit:'等待划分核对',running_validation:'正在复现三模型投票',checking_validation:'等待独立核验基线结果',complete:'三模型投票验证完成',interrupted:'等待恢复基线验证'};
const specialistStates:Record<string,string>={waiting_for_audited_baseline:'弱类实验等待基线核验',training_development_specialists:'正在训练 Web 与 Bot 专家',checking_validation:'正在独立核验弱类结果',complete:'弱类实验验证完成',interrupted:'等待恢复弱类实验',audit_failed:'弱类结果核验中断'};
const memberNames:Record<string,string>={random_forest:'随机森林',xgboost:'XGBoost',lightgbm:'LightGBM'};

export default function CicRebuildProgress({Chart}:{Chart:ResearchChart}){
 const[data,setData]=useState<any>(null);
 useEffect(()=>{let active=true;const poll=()=>fetch('/api/studies/cic-rebuild').then(r=>{if(!r.ok)throw new Error();return r.json()}).then(d=>{if(active)setData(d)}).catch(()=>{});poll();const timer=setInterval(poll,5000);return()=>{active=false;clearInterval(timer)}},[]);
 if(!data||data.status==='not_started')return null;
 const percent=Math.min(100,100*data.received_bytes/data.total_bytes);
 const reconstruction=data.reconstruction;
 const recovery=reconstruction?.packet_recovery;
 return <><section className="panel"><div className="panel-head"><div><h3>修正 CIC-IDS2017 · 数据重建</h3><p>{data.full_identity_verified?'五天原始流量包已完整校验':data.controller_live?'正在下载原始流量包':'下载记录已保存，可续传'} · {data.verified_files} / {data.files.length} 个文件完整校验通过</p></div></div>
 <p className="helper">已接收 {size(data.received_bytes)} / {size(data.total_bytes)} · {percent.toFixed(1)}%。两个公开镜像的文件校验值一致。</p>
 <progress aria-label="原始流量包下载进度" value={data.received_bytes} max={data.total_bytes} style={{width:'100%',accentColor:'#40c9b0',height:10}}/>
 <div className="table-wrap"><table><thead><tr><th>采集文件</th><th>已接收 / 文件大小</th><th>状态</th></tr></thead><tbody>{data.files.map((file:any)=><tr key={file.name}><td>{file.name}</td><td>{size(file.received_bytes)} / {size(file.expected_bytes)}</td><td>{states[file.status]||'记录已保存'}</td></tr>)}</tbody></table></div>
 {reconstruction&&<p className="helper">重建 {reconstruction.completed_files} / {data.files.length} 个文件 · {reconstruction.completed_rows.toLocaleString('zh-CN')} 条流量 · {rebuildStates[reconstruction.status]||'准备特征提取'}{reconstruction.current_file?` · ${reconstruction.current_file}`:''}。{reconstruction.pilot_features?`真实样本验证通过 ${reconstruction.pilot_features} 个模型输入字段。`:''}{auditStates[reconstruction.audit_status]?`划分核对：${auditStates[reconstruction.audit_status]}。`:''}</p>}
 {recovery&&<p className="helper">周三文件已保存 {recovery.completed_chunks} / {recovery.total_chunks} 个已校验区段 · {recovery.decoded_packets.toLocaleString('zh-CN')} 条数据包记录{recovery.aggregated_chunks!=null?` · 已读取 ${recovery.aggregated_chunks} 个区段供流量聚合`:''}。</p>}
 {reconstruction&&baselineStates[reconstruction.baseline_status]&&<p className="helper">{baselineStates[reconstruction.baseline_status]}{reconstruction.baseline_status==='running_validation'?` · ${reconstruction.baseline_completed_members} / 3 个模型完成${memberNames[reconstruction.baseline_active_member]?` · ${memberNames[reconstruction.baseline_active_member]}训练中`:''}`:''}{reconstruction.baseline_validation_macro_f1!=null?` · 开发验证 Macro-F1 ${(100*reconstruction.baseline_validation_macro_f1).toFixed(3)}%`:''}</p>}
 {reconstruction&&specialistStates[reconstruction.specialists_status]&&<p className="helper">{specialistStates[reconstruction.specialists_status]}</p>}
 {reconstruction?.seed_repeats?.length>0&&<p className="helper">候选复核训练中 · {reconstruction.seed_repeats.map((r:{seed:number;active_member:string|null})=>`种子 ${r.seed} · ${r.active_member ? memberNames[r.active_member] : '准备数据'}`).join(' / ')}</p>}
 {!data.benchmark?.split_audit&&<p className="helper">{data.next_step}</p>}</section>
 <CicRebuildResults benchmark={data.benchmark} Chart={Chart}/></>
}
