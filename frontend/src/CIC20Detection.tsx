import {useEffect,useState} from 'react';

const base='/api/benchmarks/nf-cic2018-paper20';
const score=(v:any)=>v==null?'—':Number(v).toPrecision(7);
async function request(path:string,options?:RequestInit){const response=await fetch(path,options);const value=await response.json();if(!response.ok)throw new Error(value.detail||`HTTP ${response.status}`);return value}

export default function CIC20Detection({Panel,TablePager,Chart}:any){
 const[models,setModels]=useState<any[]>([]),[selected,setSelected]=useState(''),[file,setFile]=useState<File|null>(null);
 const[jobId,setJobId]=useState(()=>localStorage.getItem('flowscope-cic20-job')||''),[job,setJob]=useState<any>(null);
 const[data,setData]=useState<any>(null),[page,setPage]=useState(0),[explanation,setExplanation]=useState<any>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false);
 useEffect(()=>{request(base+'/detectors').then(setModels).catch(e=>setError(e.message))},[]);
 const active=models.find(m=>m.id===selected)||models.find(m=>m.seed===42&&m.family==='fusion')||models[0];
 useEffect(()=>{if(!jobId)return;let alive=true;const load=()=>request('/api/jobs/'+jobId).then(value=>{if(alive){setJob(value);if(['complete','failed'].includes(value.status))clearInterval(timer)}}).catch(e=>{if(alive)setError(e.message)});const timer=setInterval(load,1500);load();return()=>{alive=false;clearInterval(timer)}},[jobId]);
 useEffect(()=>{if(job?.status!=='complete')return;request(`${base}/detections/${jobId}?offset=${page*10}&limit=10`).then(setData).catch(e=>setError(e.message))},[jobId,job?.status,page]);
 const remember=(identity:string)=>{localStorage.setItem('flowscope-cic20-job',identity);setJobId(identity);setPage(0);setData(null);setExplanation(null);setJob({status:'queued'})};
 async function start(full=false){if(!active||(!full&&!file))return;setBusy(true);setError('');try{let result;if(full){result=await request(base+'/detections/full-development?run_id='+encodeURIComponent(active.id),{method:'POST'})}else{const form=new FormData();form.append('file',file!);result=await request(base+'/detections?run_id='+encodeURIComponent(active.id),{method:'POST',body:form})}remember(result.job_id)}catch(e:any){setError(e.message)}finally{setBusy(false)}}
 async function explain(row:number){setError('');try{setExplanation(await request(`${base}/detections/${jobId}/explain/${row}`))}catch(e:any){setError(e.message)}}
 const running=busy||['running','queued'].includes(job?.status);
 const metadata=data?.metadata;
 const features=(explanation?.features||[]).slice(0,12).reverse();
 return <Panel title="使用CIC2018冻结模型检测文件" subtitle="六个实际模型 · 完整图推理 · 图分支TreeSHAP与通信统计分解">
  {error&&<p className="notice danger">{error}</p>}
  <div className="toolbar"><label>冻结模型<select aria-label="CIC2018检测模型" value={active?.id||''} onChange={e=>setSelected(e.target.value)}>{models.map(m=><option key={m.id} value={m.id}>{m.family==='fusion'?'图与统计融合':'纯图消融'} · 种子{m.seed}</option>)}</select></label><label>CSV / Parquet<input aria-label="CIC2018检测文件" type="file" accept=".csv,.parquet" onChange={e=>setFile(e.target.files?.[0]||null)}/></label><button className="primary" disabled={!active||!file||running} onClick={()=>start()}>执行CIC2018检测</button></div>
  <div className="toolbar"><a className="button" href={base+'/detection-sample'}>下载30条无标签调用示例</a>{active&&<a className="button" href={`${base}/detectors/${active.id}/package`}>下载CIC2018独立模型包</a>}<button disabled={!active||running} onClick={()=>start(true)}>检测CIC2018完整开发图（402,311条）</button></div>
  <p className="helper">上传文件的49项数值与IP关系共同形成一张图，最多100万条。输入无需标签；30条示例用于演示接口，完整开发图用于重放既有验证。融合模型另使用训练网络的正常通信统计，异常分数不表示攻击概率。</p>
  {jobId&&<p className="helper">任务 {jobId} · {({queued:'等待中',running:'处理中',complete:'已完成',failed:'失败'} as any)[job?.status]||job?.status} {job?.status==='failed'?job.error:''}</p>}
  {metadata&&<><div className="result-metrics"><div><span>实际检测记录</span><strong>{metadata.rows.toLocaleString()}</strong></div><div><span>图节点数</span><strong>{metadata.graph_nodes.toLocaleString()}</strong></div><div><span>预测为攻击</span><strong>{metadata.predicted_attack.toLocaleString()}</strong></div></div><p className="helper">实际模型：{metadata.family==='fusion'?'融合':'纯图'} · 种子{metadata.seed} · 阈值 {score(metadata.threshold)} · 耗时 {Number(metadata.elapsed_seconds).toFixed(2)}秒 · {metadata.labeled_rows}条可选标签</p>
   <div className="toolbar"><a className="button" href={`${base}/detections/${jobId}/export?format=csv`}>导出CIC2018检测CSV</a><a className="button" href={`${base}/detections/${jobId}/export?format=parquet`}>导出CIC2018检测Parquet</a></div>
   <div className="table-wrap"><table><thead><tr><th>样本位置</th><th>原始ID</th><th>判断</th><th>异常分数</th><th>图分支</th><th>统计分支</th><th>诊断</th></tr></thead><tbody>{data.rows.map((r:any)=><tr key={r.row_number}><td>{r.row_number}</td><td>{r.id??'—'}</td><td>{r.predicted_class}</td><td>{score(r.anomaly_score)}</td><td>{score(r.weighted_graph_score)}</td><td>{score(r.weighted_statistics_score)}</td><td><button onClick={()=>explain(r.row_number)}>解释CIC样本{r.row_number}</button></td></tr>)}</tbody></table></div><TablePager total={data.total} page={page} size={10} onChange={setPage}/>
  </>}
  {explanation&&<><h4>CIC样本{explanation.row_number}的分支解释</h4><p className="helper">异常分数 {score(explanation.prediction.anomaly_score)} = 加权图基准值 {score(explanation.weighted_graph_base)} ＋图特征贡献＋统计分支 {score(explanation.weighted_statistics_score)}。加和残差 {Number(explanation.sum_residual).toExponential(2)}。</p><Chart height={360} option={{grid:{left:205,right:25,top:10,bottom:55},tooltip:{trigger:'axis'},xAxis:{type:'value',name:'加权图分数贡献',nameLocation:'middle',nameGap:30,splitNumber:3,axisLabel:{hideOverlap:true,formatter:(v:number)=>Number(v.toPrecision(2)).toString()}},yAxis:{type:'category',data:features.map((r:any)=>r.name),axisLabel:{width:190,overflow:'truncate'}},series:[{type:'bar',data:features.map((r:any)=>({value:r.weighted_contribution,itemStyle:{color:r.weighted_contribution>=0?'#efa56c':'#56cdb4'}})),barMaxWidth:18}]}}/><p className="helper">TreeSHAP解释保存的245项图与流量派生特征，通信统计分支单独分解。图上下文固定，贡献不等同于原始单行字段的因果效应。</p></>}
 </Panel>
}
