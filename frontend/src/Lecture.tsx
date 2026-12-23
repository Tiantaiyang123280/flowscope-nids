import {useEffect,useState,useRef} from 'react'
import {Activity, ArrowLeft, ArrowRight, ChevronRight, Download, FolderOpen, Maximize, Monitor, Pause, Play, Server, Upload, X, ScanLine, Layers} from 'lucide-react'
import './lecture.css'

// Only aggregate scores belong in the lesson. Full predictions remain in the research files.
declare const __COURSE_RESULTS__: {
  modelSha: string
  validationRows: number
  fitRows: number
  scores: Record<string, {rows:number, macro:number}>
  test: {rows:number, macro:number}
}
const runs = __COURSE_RESULTS__
import proof from './courseCase.json'

const chapters=['TCP 通信','HTTP 复用','模型选择','五轮实测','系统方案','特征提取','特征验证','实测结果']
const order=[4,0,1,5,6,2,7]
const score=(key:string)=>(runs.scores as Record<string,{macro:number}>)[key].macro
const delta=(a:string,b:string)=>(score(a)-score(b)).toFixed(4)
const notes:Record<number,string[]>={
 21:['SYN　Seq = 0','浏览器从临时端口 57700 发起连接。界面把客户端的初始序号当作零，SYN 占用一个序号。'],
 22:['SYN, ACK　Ack = 1','服务端确认客户端的 SYN，并发送自己的初始序号。两个方向分别计数。'],
 23:['ACK　Seq = 1, Ack = 1','客户端也确认了服务端的起始序号。服务端观察到这一步时，距首帧已经过去 10.753 毫秒。'],
 24:['1 + 372 = 373','请求占用相对序号 1 到 372。连续接收后，对端期待第 373 个字节。点击下一帧核实。'],
 25:['Ack = 373　Len = 253','同一个报文既确认请求，又携带响应头。确认号描述客户端字节流，序号描述服务端字节流。'],
 26:['正文第一段　1,460 B','响应头占用了 253 字节，第一段正文从相对序号 254 起传。HTTP 消息边界与 TCP 段边界不同。'],
 27:['1,460 + 140 = 1,600 B','正文分两段到达，合计与服务端日志一致。加上响应头共 1,853 字节，服务端下一个序号是 1,854。'],
 28:['FIN　Seq = 1854','服务端结束发送。FIN 占用一个序号，客户端的下一次确认应为 1,855。'],
 29:['ACK　Ack = 1855','客户端确认服务端的 FIN。这个纯 ACK 不消耗序号，客户端仍可独立结束发送。'],
 30:['FIN　Seq = 373','客户端也发出 FIN，自己的序号从 373 推进到 374。'],
 31:['ACK　Ack = 374','服务端确认客户端的 FIN。这里记录的是最后一个可见报文的时间，主机内部计时器仍可能继续运行。']
}
function phases(f:any){
 const frames=f.frames,ack=frames.findIndex((p:any)=>p.step===3)
 const fin=frames.findIndex((p:any)=>/FIN|RST/.test(p.flags))
 if(ack<0||fin>=0&&fin<=ack)return [{title:'已观察报文',frames}]
 return [{title:'建立连接',frames:frames.slice(0,ack+1)},
  {title:'数据传输',frames:frames.slice(ack+1,fin<0?undefined:fin)},
  {title:'连接关闭',frames:fin<0?[]:frames.slice(fin)}].filter(x=>x.frames.length)
}
const proofOf=(d:any)=>d?.sha256===proof.sha&&d.flows.length===16&&d.flows.every((x:any)=>x.prediction?.model===proof.model)

const names:any={dur:'连接时长',spkts:'正向包数',dpkts:'反向包数',ct_src_ltm:'近期同源连接数',proto:'协议编码'}
const ms=(v:number)=>Number(v.toFixed(4))+' ms'
const stepTitle=['','发起连接','确认并应答','确认服务端序号']
async function get(url:string,init?:any){
 const r=await fetch('/api/lecture'+url,init)
 if(!r.ok){let msg=await r.json().catch(()=>({}));throw Error(msg.detail||'读取失败，请重试')}
 return r.json()
}
function save(obj:any){
 const link=document.createElement('a')
 const url=URL.createObjectURL(new Blob([JSON.stringify(obj,null,2)],{type:'application/json'}))
 link.href=url;link.download='FlowScope-'+obj.sha256.slice(0,12)+'.json';link.click()
 setTimeout(()=>URL.revokeObjectURL(url),2000)
}
function flowOf(data:any,id:number){return data.flows.find((f:any)=>f.id===id)||data.flows[0]}
function pairs(data:any){
 if(data.rounds)return data.rounds
 const out:any[]=[]
 for(let r=1;r<=5;r++) for(const g of ['A','B']){
  const matches=data.flows.filter((f:any)=>f.requests.some((x:any)=>x.event.startsWith(r+g)))
  const req=matches.flatMap((f:any)=>f.requests)
  if(req.length!==2||req[0].event!==r+g+'1'||req[1].event!==r+g+'2')continue
  if(matches.some((f:any)=>f.issue||f.responses.length!==f.requests.length))continue
  const all=matches.flatMap((f:any)=>f.frames)
  const responses=matches.flatMap((f:any)=>f.responses.map((q:any)=>q.end))
  out.push({round:r,group:g,streams:matches.map((f:any)=>f.id),frames:all.length,
   requests:req.map((x:any)=>x.start),responses,handshakes:matches.length,
   ms:(all.find((p:any)=>p.n===responses[1]).us-all[0].us)/1000})
 }
 return out
}

function Lane({f,pick,onPick,all=false,origin}:any){
 const rows=all?f.frames:f.frames.filter((p:any)=>p.step||p.tag||/FIN|RST/.test(p.flags))
 return <div className="lane">
  <div className="ends"><span><Monitor size={19}/> {(f.established||f.frames[0].step)?'客户端':'首发端'} · {f.client}</span><span>{(f.established||f.frames[0].step)?'服务器':'对端'} · {f.server} <Server size={19}/></span></div>
  <div className="tracks">{(rows.length?rows:f.frames.slice(0,4)).map((p:any)=><button key={p.n} className={'arrow '+(pick===p.n?'chosen ':'')+(p.forward?'out':'back')} onClick={()=>onPick(p.n)}>
   <small>#{p.n}</small><span className="route"><b>{p.tag||p.flags||'TCP'}</b><i/><em>Seq {p.seq??'—'}　Ack {p.ack??'—'}　Len {p.length}</em></span><small>{((p.us-(origin??f.frames[0].us))/1000).toFixed(3)} ms</small>
  </button>)}</div>
 </div>
}

function Evidence({f,n,more}:any){
 const p=f.frames.find((x:any)=>x.n===n)||f.frames[0]
 const h=f.frames.find((x:any)=>x.step===p.step-1)
 const info=p.step===1?'客户端公布初始序号。相对序号从 0 起算，SYN 自身占用一个序号。':
 p.step===2||p.step===3?'对端发来的 SYN 占用一个序号。因此本帧确认号为 '+h?.seq+' + 1 = '+p.ack+'，表示期待的下一个字节序号。':
 p.flags.includes('FIN')?'发送方表示没有更多数据要发送。FIN 也占用一个序号，另一方仍可继续发送。':
 p.flags.includes('RST')?'观察到连接重置。请回到相邻帧查看上下文。':
 p.length&&p.seq!=null?'从相对序号 '+p.seq+' 开始，承载 '+p.length+' 字节。若连续收到这些数据，对端接下来期待序号 '+(p.seq+p.length)+'。':'ACK 指向期待收到的下一个字节。纯确认报文本身不占用序号。'
 return <section className="ev"><div className="row"><strong>原帧 #{p.n}</strong><span className="pill">{p.flags}</span></div>
 <h3>{stepTitle[p.step]||p.tag||'报文细节'}</h3><p>{info}</p>
 <dl>{[['相对 Seq / Ack',(p.seq??'—')+' / '+(p.ack??'—')],['原始 Seq',p.rawSeq],['原始 Ack',p.rawAck??'—'],['数据长度',p.length+' B'],['IPv4 TTL',p.ttl],['相对文件首个 TCP 帧',ms(p.us/1000)]].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
 {p.step>0&&<p className="hint">状态推断 · {['','客户端 SYN-SENT','服务端 SYN-RECEIVED','客户端已进入 ESTABLISHED'][p.step]}</p>}
 {more&&<button className="action" onClick={()=>more(f.id,p.n)}>展开全部 {f.frames.length} 帧 <ChevronRight size={16}/></button>}</section>
}

export default function Lecture(){
 const [data,setData]=useState<any>(null), [history,setHistory]=useState<any[]>([])
 const [mode,setMode]=useState('离线回放')
 const [page,setPage]=useState(4),[round,setRound]=useState(1),[idx,setIdx]=useState(0),[n,setN]=useState(0)
 const [stage,setStage]=useState(1),[modal,setModal]=useState<any>(null),[playing,play]=useState(false)
 const [error,setError]=useState(''),[busy,setBusy]=useState(false),[feature,setFeature]=useState('dur')
 const upload=useRef<HTMLInputElement>(null)
 function choose(f:any,x?:number){setFeature('dur');setIdx(f.id);setN(x||f.frames[0].n);play(false)}
 function enter(d:any,source:string){
  setMode(source);setFeature("dur")
  const a=pairs(d).find((x:any)=>x.group==='A')
  setData(d);setRound(a?.round||1);choose(proofOf(d)?flowOf(d,2):d.flows[0]);setPage(4);setModal(null);setError('');setStage(1)
 }
 function refresh(){get('').then(x=>setHistory(x.cases)).catch(e=>setError(e.message))}
 async function load(key:string,file?:File){
  play(false);setBusy(true)
  try{const body=new FormData();if(file)body.append('file',file)
   enter(await get(key,file?{method:'POST',body}:undefined),file?'导入重算':key==='/sample'?'离线回放':'历史结果');refresh()
  }catch(e:any){setError(e.message)}finally{setBusy(false)}
 }
 useEffect(()=>{load('/sample')},[])
 const f=data&&flowOf(data,idx)
 const keys=f?.frames||[]
 const sections=f?phases(f):[]
 const phase=Math.max(0,sections.findIndex((s:any)=>s.frames.some((p:any)=>p.n===n)))
 const cur=keys.find((p:any)=>p.n===n)||keys[0]
 function advance(delta:number){
  if(!keys.length){play(false);return}
  const i=keys.findIndex((x:any)=>x.n===n)
  if(i+delta>=keys.length){play(false);return}
  setN(keys[Math.max(0,i+delta)]?.n??n)
 }
 function go(i:number){play(false);setPage(i);window.scrollTo(0,0)}
 function inspect(id:number,n:number){play(false);setModal({id,n})}
 useEffect(()=>{if(playing){let timer=setTimeout(()=>advance(1),1800);return()=>clearTimeout(timer)}},[playing,n])
 useEffect(()=>{
  function onKey(e:KeyboardEvent){
   if(e.key==='Escape'){setModal(null);play(false)}
   if(!data||modal||['INPUT','SELECT','BUTTON'].includes((e.target as Element).tagName))return
   if(e.key==='ArrowRight'||e.key==='ArrowLeft'){
    const d=e.key==='ArrowRight'?1:-1
    if(page===0)advance(d);else if(page===1)setStage(Math.max(0,Math.min(2,stage+d)))
   }
  }
  window.addEventListener('keydown',onKey);return()=>window.removeEventListener('keydown',onKey)
 })
 const groups=data?pairs(data):[], selected=groups.filter((r:any)=>r.round===round)
 const active=data&&modal?.id!=null?flowOf(data,modal.id):null
 useEffect(()=>{
  if(active)document.querySelector('#lecture .full .arrow.chosen')?.scrollIntoView({block:'nearest'})
 },[active,modal?.n])
 const known=proofOf(data)
 const sample=known
 const first=f?.frames[0],last=f?.frames.at(-1)
 const records=known?proof.events.filter(e=>e.flow===idx):[]
 const matched=records.length>0&&!f.issue&&records.length===f.requests.length&&records.every((r,i)=>
   r.port===f.client&&r.event===f.requests[i].event&&r.frame===f.requests[i].start&&r.size===f.responses[i]?.size)
 const errors=known?data.flows.filter((v:any)=>v.id&&v.prediction?.label!=='Normal'):[]
 const usable=f?.prediction?.model===runs.modelSha
 const alarm=usable&&f.prediction.label==='Attack'
 const focus=known&&idx===2
 const counted=keys.filter((x:any)=>feature==='dur'?x===first||x===last:x.forward===(feature==='spkts'))
 const nextPhase=page===0?sections[phase+1]:null
 const next=page===3?1:page===0&&!groups.length?5:order[(order.indexOf(page)+1)%order.length]
 const titles=['TCP 连接的建立、传输与关闭','HTTP/1.1 请求与连接复用','三种分类方法的比较','五轮通信记录','基于机器学习的网络入侵检测系统','从双向报文提取连接特征','方向和时长的识别价值','公开测试与双机实测']
 const nav=(i:number)=><button key={i} onClick={()=>go(i)} className={page===i?'now':''}><span>0{order.indexOf(i)+1}</span>{chapters[i]}</button>
 function pickRound(i:number){
  setRound(i)

 }
 const options=data?.flows.map((x:any)=><option key={x.id} value={x.id}>连接 {x.id}　{ x.client } → {x.server}　{ x.requests.map((q:any)=>q.event).join(' ') }</option>)
 function groupCard(g:string){
  const group=selected.find((x:any)=>x.group===g)
  if(!group)return <article className="sheet" key={g}><h3>{g} 组 · 无配对记录</h3><p>请选择带有轮次标记的实验抓包。任意 TCP 文件可在TCP 通信页逐帧查看。</p></article>
  const reuse=group.streams.length===1
  const match=(g==='B')===reuse
  return <article className="sheet" key={g}><div className="row"><h3>{g} · {g==='A'?'每次新建':'尝试复用'}</h3><span className={'pill '+(!match?'warn':'')}>{reuse?'沿用连接':'两条连接'}</span></div>
   {group.requests.map((x:number,i:number)=>{
    const v=flowOf(data,group.streams[reuse?0:i])
    return <button key={x} className={'request '+(stage===i?'sel':'')} onClick={()=>inspect(v.id,x)}>
     <div className="row"><strong>第 {i+1} 次请求 · 连接 {v.id}</strong><span>{reuse&&i?'继续传输':'三次握手'}　↗</span></div>
     <div className="wire"><b>GET #{x}</b><i>→</i><span>响应完成 #{group.responses[i]}</span></div>
    </button>
   })}
   <div className="labstats"><div><small>握手次数</small><strong>{group.handshakes} 次</strong></div><div><small>总帧数</small><strong>{group.frames}</strong></div><div><small>两请求历时</small><strong>{group.ms.toFixed(2)} ms</strong></div></div>
  </article>
 }
 return <div id="lecture" className="lab">
  <header><div className="brand"><Activity size={23}/>FlowScope</div><nav>{data&&order.map(nav)}</nav><div className="tools">
   <a href="#research" onClick={()=>{location.hash='research';location.reload()}}>研究平台 ↗</a>
   <button title="全屏讲解" aria-label="全屏讲解" onClick={()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen().catch(()=>setError('可按 F11 进入全屏'))}><Maximize size={17}/></button>
   </div></header>
  <main>
   <div className="row context"><div className="tools"><button onClick={()=>{refresh();play(false);setModal({library:true})}}><FolderOpen size={16}/> 案例库</button>
   <span>{mode}　{data?.name}　{data?.sha256.slice(0,10)}</span></div><div className="tools">
   {data&&<button onClick={()=>save({...data,review:matched?{flow:idx,records,truth:'Normal',model:proof.model}:null,comparison:runs})}><Download size={16}/> 导出证据</button>}
   <input type="file" hidden ref={upload} accept=".pcap,.cap,.pcapng" onChange={e=>{let file=e.target.files?.[0];if(file)load('',file);e.target.value=''}}/>
   <button className="primary" disabled={busy} onClick={()=>upload.current?.click()}><Upload size={16}/>{busy?'正在读取':'导入抓包'}</button></div></div>
   {error&&<div role="alert" className="alert">{error} <button onClick={()=>load('/sample')}>改用离线回放</button> <button onClick={()=>setError('')}>关闭</button></div>}
   {data&&<>
   <div className="row title"><div><small>{page===4?'FlowScope　 /　设计与实现':page===6||page===2?'模型开发　 /　UNSW-NB15':page===1||page===3?'应用层　 /　双机对照':'连接 '+idx+'　 /　'+chapters[page]}</small>
    <h1>{titles[page]}</h1></div>
   {page===1?<div className="tools">轮次{[...new Set<number>(groups.map((r:any)=>r.round))].sort().map(i=><button key={i} className={i===round?'sel':''} onClick={()=>pickRound(i)}>{i}</button>)}</div>:![2,3,6].includes(page)?<select aria-label="选择连接" value={idx} onChange={e=>choose(flowOf(data,+e.target.value))}>{options}</select>:null}</div>
   {page===4&&<article className="paper overview">
    <div className="overviewLead">
     <div><h2>以一条 TCP 连接为检测单位</h2>
      <p>服务端记录双向报文。系统把同一条连接的报文归在一起，计算可观察的通信量，再判断这条连接属于正常流量还是疑似攻击。</p></div>
     <div className="topology">
      <div><Monitor size={30}/><b>{known?'浏览器':'首发端'}</b><small>端口 {f.client}</small></div>
      <span><small>{known?'无线热点':'双向 TCP'}</small><i/><i/><small>{known?'HTTP/1.1':'IPv4'}</small></span>
      <div><Server size={30}/><b>{known?'服务端':'对端'}</b><small>端口 {f.server}</small></div>
     </div>
    </div>
    <div className="pipe">{[
     ['文件解析',data.tcpFrames+' 个 TCP 帧','读取时间、方向与标志位',0],
     ['连接归并',data.flows.length+' 条连接','按双向端点及生命周期分组',1],
     ['特征提取','每条连接 3 个数','连接时长、发包数、收包数',5],
     ['流量检测','正常 / 疑似攻击','随机森林逐连接分类',7]
    ].map(([a,b,c,x],i)=><button key={i} onClick={()=>go(+x)}><small>0{i+1}　{a}</small><strong>{b}</strong><span>{c}</span>{i<3&&<ChevronRight size={22}/>}</button>)}</div>
    <div className="remark">{known?'本次双机实验有 1 条就绪连接、15 条正式连接。示例为第一轮第二次访问（连接 2），从浏览器发出的 SYN 开始。':'当前为导入文件。连接编号只在该文件内有效。选择一条连接后进入 TCP 通信。'}</div>
   </article>}
   {page===0&&<div className="protocol">
    <div className="phasebar tools">
     {sections.map((x:any,i:number)=><button key={i} className={phase===i?'sel':''} onClick={()=>{play(false);setN(x.frames[0].n)}}>{x.title}　#{x.frames[0].n}–{x.frames.at(-1).n}</button>)}
     <div className="tools"><button aria-label="上一帧" onClick={()=>advance(-1)}><ArrowLeft size={16}/></button><button onClick={()=>{if(!playing&&last.n===n)setN(first.n);play(!playing)}}>{playing?<Pause size={16}/>:<Play size={16}/>}{playing?'暂停':'逐帧播放'}</button><button aria-label="下一帧" onClick={()=>advance(1)}><ArrowRight size={16}/></button></div>
    </div>
    <div className="two"><article className="sheet">
    {f.issue&&<div className="alert">{f.issue}</div>}
    <Lane f={{...f,frames:sections[phase].frames,established:first.step}} pick={n} all origin={first.us} onPick={(x:number)=>{setN(x);play(false)}}/>
    <div className="row bottom"><small>相对序号，时间从本连接首帧起算</small><b>握手 {f.handshakeUs==null?'未完整观察':ms(f.handshakeUs/1000)}</b></div>
    </article>
    <article className="sheet explain">
    <div className="row"><h3>第 {n} 帧　{cur.tag||cur.flags}</h3><small>{cur.forward?'正向':'反向'}　{cur.length} B 载荷</small></div>
    {focus&&notes[n]?<><div className="formula">{notes[n][0]}</div><p>{notes[n][1]}</p></>:<p>{cur.flags.includes('SYN')?'同步双方的初始序号。SYN 占用一个序号。':cur.flags.includes('FIN')?'发送方结束本方向的数据流，另一个方向仍可继续发送。':cur.length?'数据按字节编号。连续收到本段后，期待的下一字节序号为起始序号加载荷长度。':'纯确认不消耗序号。确认号指向下一期待字节。'}</p>}
    <dl><div><dt>相对 Seq / Ack</dt><dd>{cur.seq??'—'} / {cur.ack??'—'}</dd></div><div><dt>IPv4 TTL</dt><dd>{cur.ttl}</dd></div><div><dt>捕获帧长</dt><dd>{cur.wire} B</dd></div></dl>
    <button className="action" onClick={()=>inspect(idx,n)}>查看全部 {f.frames.length} 帧与原始字段 <ChevronRight size={16}/></button>
    </article></div></div>}
   {page===5&&<article className="paper featurelab">
    <div className="fields">{['dur','spkts','dpkts'].map((k,i)=><button key={k} className={feature===k?'sel':''} onClick={()=>setFeature(k)}><small>{names[k]}　{ k }</small><b>{k==='dur'?ms(f.features.dur*1000):f.features[k]+' 包'}</b><span>{['这段通信持续多久','发起方送出多少个报文','对端返回多少个报文'][i]}</span></button>)}</div>
    <div className="calcbody">
    <div><h3>{feature==='dur'?'末帧时间减去首帧时间':feature==='spkts'?'按首帧方向清点':'按反方向清点'}</h3>
    <div className="formula">{feature==='dur'?(last.us/1000).toFixed(4)+' − '+(first.us/1000).toFixed(4)+' = '+ms(f.features.dur*1000):counted.length+' 个报文，载荷合计 '+counted.reduce((s:number,q:any)=>s+q.length,0)+' B'}</div>
    <p>{feature==='dur'?'两个时刻取自同一观察点，范围包括握手、数据交换和关闭。缺失首尾报文时只能计算观察到的时长。':'计数包含握手、数据与纯确认报文。包数反映交互次数，载荷长度反映实际承载的字节数，两者不能互换。'}</p></div>
    <div><h3>参与计算的原帧</h3><div className="tools numbers">{counted.map((p:any)=><button key={p.n} onClick={()=>inspect(idx,p.n)}>#{p.n}</button>)}</div>
    <p>模型按秒读取时长，按首帧方向区分收发。点击帧号可复核原始记录。</p></div></div>
    <div className="vector"><b>连接 {idx} 的输入</b><code>dur = {f.features.dur} s</code><code>spkts = {f.features.spkts}</code><code>dpkts = {f.features.dpkts}</code></div>
   </article>}
   {page===6&&<article className="paper study">
    <div><h3>固定随机森林，逐步改变输入</h3>
    <small>UNSW-NB15 · TCP 开发验证集　{runs.validationRows.toLocaleString('en-US')} 条　/　Macro-F1</small>
    {[['总包数','RF_total'],['正向、反向包数','RF_spkts_dpkts'],['双向包数与时长','RF_dur_spkts_dpkts']].map(([title,key],i)=><div className="barline" key={key}><span>{title}</span><div><i style={{width:score(key)*100+'%',background:i===2?'#007a70':'#83a3ba'}}/></div><b>{score(key).toFixed(4)}</b></div>)}
    <div className="axis"><span>0</span><span>0.5</span><span>1.0</span></div></div>
    <div><h3>先保留方向，再加入时间</h3>
    <p>总包数把两个方向相加。拆成两列后，可以区分单向密集发送与两端往返交换。</p>
    <p>时长补充了交互节奏。双机实验的连接 1 和 2 都是 5 发 6 收，却分别持续 97.72 和 19.66 毫秒。</p>
    <div className="remark">在本次验证中，保留方向提高 {delta('RF_spkts_dpkts','RF_total')}，再加入时长提高 {delta('RF_dur_spkts_dpkts','RF_spkts_dpkts')}。这组比较在开发集上完成。</div></div>
   </article>}
   {page===2&&<article className="paper study">
    <div><h3>使用相同的三个输入比较模型</h3><small>同一批 TCP 验证记录　/　随机种子 42</small>
    <table className="rank"><thead><tr><th>方法</th><th>分类方式</th><th>Macro-F1</th></tr></thead><tbody>
    {[['逻辑回归','线性组合','LR'],['决策树','逐层划分','DT'],['随机森林','多树平均','RF']].map(([a,b,key])=><tr key={key}><th>{a}</th><td>{b}</td><td>{score(key+'_dur_spkts_dpkts').toFixed(4)}</td></tr>)}</tbody></table></div>
    <div><h3>选用随机森林</h3><p>单棵树能表达“发包多且时间短”这类组合条件，但划分容易受局部样本影响。随机森林让多棵树从不同样本和特征中学习。</p><p>本次比较中，随机森林的验证分数最高。固定参数后，用官方训练分区的 {runs.fitRows.toLocaleString('en-US')} 条 TCP 记录重新拟合。</p>
    <div className="remark">64 棵树分别输出类别分数，取平均后选择分数较高的类别。地址、端口和请求标识不参与分类。</div></div>
   </article>}
   {page===7&&<article className="paper study results">
    <div><h3>UNSW-NB15 的 TCP 流量分类</h3><small>随机森林　/　正常与攻击二分类</small>
    <table className="rank"><thead><tr><th>数据分区</th><th>记录数</th><th>用途</th></tr></thead>
    <tbody>
      <tr><th>验证集</th><td>{runs.validationRows.toLocaleString('en-US')}</td><td>选择特征和模型</td></tr>
      <tr><th>测试集</th><td>{runs.test.rows.toLocaleString('en-US')}</td><td>评估最终模型</td></tr>
    </tbody></table>
    <div className="stats">
      <span>验证集 Macro-F1<b>{score('RF_dur_spkts_dpkts').toFixed(4)}</b></span>
      <span>测试集 Macro-F1<b>{runs.test.macro.toFixed(4)}</b></span>
    </div></div>
    <div><h3>连接 {idx} 的检测结果</h3>
    {usable?<><div className="outcome">{alarm?'疑似攻击':'正常'}<small>随机森林　/　攻击类平均分 {f.prediction.attackScore.toFixed(3)}</small></div>
    <p>{ms(f.features.dur*1000)}，正向 {f.features.spkts} 包，反向 {f.features.dpkts} 包。</p></>:<p>当前记录缺少对应模型结果。请检查模型版本并重新导入。</p>}
    {matched?<button className="action" onClick={()=>inspect(idx,records[0].frame)}>实验记录 {records.map((r:any)=>r.event).join('、')}　实际为正常访问　↗</button>:<small>未匹配实验记录，实际类别待核查。</small>}
    {known&&<p>双机实抓的 15 条正常连接中，{15-errors.length} 条判对，{errors.length} 条误报。<br/>双机实验误报率为 <strong>{Number((100*errors.length/15).toFixed(2))}%</strong>。选择连接编号可逐条核对。</p>}
    <div className="remark">{known?"连接 1 和连接 2 都是 5 发 6 收，时长不同，模型给出了不同的判断。服务端日志确认两次都是正常访问。":"模型只使用时长和双向包数。请对照原始报文和服务日志核实告警。"}</div></div>
   </article>}
   {page===1&&<>
    <div className="tools stages"><button onClick={()=>go(3)}>五轮实测</button>{['第一次请求','第二次请求','对照结论'].map((x,i)=><button key={i} className={stage===i?'sel':''} onClick={()=>setStage(i)}>{x}</button>)}</div>
    <div className="two equal">{['A','B'].map(groupCard)}</div>
    <div className="note">{stage===0?'先定位第一次 GET，再往前查看 SYN、SYN ACK 与 ACK。':stage===1?(known?'左侧两条连接各生成一行输入。右侧两次 GET 共用一条连接，等待时间也包含在这一行的时长中。点击请求查看原帧。':'点开第二次请求，核对所属连接和序号。'):selected.length===2?'按请求阶段对齐。两组历时从首个 SYN 到第二次响应末帧，包含请求间隔，时间戳各自独立。':'证据不足，无法进行配对比较。'}</div>
   </>}
   {page===3&&<article className="sheet">
    {groups.length>0&&groups.some((a:any)=>groups.some((b:any)=>a.round===b.round&&a.group!==b.group))?<><div className="resultrow"><b>轮次</b><b>A · 每次新建</b><b>B · 尝试复用</b><b>A − B</b></div>
    {[1,2,3,4,5].map(i=>{
     const [a,b]=['A','B'].map(g=>groups.find((x:any)=>x.round===i&&x.group===g))
     if(!a||!b)return null
     return <button className="resultrow" key={i} onClick={()=>{pickRound(i);setStage(2);go(1)}}><b>0{i} ↗</b>
      {[a,b].map(x=><span key={x.group}><i style={{width:(x.ms/Math.max(...groups.map((v:any)=>v.ms))*100)+'%'}}/>{x.ms.toFixed(2)} ms　· {x.frames} 帧</span>)}
      <strong className={a.ms<b.ms?'slow':''}>{(a.ms-b.ms).toFixed(2)} ms</strong></button>
    })}
    {sample&&<div className="note">第 3 轮复用组耗时更长，连接 9 的握手为 141.6084 ms。少一次握手不保证每轮都更快。</div>}</>:<p>未找到完整的实验轮次标记。可在 TCP 通信页选择任意连接查看原帧。</p>}
    <p>文件内共 {data.tcpFrames} 个 TCP 帧 · {data.flows.length} 条连接 · SHA-256　{data.sha256}</p>
    {sample&&<p>2026-12-14 · Wireshark / Npcap 在服务端采集。组员在另一台电脑触发浏览器访问，助手操作采集。第 1–9 帧为就绪通信。历时包含浏览器等待，不等于 RTT。</p>}</article>}
   <footer className="row"><small>FlowScope　/　{sample?'双机实抓 · 服务端观察点':'文件回放 · 核对来源后使用'}</small><button className="primary forward" onClick={()=>{if(nextPhase){play(false);setN(nextPhase.frames[0].n)}else go(next)}}>{nextPhase?nextPhase.title:page===3?'返回复用对照':chapters[next]} <ArrowRight size={17}/></button></footer>
   </>}
  </main>
  {modal&&<div className="veil" onClick={()=>setModal(null)}><section role="dialog" aria-modal="true" className="drawer" onClick={e=>e.stopPropagation()}>
   <div className="row"><h3>{active?'自由探索 · 连接 '+active.id:'本机案例库'}</h3><button onClick={()=>setModal(null)}><X size={16}/> 返回讲解</button></div>
   {active?<><select aria-label="探索连接" value={active.id} onChange={e=>inspect(+e.target.value,flowOf(data,+e.target.value).frames[0].n)}>{options}</select>
    <div className="two"><article className="sheet full"><Lane f={active} pick={modal.n} all onPick={(v:number)=>inspect(active.id,v)}/></article><Evidence f={active} n={modal.n}/></div></>:<>
    <button className="library" onClick={()=>load('/sample')}><Layers size={18}/>双机热点实抓 · 5 轮对照</button>
    {history.map(x=><button className="library" key={x.id} onClick={()=>load('/'+x.id)}><ScanLine size={16}/>{x.name} · {x.created.slice(0,19)}</button>)}
    <p>仅在本机保留解析结果。原始抓包请自行保管。单文件上限 12 MiB，12,000 帧或 300 条 TCP 连接。</p>
   </>}</section></div>}
 </div>
}
