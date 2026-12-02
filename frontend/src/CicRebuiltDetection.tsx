import { useEffect, useState } from 'react';

const base = '/api/studies/cic-rebuild';
const pageSize = 20;
type Schema = { seeds: number[]; fields: string[]; classes: string[]; variants: { id: string; label: string }[] };
type Job = { status: 'queued' | 'running' | 'failed' | 'complete'; error?: string; result?: { rows: number; seed: number } };
type Row = { row_number: number; predicted_class: string; confidence: number; [key: string]: string | number };

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `请求失败（${response.status}）`);
  return data as T;
}

export default function CicRebuiltDetection() {
  const [schema, setSchema] = useState<Schema>();
  const [seed, setSeed] = useState(42);
  const [variant, setVariant] = useState('equal_vote');
  const [file, setFile] = useState<File>();
  const [jobId, setJobId] = useState('');
  const [job, setJob] = useState<Job>();
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const [samples, setSamples] = useState<Row[]>([]);
  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const offset = Math.floor(cursor / pageSize) * pageSize;
  const total = job?.result?.rows ?? 0;
  const atEnd = cursor >= total - 1;

  useEffect(() => {
    const controller = new AbortController();
    request<Schema>(`${base}/detectors`, { signal: controller.signal }).then(value => {
      setSchema(value);
      if (value.variants.some(model => model.id === 'bot_service')) setVariant('bot_service');
    }).catch(() => {});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!jobId) return;
    const controller = new AbortController();
    const poll = () => request<Job>(`/api/jobs/${jobId}`, { signal: controller.signal }).then(value => {
      if (controller.signal.aborted) return;
      setJob(value);
      if (value.status === 'complete' || value.status === 'failed') window.clearInterval(timer);
    }).catch(err => { if (!controller.signal.aborted) setError(err.message); });
    const timer = window.setInterval(poll, 1200);
    void poll();
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [jobId]);

  useEffect(() => {
    if (job?.status !== 'complete') return;
    const controller = new AbortController();
    request<{ samples: Row[] }>(`${base}/detections/${jobId}?offset=${offset}&limit=${pageSize}`, { signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) setSamples(value.samples); })
      .catch(err => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, [jobId, job?.status, offset]);

  useEffect(() => {
    if (!playing || atEnd) return;
    const timer = window.setInterval(() => setCursor(value => Math.min(value + 1, total - 1)), 1000 / speed);
    return () => window.clearInterval(timer);
  }, [playing, atEnd, total, speed]);

  async function start() {
    if (!file) return;
    setSending(true);
    setError('');
    try {
      const form = new FormData();
      form.append('file', file);
      const response = await request<{ job_id: string }>(`${base}/detections?seed=${seed}&variant=${variant}`, { method: 'POST', body: form });
      setJob({ status: 'queued' });
      setJobId(response.job_id);
      setCursor(0);
      setSamples([]);
      setPlaying(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : '无法提交检测。');
    } finally {
      setSending(false);
    }
  }

  if (!schema) return null;
  const status = job && { queued: '等待检测', running: '正在检测', failed: '检测失败', complete: '检测完成' }[job.status];
  const current = samples.find(row => row.row_number === cursor);
  const busy = sending || job?.status === 'queued' || job?.status === 'running';
  const p = (value: number) => `${(100 * value).toFixed(2)}%`;

  return <section className="panel" id="cic2017-detection">
    <div className="panel-head"><div><h3>修正 CIC-IDS2017 检测与回放</h3><p>{schema.fields.length} 个数值字段 · {schema.classes.length} 类 · 三模型等权投票</p></div></div>
    <div className="toolbar">
      <label>检测模型<select value={variant} disabled={busy} onChange={event => setVariant(event.target.value)}>
        {schema.variants.map(model => <option key={model.id} value={model.id}>{model.label}</option>)}
      </select></label>
      <label>模型种子<select value={seed} disabled={busy} onChange={event => setSeed(Number(event.target.value))}>
        {schema.seeds.map(value => <option key={value}>{value}</option>)}
      </select></label>
      <label>CSV / Parquet<input type="file" accept=".csv,.parquet" disabled={busy} onChange={event => setFile(event.target.files?.[0])}/></label>
      <button className="primary" disabled={!file || busy} onClick={() => void start()}>开始 CIC-IDS2017 检测</button>
      <a className="button" href={`${base}/detection-sample`}>下载 64 条示例流量</a>
    </div>
    {status && <p className="helper" role="status">{status}{total > 0 ? ` · ${total.toLocaleString('zh-CN')} 条记录` : ''}</p>}
    {(error || job?.error) && <p className="notice danger" role="alert">{error || job?.error}</p>}
    {total > 0 && <>
      <div className="toolbar">
        <button onClick={() => {
          if (atEnd) setCursor(0);
          setPlaying(value => !value || atEnd);
        }}>{playing && !atEnd ? '暂停回放' : '播放'}</button>
        <label>倍速<select value={speed} onChange={event => setSpeed(Number(event.target.value))}>
          {[1, 2, 4].map(value => <option value={value} key={value}>{value}×</option>)}
        </select></label>
        <label>样本位置<input type="number" min={1} max={total} value={cursor + 1} onChange={event => {
          const value = event.target.valueAsNumber;
          if (Number.isFinite(value)) { setPlaying(false); setCursor(Math.max(0, Math.min(total - 1, Math.round(value) - 1))); }
        }}/></label>
        <a className="button" href={`${base}/detections/${jobId}/export`}>导出 Parquet</a>
      </div>
      <div className="table-wrap"><table>
        <thead><tr><th>样本</th><th>预测类别</th><th>置信度</th></tr></thead>
        <tbody>{samples.map(row => <tr key={row.row_number}>
          <td><button className="text-button" aria-pressed={row.row_number === cursor} onClick={() => { setPlaying(false); setCursor(row.row_number); }}>#{row.row_number + 1}</button></td>
          <td>{row.predicted_class}</td><td>{p(row.confidence)}</td>
        </tr>)}</tbody>
      </table></div>
      {current && <details className="helper"><summary>样本 #{current.row_number + 1} 的类别概率</summary>
        <div className="table-wrap"><table><tbody>{schema.classes.map(label => <tr key={label}><td>{label}</td>
          <td><progress aria-label={label} max={1} value={Number(current[`probability_${label}`])}/></td>
          <td>{p(Number(current[`probability_${label}`]))}</td></tr>)}</tbody></table></div>
      </details>}
    </>}
  </section>;
}
