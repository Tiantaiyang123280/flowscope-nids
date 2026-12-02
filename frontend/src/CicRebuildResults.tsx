import type { ComponentType } from 'react';
import type { EChartsOption } from 'echarts';

const names: Record<string, string> = {
  published_coarse_stratification: '按粗类分层',
  repository_fine_stratification: '按细类分层',
  random_forest: '随机森林',
  lightgbm: 'LightGBM',
  xgboost: 'XGBoost',
};
const specialists: Record<string, string> = { web_only: 'Web 专家', bot_only: 'Bot 专家', both: 'Web + Bot 专家' };
const fusionNames: Record<string, string> = {
  protect_sparse: '稀有类使用 LightGBM',
  protect_sparse_web: '稀有类与 Web 分组融合',
  protect_sparse_without_forest: 'XGBoost + LightGBM 融合',
  lightgbm_with_vote_groups: 'LightGBM 与投票组内融合',
};
const attackNames: Record<string, string> = {
  'Web Attack Brute Force': 'Web 暴力破解', 'Web Attack XSS': 'XSS', 'Web Attack Sql Injection': 'SQL 注入',
  Infiltration: '渗透',
};
const plotLabels = { color: '#a0aec0' };
const plotGrid = { lineStyle: { color: '#2b394c' } };

type ClassScore = { class: string; precision: number; recall: number; f1: number; support: number };
export type ResearchChart = ComponentType<{ option: EChartsOption; height?: number }>;
type Candidate = { status: string; rows?: { test: number }; exact_paper_test_support_match: boolean; paper_test_label_count_deltas?: Record<string, number> };
type RebuiltBenchmark = {
  split_audit?: { rows: number; paper_rows: number; feature_count: number; candidates: Record<string, Candidate> } | null;
  validation?: { split_scheme: string; validation_rows: number; macro_f1: number; per_class: ClassScore[];
    members: { id: string; macro_f1: number; train_seconds: number }[] } | null;
  purged_split?: { train: number; val: number; test: number } | null;
  flow_profile?: { rows: number; parquet_bytes: number; protocol_counts: Record<string, number>;
    top_destination_ports: Record<string, number>; flows_by_utc_hour: Record<string, number> } | null;
  web_development?: { gate: { true_positives: number; false_positives: number; support: number };
    conditional_subtypes: { all_fields: { macro_f1: number }; mutual_information_24: { macro_f1: number } } } | null;
  specialists?: { id: string; macro_f1: number; weak_mean_f1_delta: number; normal_fpr_delta: number;
    eligible_for_confirmation: boolean }[] | null;
  anchored_fusion?: { id: string; macro_f1: number; macro_delta: number; benign_fpr_delta: number; eligible: boolean }[] | null;
  weak_class_comparison?: { class: string; support: number; equal_vote: number; lightgbm: number; anchored: number }[] | null;
  seed_instability?: { seed: number; macro_f1: number; normal_fpr: number;
    recovery?: { rounds: number; macro_f1: number; benign_fpr: number } } | null;
  heldout?: { rows: number; evaluated: number; candidate_mean: number; candidate_sd: number; equal_vote_mean: number;
    paper_macro_f1: number; exact_paper_test_rows_verified: boolean;
    records: { seed: number; candidate: number; equal_vote: number; equal_vote_paired_ci95: [number, number] }[] } | null;
  bot_confirmation?: { rows: number; evaluated: number; mean: number; sd: number; ci95: [number, number];
    records: { seed: number; macro_f1: number; bot_f1_gain: number; fpr_change: number; changed_rows: number }[] };
  xss_confirmation?: { rows: number; evaluated: number; baseline: number; mean: number; ci95: [number, number];
    records: { seed: number; baseline: number; macro_f1: number; xss_f1_gain: number; changed_rows: number }[] } | null;
  published_connection_study?: { mean: number; reference: number; ci95: [number, number]; partitions: number; source: string;
    records: { seed: number; test_rows: number; macro_f1: number; reference_macro_f1: number; u2r_f1: number }[] } | null;
};

const number = (x: number) => x.toLocaleString('zh-CN');
const percent = (x: number) => `${(x * 100).toFixed(3)}%`;

export default function CicRebuildResults({ benchmark, Chart }: { benchmark?: RebuiltBenchmark; Chart: ResearchChart }) {
  if (!benchmark?.split_audit) return null;
  const audit = benchmark.split_audit;
  const validation = benchmark.validation;
  const purged = benchmark.purged_split;
  const web = benchmark.web_development;
  const traffic = benchmark.flow_profile;
  const hours = Object.entries(traffic?.flows_by_utc_hour ?? {});
  const ports = Object.entries(traffic?.top_destination_ports ?? {}).sort((a, b) => b[1] - a[1]).slice(0, 10);
  const weakClasses = benchmark.weak_class_comparison;
  const heldout = benchmark.heldout;
  const bot = benchmark.bot_confirmation;
  const xss = benchmark.xss_confirmation;
  const connection = benchmark.published_connection_study;
  return (
    <section className="panel">
      <div className="panel-head"><div><h3>修正 CIC-IDS2017 · 协议与模型</h3>
        <p>重建 {number(audit.rows)} 条流量，论文报告 {number(audit.paper_rows)} 条 · {audit.feature_count} 个输入字段</p>
      </div></div>
      {connection && <details>
        <summary>公开连接分组赛道 · 五分类</summary>
        <p className="helper">{connection.partitions} 组重建测试划分，平均 Macro-F1 为 {connection.mean.toFixed(5)}，公开对照为 {connection.reference.toFixed(5)}。
          按划分配对的描述性 95% 区间为 {connection.ci95.map(value => value.toFixed(5)).join(' 至 ')}。
          <a href={connection.source} target="_blank" rel="noreferrer">查看公开对照</a></p>
        <div className="table-wrap"><table>
          <thead><tr><th>划分种子</th><th>测试流量</th><th>项目 Macro-F1</th><th>论文 Macro-F1</th><th>U2R F1</th></tr></thead>
          <tbody>{connection.records.map(row => <tr key={row.seed}><td>{row.seed}</td><td>{number(row.test_rows)}</td>
            <td>{row.macro_f1.toFixed(5)}</td><td>{row.reference_macro_f1.toFixed(5)}</td><td>{row.u2r_f1.toFixed(5)}</td></tr>)}</tbody>
        </table></div>
      </details>}
      <div className="table-wrap"><table>
        <thead><tr><th>划分方式</th><th>测试集样本</th><th>与论文逐类计数核对</th></tr></thead>
        <tbody>{Object.entries(audit.candidates).map(([key, candidate]) => {
          const differentClasses = Object.values(candidate.paper_test_label_count_deltas ?? {}).filter(value => value !== 0).length;
          return <tr key={key}><td>{names[key]}</td><td>{candidate.rows ? number(candidate.rows.test) : '—'}</td>
            <td>{candidate.status !== 'complete' ? '无法按该方式划分' : candidate.exact_paper_test_support_match ? '15 类计数一致' : `${differentClasses} 类计数有差异`}</td></tr>;
        })}</tbody>
      </table></div>
      {purged && <p className="helper">去重对照保留 {number(purged.test)} 条测试流，训练 {number(purged.train)} 条 · 验证 {number(purged.val)} 条 · 跨集合共享特征组为 0</p>}
      {traffic && <details>
        <summary>流量分布与采集趋势</summary>
        <p className="helper">已逐行核对 {number(traffic.rows)} 条 Parquet 流量。采集时间按 UTC 小时分组。</p>
        <div className="comparison-summary">
          {Object.entries(traffic.protocol_counts).map(([protocol, count]) => <span key={protocol}>{protocolNames[protocol] ?? protocol} <strong>{number(count)}</strong></span>)}
        </div>
        <div className="grid-two">
          <div><h4>各采集时段流量</h4><Chart height={228} option={{ grid: { top: 12, left: 56, right: 20, bottom: 36 },
            xAxis: { type: 'category', axisLabel: plotLabels, data: hours.map(([hour]) => hour.slice(5, 16).replace('T', ' ')) },
            yAxis: { type: 'value', axisLabel: plotLabels, splitLine: plotGrid },
            series: [{ type: 'bar', name: '流量', data: hours.map(([, count]) => count) }] }}/></div>
          <div><h4>流量最多的目的端口</h4><Chart height={228} option={{ grid: { top: 12, left: 56, right: 20, bottom: 36 },
            xAxis: { type: 'category', axisLabel: plotLabels, data: ports.map(([port]) => port) },
            yAxis: { type: 'value', axisLabel: plotLabels, splitLine: plotGrid },
            series: [{ type: 'bar', name: '流量', data: ports.map(([, count]) => count) }] }}/></div>
        </div>
      </details>}
      {web && <p className="helper">Web 开发验证 · 检测命中 {web.gate.true_positives} / {web.gate.support} 条，误报 {web.gate.false_positives} 条。三类细分 Macro-F1 全字段 {percent(web.conditional_subtypes.all_fields.macro_f1)}，24 字段 {percent(web.conditional_subtypes.mutual_information_24.macro_f1)}。</p>}
      {validation && <>
        <p className="helper">{names[validation.split_scheme]} · {number(validation.validation_rows)} 条开发验证记录 · 独立核验通过</p>
        <div className="table-wrap"><table>
          <thead><tr><th>模型</th><th>开发验证 Macro-F1</th><th>训练耗时</th></tr></thead>
          <tbody>{validation.members.map(member => <tr key={member.id}><td>{names[member.id]}</td>
            <td className="mono">{percent(member.macro_f1)}</td><td>{number(Math.round(member.train_seconds))} 秒</td></tr>)}
            <tr><td><strong>三模型软投票</strong></td><td className="mono mint-text">{percent(validation.macro_f1)}</td><td>复用三个模型</td></tr></tbody>
        </table></div>
        <div className="table-wrap"><table>
          <thead><tr><th>类别 · 按 F1 从低到高</th><th>样本量</th><th>精确率</th><th>召回率</th><th>F1</th></tr></thead>
          <tbody>{validation.per_class.map(row => <tr key={row.class}><td>{row.class}</td><td>{number(row.support)}</td>
            <td>{percent(row.precision)}</td><td>{percent(row.recall)}</td><td><progress aria-label={`${row.class} F1`} max={1} value={row.f1} /> {percent(row.f1)}</td></tr>)}</tbody>
        </table></div>
      </>}
      {benchmark.seed_instability && <p className="helper">种子 {benchmark.seed_instability.seed} 的 LightGBM 出现不稳定。开发 Macro-F1 {percent(benchmark.seed_instability.macro_f1)} · 正常误报率 {percent(benchmark.seed_instability.normal_fpr)}。
        {benchmark.seed_instability.recovery && `保留前 ${benchmark.seed_instability.recovery.rounds} 轮后，Macro-F1 恢复到 ${percent(benchmark.seed_instability.recovery.macro_f1)}，正常误报率降至 ${percent(benchmark.seed_instability.recovery.benign_fpr)}。`}
        {heldout ? '' : '留出测试等待稳定性复核。'}</p>}
      {heldout && <>
        <h4>首轮留出测试</h4>
        <p className="helper">{number(heldout.rows)} 条重建留出记录 · {heldout.evaluated} 项评分独立重算 · 论文 Macro-F1 {percent(heldout.paper_macro_f1)}。{heldout.exact_paper_test_rows_verified ? '两组样本身份已核对。' : '论文逐样本清单待核验。'}</p>
        <div className="table-wrap"><table>
          <thead><tr><th>种子</th><th>分组融合</th><th>等权对照</th><th>分组融合相对等权的配对 95% 区间</th></tr></thead>
          <tbody>{heldout.records.map(row => <tr key={row.seed}><td>{row.seed}</td><td>{percent(row.candidate)}</td>
            <td>{percent(row.equal_vote)}</td><td>{row.equal_vote_paired_ci95.map(value => (100 * value).toFixed(3)).join(' 至 ')} 个百分点</td></tr>)}
            <tr><td><strong>三种子均值</strong></td><td>{percent(heldout.candidate_mean)}</td><td>{percent(heldout.equal_vote_mean)}</td><td>分组融合种子标准差 {percent(heldout.candidate_sd)}</td></tr>
          </tbody>
        </table></div>
      </>}
      {bot && <>
        <h4>Bot 专项留出复核</h4>
        <p className="helper">{number(bot.rows)} 条原重建留出记录 · 新增 {bot.evaluated} 项评分。
          相对等权投票，Macro-F1 的配对 95% 增益区间为 {bot.ci95.map(value => (100 * value).toFixed(3)).join(' 至 ')} 个百分点。</p>
        <div className="table-wrap"><table>
          <thead><tr><th>种子</th><th>Macro-F1</th><th>Bot F1 增益</th><th>正常误报率变化</th><th>改变的判定</th></tr></thead>
          <tbody>{bot.records.map(row => <tr key={row.seed}><td>{row.seed}</td><td>{percent(row.macro_f1)}</td>
            <td>{(100 * row.bot_f1_gain).toFixed(3)} 个百分点</td><td>{(100 * row.fpr_change).toFixed(3)} 个百分点</td>
            <td>{number(row.changed_rows)}</td></tr>)}
            <tr><td><strong>三种子均值</strong></td><td><strong>{percent(bot.mean)}</strong></td>
              <td colSpan={3}>种子标准差 {percent(bot.sd)}</td></tr>
          </tbody>
        </table></div>
      </>}
      {xss && <details>
        <summary>XSS 专项留出复核</summary>
        <p className="helper">沿用 {number(xss.rows)} 条已评估的重建测试流量，冻结后新增 {xss.evaluated} 项评分。
          三种子 Macro-F1 从 {xss.baseline.toFixed(6)} 变为 {xss.mean.toFixed(6)}。
          配对 95% 变化区间为 {xss.ci95.map(value => value.toFixed(6)).join(' 至 ')}。</p>
        <div className="table-wrap"><table>
          <thead><tr><th>种子</th><th>原 Macro-F1</th><th>候选 Macro-F1</th><th>XSS F1 变化</th><th>改变的判定</th></tr></thead>
          <tbody>{xss.records.map(row => <tr key={row.seed}><td>{row.seed}</td><td>{row.baseline.toFixed(6)}</td>
            <td>{row.macro_f1.toFixed(6)}</td><td>{(100 * row.xss_f1_gain).toFixed(3)} 个百分点</td>
            <td>{number(row.changed_rows)}</td></tr>)}</tbody>
        </table></div>
      </details>}
      {benchmark.anchored_fusion?.length ? <>
        <p className="helper">按类别融合 · 种子 42 · 对照为同一开发验证集上的 LightGBM · 指标独立重算</p>
        <div className="table-wrap"><table>
          <thead><tr><th>方案</th><th>Macro-F1</th><th>Macro-F1 变化</th><th>正常误报率变化</th><th>单种子开发门槛</th></tr></thead>
          <tbody>{[...benchmark.anchored_fusion].sort((a, b) => b.macro_f1 - a.macro_f1).map(row => <tr key={row.id}>
            <td>{fusionNames[row.id] ?? row.id}</td><td className="mono">{percent(row.macro_f1)}</td>
            <td>{(100 * row.macro_delta).toFixed(3)} 个百分点</td><td>{(100 * row.benign_fpr_delta).toFixed(3)} 个百分点</td>
            <td>{row.eligible ? '通过' : '未达门槛'}</td></tr>)}</tbody>
        </table></div>
      </> : null}
      {weakClasses?.length ? <>
        <h4>弱类 F1 对比</h4>
        <Chart height={250} option={{ legend: { bottom: 0, textStyle: { color: '#a9b5c6' } },
          grid: { top: 10, left: 50, right: 20, bottom: 62 },
          yAxis: { type: 'value', axisLabel: plotLabels, splitLine: plotGrid, min: 0, max: 1 },
          xAxis: { type: 'category', axisLabel: plotLabels, data: weakClasses.map(row => `${attackNames[row.class] ?? row.class}\n${row.support} 条`) },
          series: [
            { type: 'bar', name: '原等权投票', data: weakClasses.map(row => row.equal_vote) },
            { type: 'bar', name: 'LightGBM', data: weakClasses.map(row => row.lightgbm) },
            { type: 'bar', name: '分组融合', data: weakClasses.map(row => row.anchored) },
          ] }}/>
      </> : null}
      {benchmark.specialists?.length ? <>
        <p className="helper">弱类实验 · 同一开发验证集，独立核验通过</p>
        <div className="table-wrap"><table>
          <thead><tr><th>方案</th><th>Macro-F1</th><th>四弱类平均 F1 变化</th><th>正常误报率变化</th><th>晋级</th></tr></thead>
          <tbody>{benchmark.specialists.map(row => <tr key={row.id}><td>{specialists[row.id] ?? row.id}</td>
            <td>{percent(row.macro_f1)}</td><td>{(100 * row.weak_mean_f1_delta).toFixed(3)} 个百分点</td>
            <td>{(100 * row.normal_fpr_delta).toFixed(3)} 个百分点</td><td>{row.eligible_for_confirmation ? '通过' : '未达门槛'}</td></tr>)}</tbody>
        </table></div>
      </> : null}
    </section>
  );
}

const protocolNames: Record<string, string> = { 1: 'ICMP', 6: 'TCP', 17: 'UDP' };
