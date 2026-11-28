import { useMemo, useState } from 'react';
import { Activity, FlaskConical, Play, BarChart3, Info } from 'lucide-react';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, BarChart, Bar } from 'recharts';
import { api, type Evaluation, type Learner, type Source } from '../api/client';
import { Badge, Empty, ErrorNotice, Loading, ModeBadge, armLabel, number, percent, policyName } from '../components/ui';

const policies = ['ucb', 'random', 'cheapest', 'best_fixed_dev'];
const colors = ['#0f766e', '#64748b', '#d08b28', '#7360a7'];
const armColors = ['#134e4a', '#0f766e', '#2da698', '#7079bb', '#a4a8d1', '#d0d2eb'];

export default function Learning({ learner, sources }: { learner: Learner | null; sources: Source[] }) {
  const [sourceId, setSourceId] = useState('simulation');
  const [rounds, setRounds] = useState(120);
  const [report, setReport] = useState<Evaluation | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [showFixed, setShowFixed] = useState(false);
  const source = sources.find(s => s.id === sourceId);
  const metric = (policy: string, name: string) => report?.summary.find(m => m.phase === 'test' && m.policy === policy && m.metric === name);
  const curve = useMemo(() => {
    const rows = new Map<number, Record<string, number>>();
    report?.curves.filter(p => policies.includes(p.policy)).forEach(p => {
      const row = rows.get(p.round) || { round: p.round }; row[p.policy] = p.mean; rows.set(p.round, row);
    });
    return [...rows.values()].sort((a,b) => a.round-b.round);
  }, [report]);
  const frequencies = policies.map(policy => ({ policy: policyName(policy), ...Object.fromEntries(
    (report?.frequencies || []).filter(f => f.policy === policy).map(f => [f.arm_id, f.mean])) }));
  const arms = learner?.arms.map(a => a.arm_id) || [];
  const comparisons = showFixed ? [...policies, ...arms.map(a => `fixed_${a}`)] : policies;
  const recent = learner?.history.map((r, i) => ({ ...r, run: learner.total_pulls - learner.history.length + i + 1 })) || [];
  async function evaluate() {
    if (busy || !source) return;
    setBusy(true); setError(''); setReport(null);
    try { setReport(await api.evaluate(sourceId, rounds)); }
    catch (error) { setError(error instanceof Error ? error.message : 'Comparison could not be loaded.'); }
    finally { setBusy(false); }
  }
  const summaryValue = (policy: string, name: string, percentage = false) => {
    const value = metric(policy, name);
    if (!value) return '—';
    return `${percentage ? percent(value.mean) : number(value.mean)} ± ${percentage ? percent(value.std) : number(value.std)}`;
  };
  return <>
    <div className="page-heading"><div><div className="eyebrow">OBSERVE & COMPARE</div><h1>Learning dashboard</h1><p>A transparent view of strategy selection and held-out performance.</p></div></div>
    <div className="section-title"><h2><Activity size={19}/>Online learner</h2><Badge tone="teal">Measured development runs</Badge></div>
    <div className="learning-live-grid">
      <section className="panel"><div className="panel-heading"><h3>Strategy statistics</h3><span className="text-muted text-sm">{learner?.total_pulls ?? 0} updates</span></div>
        <div className="table-scroll"><table><thead><tr><th>Strategy</th><th>Pulls</th><th>Mean reward</th><th>UCB score</th></tr></thead><tbody>
          {learner?.arms.map(a => <tr key={a.arm_id}><td>{armLabel(a.arm_id)}</td><td>{a.pulls}</td><td>{a.pulls ? number(a.mean_reward) : '—'}</td><td>{a.ucb_score === null ? a.pulls ? '—' : 'Untried' : number(a.ucb_score)}</td></tr>)}</tbody></table></div>
      </section>
      <section className="panel"><div className="panel-heading"><h3>Recent rewards</h3><span className="text-muted text-sm">Normalized · 0–1</span></div>
        {!recent.length ? <Empty title="No learner updates yet" compact>Complete a development run to see measured rewards here.</Empty> : <div className="chart-box"><ResponsiveContainer width="100%" height="100%"><LineChart data={recent} margin={{right:16, left:-22}}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="run"/><YAxis domain={[0,1]}/><Tooltip/><Line dataKey="reward" name="Normalized reward" type="monotone" stroke="#0f766e" strokeWidth={2.5} dot={{r:3}} isAnimationActive={false}/></LineChart></ResponsiveContainer></div>}
      </section>
    </div>

    <div className="section-title mt-8"><h2><FlaskConical size={19}/>Offline experiments</h2><span className="text-muted text-sm">Separate from the online learner</span></div>
    <section className="panel experiment-controls">
      <div className="experiment-fields"><div className="grow"><label htmlFor="source">Result source</label><select id="source" disabled={busy} value={sourceId} onChange={e => { setSourceId(e.target.value); setReport(null); setError(''); }}>
        {!sources.length && <option value="">No sources available</option>}{sources.map(s => <option key={s.id} value={s.id}>{s.label}</option>)}</select></div>
        <div><label htmlFor="rounds">Development rounds</label><select id="rounds" disabled={busy} value={rounds} onChange={e => { setRounds(Number(e.target.value)); setReport(null); }}>
          {[24,60,120,240].map(n => <option key={n} value={n}>{n} rounds</option>)}</select></div>
        <button className="primary-button" disabled={busy || !source} onClick={evaluate}>{busy ? <Loading text="Comparing policies…"/> : <><Play size={16}/>Run comparison</>}</button>
      </div>
      <div className="experiment-description">{source && <ModeBadge mode={source.mode} provider={source.provider}/>}<span>{source?.mode === 'simulated' ? 'Synthetic rewards and invented latency. For pipeline exploration only.' : source ? `Recorded ${source.model_name} outcomes; no new model calls.` : 'Select a result source to compare frozen policies.'}</span></div>
      {sources.length === 1 && sources[0]?.id === 'simulation' && <p className="muted-note mt-2">No measured evaluation tables are available yet.</p>}
    </section>
    {error && <div className="mt-4"><ErrorNotice message={error}/></div>}
    {!report ? <section className="panel mt-5" aria-busy={busy}><Empty title={busy ? 'Preparing the comparison' : 'Make the experiment visible'}>
      {busy ? 'Training on development rewards, then evaluating frozen policies on held-out tasks.' : 'Run a comparison to explore reward curves, baseline performance and hidden-test gaps.'}</Empty></section> : <div className="report-area">
      <div className={`report-banner ${report.source.mode === 'simulated' ? 'simulated' : ''}`}><Info size={18}/><div><strong>{report.source.mode === 'simulated' ? 'Simulated results · not model performance' : `Measured table replay · ${report.source.model_name}`}</strong>
        <p>{report.source.seeds.length} seeds · {report.train_rounds} development rounds · policies frozen before held-out evaluation. Equal rounds, not equal token cost.</p></div></div>
      <div className="report-charts"><section className="panel"><div className="panel-heading"><div><h3>Development reward curve</h3><p className="muted-note">Running mean across {report.source.seeds.length} seeds</p></div><ModeBadge mode={report.source.mode}/></div>
        <div className="chart-box chart-tall"><ResponsiveContainer width="100%" height="100%"><LineChart data={curve} margin={{right:15,left:-22,top:5}}><CartesianGrid strokeDasharray="3 3" vertical={false}/><XAxis dataKey="round" minTickGap={25}/><YAxis domain={[0,1]}/><Tooltip formatter={(v) => number(Number(v))}/><Legend formatter={value => policyName(String(value))}/>
          {policies.map((p,i) => <Line key={p} dataKey={p} name={p} stroke={colors[i]} strokeWidth={p === 'ucb' ? 2.8 : 1.8} dot={false} isAnimationActive={false}/>)}</LineChart></ResponsiveContainer></div></section>
        <section className="panel"><div className="panel-heading"><div><h3>Held-out arm selection</h3><p className="muted-note">Mean frequency across seeds</p></div><BarChart3 size={18} className="text-muted"/></div><div className="chart-box chart-tall"><ResponsiveContainer width="100%" height="100%"><BarChart data={frequencies} layout="vertical" margin={{left:0,right:15}}><CartesianGrid strokeDasharray="3 3" horizontal={false}/><XAxis type="number" domain={[0,1]} tickFormatter={v => `${Math.round(Number(v)*100)}%`}/><YAxis type="category" dataKey="policy" width={106} tick={{fontSize:12}}/><Tooltip formatter={(v, name) => [percent(Number(v)), armLabel(String(name))]}/>
          {arms.map((arm,i) => <Bar key={arm} dataKey={arm} stackId="arms" fill={armColors[i]} isAnimationActive={false}/>)}</BarChart></ResponsiveContainer></div><div className="arm-legend">{arms.map((a,i) => <span key={a}><i style={{background:armColors[i]}}/>{armLabel(a)}</span>)}</div></section></div>
      <section className="panel"><div className="panel-heading"><div><h3>Frozen policy comparison</h3><p className="muted-note">Held-out mean ± sample standard deviation across seeds</p></div><ModeBadge mode={report.source.mode}/></div>
        <div className="table-scroll"><table><thead><tr><th>Policy</th><th>Normalized reward</th><th>Raw reward</th><th>Visible full pass</th><th>{report.source.mode === 'simulated' ? 'Synthetic latency (s)' : 'Measured latency (s)'}</th></tr></thead><tbody>
          {comparisons.map(p => <tr key={p} className={p === 'ucb' ? 'highlight-row' : ''}><td>{policyName(p)}{p === 'ucb' && <Badge tone="teal">Adaptive</Badge>}</td><td>{summaryValue(p,'reward')}</td><td>{summaryValue(p,'raw_reward')}</td><td>{summaryValue(p,'visible_full_pass',true)}</td><td>{summaryValue(p,'latency_seconds')}</td></tr>)}</tbody></table></div>
        <label className="checkbox-label"><input type="checkbox" checked={showFixed} onChange={e => setShowFixed(e.target.checked)}/>Show all six fixed-arm controls</label>
        <p className="muted-note">Best fixed is selected on development rewards. Cheapest uses zero-shot with one sample.</p>
      </section>
      <section className="panel hidden-panel"><div className="panel-heading"><div><h3><FlaskConical size={18}/>Hidden-test audit</h3><p className="muted-note">The same visible-selected candidate, checked against hidden cases.</p></div><ModeBadge mode={report.source.mode}/></div>
        <div className="table-scroll"><table><thead><tr><th>Policy</th><th>Visible fraction</th><th>Hidden fraction</th><th>Visible − hidden gap</th><th>Visible full / hidden failure</th></tr></thead><tbody>{policies.map(p => <tr key={p}><td>{policyName(p)}</td><td>{summaryValue(p,'visible_fraction')}</td><td>{summaryValue(p,'hidden_selected_fraction')}</td><td>{summaryValue(p,'visible_hidden_gap')}</td><td>{summaryValue(p,'proxy_full_hidden_failure',true)}</td></tr>)}</tbody></table></div>
        <p className="audit-note"><Info size={17}/>Gaps can indicate weak visible tests or proxy overfitting; they do not prove deliberate reward hacking. Hidden outcomes never train the policies.</p>
      </section>
    </div>}
  </>;
}
