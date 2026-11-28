import { useEffect, useRef, useState } from 'react';
import { Code2, Copy, Check, Play, ShieldCheck, Sparkles, Clock3, FlaskConical, Info } from 'lucide-react';
import { api, ApiError, type Generated, type Health, type Learner, type TaskOption } from '../api/client';
import { Badge, Empty, ErrorNotice, Loading, ModeBadge, armLabel, number, percent } from '../components/ui';

export default function Workspace({ tasks, health, learner, onUpdated }: {
  tasks: TaskOption[]; health: Health | null; learner: Learner | null; onUpdated: () => Promise<void>;
}) {
  const [taskId, setTaskId] = useState('');
  const [seed, setSeed] = useState(42);
  const [result, setResult] = useState<Generated | null>(null);
  const [candidateId, setCandidateId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState('');
  const pending = useRef<{ taskId: string; seed: number; key: string } | null>(null);
  const running = useRef(false);
  useEffect(() => { if (!taskId && tasks.length) setTaskId((tasks.find(t => t.split === 'development') || tasks[0]).id); }, [tasks, taskId]);
  const task = tasks.find(t => t.id === taskId);
  const candidate = result?.candidates.find(c => c.candidate.id === candidateId) || result?.candidates[0];
  function clearResult() { setResult(null); setError(''); pending.current = null; setCopyError(''); }

  async function generate() {
    if (!task || running.current) return;
    running.current = true; setBusy(true); setError(''); setResult(null); setCopied(false); setCopyError('');
    if (!pending.current || pending.current.taskId !== taskId || pending.current.seed !== seed) {
      pending.current = { taskId, seed, key: crypto.randomUUID() };
    }
    try {
      const response = await api.generate({ task_id: taskId, seed }, pending.current.key);
      setResult(response); setCandidateId(response.selected_candidate_id);
      pending.current = null;
      try { await onUpdated(); } catch { setError('Run completed, but learner statistics could not be refreshed. Refresh the connection to reload them.'); }
    } catch (error) {
      setError(error instanceof Error ? error.message : 'The run could not be completed.');
      // Unknown network outcomes retain the key; a retry cannot apply reward twice.
      if (error instanceof ApiError && error.status !== 0) pending.current = null;
    } finally { running.current = false; setBusy(false); }
  }
  async function copy() {
    if (!candidate) return;
    try { await navigator.clipboard.writeText(candidate.candidate.source_code); setCopied(true); setCopyError(''); }
    catch { setCopyError('Clipboard is unavailable. Select the code to copy it.'); }
  }

  return <>
    <div className="page-heading"><div><div className="eyebrow">BUILD & EXPERIMENT</div><h1>Code workspace</h1>
      <p>Turn a task into tested Python, with a strategy that learns.</p></div><Badge><ShieldCheck size={14}/>Docker isolation</Badge></div>
    <div className="workspace-grid">
      <section className="panel task-panel" aria-labelledby="task-heading">
        <div className="panel-heading"><h2 id="task-heading">Configure a run</h2><FlaskConical size={18} className="text-muted"/></div>
        <label htmlFor="task">Python task</label>
        <select id="task" value={taskId} disabled={busy || !tasks.length} onChange={event => { setTaskId(event.target.value); clearResult(); }}>
          {!tasks.length && <option value="">No tasks available</option>}
          {(['development', 'demonstration', 'test'] as const).map(split => <optgroup key={split} label={split === 'test' ? 'Held-out · frozen learner' : split === 'demonstration' ? 'Demonstrations · practice' : 'Development · learner updates'}>
            {tasks.filter(t => t.split === split).map(t => <option key={t.id} value={t.id}>{t.id.replaceAll('_', ' ')}</option>)}
          </optgroup>)}
        </select>
        {task && <div className="task-brief"><Badge tone={task.updates_learner ? 'teal' : 'neutral'}>{task.split === 'test' ? 'Held-out' : task.split}</Badge>
          <p>{task.instruction}</p></div>}
        <div className="field-row"><label htmlFor="seed">Random seed</label><span className="text-muted text-sm">Reproducible requests</span></div>
        <input id="seed" type="number" min={0} max={2147483647} step={1} disabled={busy} value={seed}
          onChange={event => { setSeed(Number(event.target.value)); clearResult(); }}/>
        <div className="strategy-info"><span className="icon-tile"><Sparkles size={19}/></span><div><h3>{task?.split === 'test' ? 'Frozen best strategy' : 'Adaptive strategy'}</h3>
          <p>{task?.split === 'test' ? 'Uses the best learned mean. No updates.' : 'UCB balances exploration and reward.'}</p></div></div>
        <div className="strategy-chips">{(learner?.arms || []).map(a => <span key={a.arm_id}>{armLabel(a.arm_id)}</span>)}</div>
        <button className="primary-button w-full mt-5" disabled={busy || !task || !Number.isInteger(seed) || seed < 0 || seed > 2147483647} onClick={generate}>
          {busy ? <Loading text="Running in Docker…"/> : <><Play size={16}/>{pending.current ? 'Retry request' : 'Generate & test'}</>}
        </button>
        <p className="run-note"><ShieldCheck size={15}/>{task?.updates_learner ? 'One learner update per completed batch.' : 'This task does not update the learner.'}</p>
        {health && !health.generation_enabled && <div className="inline-notice"><Info size={16}/><p>{health.sandbox_available ? 'HTTP model calls are disabled on the server.' : 'Docker is not ready. Runs will stop before generation.'}</p></div>}
        {health?.provider === 'mock' && <p className="muted-note">Mock provider returns placeholder code. It is not an LLM performance result.</p>}
      </section>

      <div className="workspace-output min-w-0">
        {error && <ErrorNotice message={error}/>}
        <section className="code-panel" aria-labelledby="code-heading" aria-busy={busy}>
          <div className="code-toolbar"><div className="flex items-center gap-2"><Code2 size={18}/><h2 id="code-heading">Generated solution</h2><span className="code-language">Python</span></div>
            {candidate && <button className="code-copy" onClick={copy} aria-label="Copy generated code">{copied ? <Check size={15}/> : <Copy size={15}/>}<span>{copied ? 'Copied' : 'Copy'}</span></button>}</div>
          {result && result.candidates.length > 1 && <div className="candidate-tabs" role="group" aria-label="Generated candidates">{result.candidates.map((c, index) =>
            <button key={c.candidate.id} className={candidate?.candidate.id === c.candidate.id ? 'active' : ''} onClick={() => { setCandidateId(c.candidate.id); setCopied(false); }}>Candidate {index+1}<span>{percent(c.pass_fraction)}</span></button>)}</div>}
          {candidate ? <div className="code-content" tabIndex={0} aria-label="Generated Python source">{candidate.candidate.source_code.split('\n').map((line, index) =>
            <div className="code-line" key={index}><span className="line-number" aria-hidden="true">{index+1}</span><code>{line || ' '}</code></div>)}</div>
            : <div className="code-empty"><div className="code-empty-mark"><Code2 size={33}/></div><h3>{busy ? 'Working on your solution' : 'Your next solution starts here'}</h3>
              <p>{busy ? 'Generating candidates and running isolated tests. This can take a moment.' : 'Choose a task and generate a batch to inspect the code and its results.'}</p>
              {busy && <div className="code-progress"><span/></div>}</div>}
          <div className="code-footer"><span>Read-only source</span>{result ? <ModeBadge mode={result.mode} provider={result.provider}/> : <span>No code has been executed</span>}</div>
        </section>
        {copyError && <p role="status" className="text-muted text-sm">{copyError}</p>}
        <section className="panel results-panel" aria-labelledby="result-heading">
          <div className="panel-heading"><h2 id="result-heading">Run results</h2>{result && <Badge tone={result.replayed ? 'neutral' : 'teal'}>{result.replayed ? 'Run restored' : result.learner_updated ? 'Learner updated' : 'Learner frozen'}</Badge>}</div>
          {!result ? <Empty title="Ready when you are" compact>Test results and rewards appear after a completed isolated run.</Empty> : <>
            <div className="result-stats"><div><span>Selected strategy</span><strong>{armLabel(result.arm.id)} {result.arm.sample_count === 1 ? 'sample' : 'samples'}</strong></div>
              <div><span>Normalized reward</span><strong className="text-teal">{number(result.reward.value)}</strong></div>
              <div><span>Raw reward</span><strong>{number(result.reward.raw_value)}</strong></div><div><span className="inline-flex items-center gap-1"><Clock3 size={13}/>Elapsed</span><strong>{number(result.reward.elapsed_seconds, 2)}s</strong></div></div>
            {result.generation_error && <p className="inline-notice">Some samples could not be generated. Completed candidates are shown below.</p>}
            {result.replayed && <p className="inline-notice">Existing run restored. Its reward was not applied again.</p>}
            {!result.candidates.length ? <p className="muted-note">No valid candidates were returned. Missing slots receive a zero test-pass fraction.</p> :
              <div className="table-scroll"><table><thead><tr><th>Candidate</th><th>Test outcome</th><th>Pass fraction</th><th>Status</th></tr></thead>
                <tbody>{result.candidates.map((c, index) => <tr key={c.candidate.id}><td>Candidate {index+1}{c.candidate.id === result.selected_candidate_id && <span className="best-label">Best visible</span>}</td>
                  <td>{c.test_result.passed} / {c.test_result.total} passed</td><td>{percent(c.pass_fraction)}</td><td><Badge tone={c.test_result.status === 'completed' && c.pass_fraction === 1 ? 'teal' : 'amber'}>{c.test_result.status.replaceAll('_', ' ')}</Badge></td></tr>)}</tbody></table></div>}
            <p className="muted-note mt-3">Reward = best visible pass fraction − λ × elapsed seconds, normalized for UCB. {health && `λ = ${health.time_penalty}; horizon = ${health.normalization_seconds}s.`}</p>
          </>}
        </section>
      </div>
    </div>
  </>;
}
