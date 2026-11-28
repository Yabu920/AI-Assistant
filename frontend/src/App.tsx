import { lazy, Suspense, useCallback, useEffect, useState } from 'react';
import { Activity, BookOpen, ChartLine, Code2, Database, Layers3, RefreshCw, ShieldCheck } from 'lucide-react';
import { api, type Health, type Learner, type Source, type TaskOption } from './api/client';
import { Badge, ErrorNotice, Loading, Stat, number } from './components/ui';
import Workspace from './features/Workspace';
const Learning = lazy(() => import('./features/Learning'));

export default function App() {
  const [page, setPage] = useState<'workspace' | 'learning'>('workspace');
  const [learningVisited, setLearningVisited] = useState(false);
  const [tasks, setTasks] = useState<TaskOption[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [learner, setLearner] = useState<Learner | null>(null);
  const [sources, setSources] = useState<Source[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const load = useCallback(async () => {
    setLoading(true); setError('');
    try {
      const [taskData, healthData, learnerData, sourceData] = await Promise.all([api.tasks(), api.health(), api.learner(), api.sources()]);
      setTasks(taskData.tasks); setHealth(healthData); setLearner(learnerData); setSources(sourceData.sources);
    } catch (error) { setError(error instanceof Error ? error.message : 'Could not load the workspace.'); }
    finally { setLoading(false); }
  }, []);
  useEffect(() => { void load(); }, [load]);
  const refreshLearner = async () => setLearner(await api.learner());
  const mean = learner?.history.length ? learner.history.reduce((s,r) => s+r.elapsed_seconds,0)/learner.history.length : null;
  const best = learner?.arms.filter(a => a.pulls).reduce((max,a) => Math.max(max,a.mean_reward),0);
  const docs = `${(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/,'')}/docs`;
  return <div className="app-shell">
    <aside className="sidebar"><a href="#workspace" className="brand" onClick={() => setPage('workspace')}><span className="brand-mark"><Code2 size={24}/></span><span>adaptive<span className="brand-subtitle">CODE GENERATION LAB</span></span></a>
      <div className="nav-caption">WORKSPACE</div><nav aria-label="Main navigation"><button className={page === 'workspace' ? 'selected' : ''} onClick={() => setPage('workspace')}><Code2 size={19}/>Code workspace</button><button className={page === 'learning' ? 'selected' : ''} onClick={() => { setLearningVisited(true); setPage('learning'); }}><ChartLine size={19}/>Learning dashboard</button></nav>
      <div className="sidebar-method"><Layers3 size={22}/><h3>Six strategies. One learner.</h3><p>Zero-shot and few-shot generation, guided by UCB rewards.</p><div className="method-line"><span>ZERO-SHOT</span><span>1 · 3 · 5</span></div><div className="method-line"><span>FEW-SHOT</span><span>1 · 3 · 5</span></div></div>
      <div className="sidebar-footer"><ShieldCheck size={17}/><div>Local research environment<span>Isolated execution · server-owned keys</span></div></div>
    </aside>
    <div className="main-shell"><header className="topbar"><div className="breadcrumb">Lab<span>/</span><strong>{page === 'workspace' ? 'Code workspace' : 'Learning dashboard'}</strong></div><div className="topbar-actions"><Badge tone={error || health && !health.sandbox_available ? 'amber' : health ? 'teal' : 'neutral'}>{loading ? 'Connecting…' : error ? 'API offline' : health?.sandbox_available ? 'Docker ready' : 'Docker unavailable'}</Badge><a href={docs} target="_blank" rel="noreferrer" className="docs-link"><BookOpen size={16}/>API reference</a><button className="icon-button" aria-label="Refresh connection" onClick={load} disabled={loading}><RefreshCw size={17} className={loading ? 'animate-spin' : ''}/></button></div></header>
      <main><div className="overview-stats"><Stat label="Learner updates" value={learner?.total_pulls ?? '—'} note="Completed development batches"/><Stat label="Best mean reward" value={learner?.total_pulls ? number(best || 0) : '—'} note="Normalized on a 0–1 scale"/><Stat label="Recent mean elapsed" value={mean === null ? '—' : `${number(mean,2)}s`} note="Up to 100 measured updates"/><Stat label="Task collection" value={tasks.length || '—'} note="Demo, development & held-out"/></div>
        {error && <div className="mb-6"><ErrorNotice message={error} retry={load}/></div>}
        {loading && !tasks.length ? <section className="panel startup-loading"><Loading text="Connecting to your research workspace…"/></section> : <>
          <div hidden={page !== 'workspace'}><Workspace tasks={tasks} health={health} learner={learner} onUpdated={refreshLearner}/></div>
          {learningVisited && <div hidden={page !== 'learning'}><Suspense fallback={<section className="panel startup-loading"><Loading text="Loading learning dashboard…"/></section>}><Learning learner={learner} sources={sources}/></Suspense></div>}
        </>}
        <footer className="page-footer"><span><Activity size={14}/>Adaptive AI Code Generation Assistant</span><span><Database size={14}/>{health?.provider === 'mock' ? 'Mock provider · not LLM performance' : health ? health.model_name : 'Waiting for API'}</span></footer>
      </main>
    </div>
  </div>;
}
