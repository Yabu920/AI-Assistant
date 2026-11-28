import type { ReactNode } from 'react';
import { AlertCircle, LoaderCircle, Inbox } from 'lucide-react';

export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'teal' | 'amber' | 'red' }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}
export function ModeBadge({ mode, provider }: { mode: 'simulated' | 'measured'; provider?: string }) {
  return <Badge tone={mode === 'simulated' || provider === 'mock' ? 'amber' : 'teal'}>
    {mode === 'simulated' ? 'Simulated' : provider === 'mock' ? 'Measured · mock provider' : 'Measured'}
  </Badge>;
}
export function Empty({ title, children, compact = false }: { title: string; children: ReactNode; compact?: boolean }) {
  return <div className={`empty ${compact ? 'empty-compact' : ''}`}><div className="empty-icon"><Inbox size={24}/></div>
    <h3>{title}</h3><p>{children}</p></div>;
}
export function ErrorNotice({ message, retry }: { message: string; retry?: () => void }) {
  return <div role="alert" className="error-notice"><AlertCircle size={19}/><div className="min-w-0"><p>{message}</p>
    {retry && <button className="text-action mt-2" onClick={retry}>Retry connection</button>}</div></div>;
}
export function Loading({ text }: { text: string }) {
  return <span className="inline-flex items-center gap-2" role="status"><LoaderCircle className="animate-spin" size={17}/>{text}</span>;
}
export function Stat({ label, value, note }: { label: string; value: ReactNode; note: string }) {
  return <div className="panel stat"><p className="text-muted">{label}</p><div className="stat-value">{value}</div><p className="stat-note">{note}</p></div>;
}
export function armLabel(id: string) {
  const [mode, , count] = id.split('_');
  return `${mode === 'few' ? 'Few-shot' : 'Zero-shot'} · ${count}`;
}
export const policyLabel: Record<string, string> = {
  ucb: 'UCB adaptive', random: 'Uniform random', cheapest: 'Cheapest', best_fixed_dev: 'Best fixed (dev)',
};
export function policyName(value: string) { return policyLabel[value] || armLabel(value.replace('fixed_', '')); }
export const number = (value: number, digits = 3) => value.toFixed(digits);
export const percent = (value: number) => `${(value * 100).toFixed(1)}%`;
