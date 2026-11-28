import type { components } from './schema';

type Models = components['schemas'];
export type TaskOption = Models['TaskOption'];
export type Health = Models['HealthResponse'];
export type Learner = Models['LearnerResponse'];
export type Generated = Models['GenerateResponse'];
export type Evaluation = Models['EvaluationResponse'];
export type Source = Models['EvaluationSource'];
export type CurvePoint = Models['CurvePoint'];

export class ApiError extends Error {
  constructor(message: string, public status: number, public requestId?: string) { super(message); }
}

const base = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try { response = await fetch(`${base}/api/v1${path}`, init); }
  catch { throw new ApiError('Cannot reach the API. Check that the backend is running, then retry.', 0); }
  if (!response.ok) {
    let error: Models['ErrorResponse'] | undefined;
    try { error = await response.json(); } catch { /* A proxy may return a non-JSON error. */ }
    throw new ApiError(error?.error.message || 'The request could not be completed.', response.status, error?.error.request_id);
  }
  return response.json() as Promise<T>;
}

export const api = {
  tasks: () => request<Models['TaskList']>('/tasks'),
  health: () => request<Health>('/health'),
  learner: () => request<Learner>('/learner'),
  sources: () => request<Models['SourceList']>('/evaluations'),
  generate: (body: Models['GenerateInput'], key: string) => request<Generated>('/generate', {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key }, body: JSON.stringify(body),
  }),
  evaluate: (source_id: string, train_rounds: number) => request<Evaluation>('/evaluations', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source_id, train_rounds }),
  }),
};
