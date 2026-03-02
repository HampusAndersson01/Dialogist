import type { JobDetail, JobSummary, SystemError, AppSettings, SettingsUpdateResponse } from './types';

const API_BASE = '/api';

// ── Fetch helpers ────────────────────────────────────────────────────────

async function safeFetch(url: string, options?: RequestInit): Promise<Response> {
  const res = await fetch(url, options);
  if (!res.ok) {
    const contentType = res.headers.get('content-type');
    if (contentType?.includes('application/json')) {
      const error = await res.json();
      throw new Error(error.detail || error.error?.message || `HTTP ${res.status}`);
    }
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
  }
  return res;
}

async function safeFetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await safeFetch(url, options);
  const contentType = res.headers.get('content-type');
  if (!contentType?.includes('application/json')) {
    const text = await res.text();
    throw new Error(
      `Expected JSON but received ${contentType || 'unknown'}. Body: ${text.slice(0, 200)}`
    );
  }
  return res.json();
}

// ── Job API ──────────────────────────────────────────────────────────────

/** Upload file + create a queued job in one request. */
export async function createJob(
  file: File,
  numSpeakers?: number | null,
  language?: string | null,
): Promise<{ job_id: string; status: string; filename: string }> {
  const formData = new FormData();
  formData.append('file', file);
  if (numSpeakers != null) formData.append('num_speakers', numSpeakers.toString());
  if (language != null && language !== '') formData.append('language', language);

  return safeFetchJson(`${API_BASE}/jobs`, {
    method: 'POST',
    body: formData,
  });
}

/** List all jobs (history), newest first. */
export async function fetchJobs(): Promise<JobSummary[]> {
  return safeFetchJson(`${API_BASE}/jobs`);
}

/** Get full job detail including result for completed jobs. */
export async function fetchJob(jobId: string): Promise<JobDetail> {
  return safeFetchJson(`${API_BASE}/jobs/${jobId}`);
}

/** Cancel a queued or running job. */
export async function cancelJob(jobId: string): Promise<{ status: string }> {
  return safeFetchJson(`${API_BASE}/jobs/${jobId}/cancel`, { method: 'POST' });
}

/** Retry a failed/cancelled/completed job (creates new job).
 *  Optionally override num_speakers for the retry. */
export async function retryJob(
  jobId: string,
  numSpeakers?: number | null,
): Promise<{ job_id: string; status: string }> {
  const options: RequestInit = { method: 'POST' };
  if (numSpeakers != null) {
    options.headers = { 'Content-Type': 'application/json' };
    options.body = JSON.stringify({ num_speakers: numSpeakers });
  }
  return safeFetchJson(`${API_BASE}/jobs/${jobId}/retry`, options);
}

/** Delete a job and all its files. */
export async function deleteJob(jobId: string): Promise<{ status: string }> {
  return safeFetchJson(`${API_BASE}/jobs/${jobId}`, { method: 'DELETE' });
}

/** Build the download URL for a given format. */
export function getDownloadUrl(jobId: string, format: string): string {
  return `${API_BASE}/jobs/${jobId}/download/${format}`;
}

/** Create a WebSocket connection for real-time job progress. */
export function createWebSocket(jobId: string): WebSocket {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host;
  return new WebSocket(`${protocol}//${host}/ws/${jobId}`);
}

// ── System API ───────────────────────────────────────────────────────────

export interface SystemStatusResponse {
  status: 'starting' | 'ready' | 'error';
  error?: SystemError;
}

export async function getSystemStatus(): Promise<SystemStatusResponse> {
  return safeFetchJson(`${API_BASE}/system/status`);
}

export async function systemRetry(): Promise<SystemStatusResponse> {
  return safeFetchJson(`${API_BASE}/system/retry`, { method: 'POST' });
}

export interface LanguageOption {
  code: string;
  name: string;
}

export async function fetchLanguages(): Promise<LanguageOption[]> {
  return safeFetchJson(`${API_BASE}/system/languages`);
}

// ── Settings API ─────────────────────────────────────────────────────────

export async function fetchSettings(): Promise<AppSettings> {
  return safeFetchJson(`${API_BASE}/settings`);
}

export async function updateSettings(settings: AppSettings): Promise<SettingsUpdateResponse> {
  const res = await fetch(`${API_BASE}/settings`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(settings),
  });
  const data = await res.json();
  if (!res.ok) {
    throw data;
  }
  return data;
}

/** Reset all settings to factory defaults. */
export async function resetSettings(): Promise<SettingsUpdateResponse> {
  return safeFetchJson(`${API_BASE}/settings/reset`, { method: 'POST' });
}

/** Get factory-default settings without applying them. */
export async function fetchDefaultSettings(): Promise<AppSettings> {
  return safeFetchJson(`${API_BASE}/settings/defaults`);
}
