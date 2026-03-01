const API_BASE = '/api';

/**
 * Safe fetch wrapper that validates responses are JSON and provides
 * clear error messages when they aren't (e.g. HTML from SPA fallback).
 */
async function safeFetch(url: string, options?: RequestInit): Promise<Response> {
  const res = await fetch(url, options);

  if (!res.ok) {
    const contentType = res.headers.get('content-type');
    if (contentType?.includes('application/json')) {
      const error = await res.json();
      throw new Error(error.detail || error.error || `HTTP ${res.status}`);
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
      `Expected JSON response but received ${contentType || 'unknown'}. ` +
      `Body: ${text.slice(0, 200)}`
    );
  }

  return res.json();
}

export async function uploadFile(file: File): Promise<{ job_id: string; filename: string; size_bytes: number }> {
  const formData = new FormData();
  formData.append('file', file);

  return safeFetchJson(`${API_BASE}/upload`, {
    method: 'POST',
    body: formData,
  });
}

export async function startTranscription(
  jobId: string,
  numSpeakers?: number | null,
  language?: string | null,
): Promise<{ job_id: string; status: string }> {
  const body: Record<string, unknown> = {};
  if (numSpeakers != null) body.num_speakers = numSpeakers;
  if (language != null && language !== '') body.language = language;

  const options: RequestInit = { method: 'POST' };
  if (Object.keys(body).length > 0) {
    options.headers = { 'Content-Type': 'application/json' };
    options.body = JSON.stringify(body);
  }
  return safeFetchJson(`${API_BASE}/transcribe/${jobId}`, options);
}

export async function getJobStatus(jobId: string): Promise<any> {
  return safeFetchJson(`${API_BASE}/job/${jobId}`);
}

export async function getActiveJob(): Promise<any | null> {
  const res = await safeFetch(`${API_BASE}/job/active`);
  const contentType = res.headers.get('content-type');
  if (!contentType?.includes('application/json')) return null;
  const data = await res.json();
  return data;  // null when no active job
}

export async function cancelJob(jobId: string): Promise<{ status: string }> {
  return safeFetchJson(`${API_BASE}/job/${jobId}/cancel`, { method: 'POST' });
}

export function getDownloadUrl(jobId: string, format: string): string {
  return `${API_BASE}/job/${jobId}/download/${format}`;
}

export function createWebSocket(jobId: string): WebSocket {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host;
  return new WebSocket(`${protocol}//${host}/ws/${jobId}`);
}

// ── System Status & Retry ───────────────────────────────────────────────

export interface SystemError {
  code: string;
  message: string;
  retryable: boolean;
}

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
