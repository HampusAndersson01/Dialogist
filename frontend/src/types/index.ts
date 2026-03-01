// ── Pipeline stage (progress bar visualization) ─────────────────────────
export type PipelineStage =
  | 'uploading'
  | 'normalizing'
  | 'vad'
  | 'diarizing'
  | 'segmenting'
  | 'transcribing'
  | 'assembling'
  | 'complete'
  | 'cancelled'
  | 'cancelling'
  | 'error';

// ── Job status (persisted in job.json) ──────────────────────────────────
export type JobStatus =
  | 'queued'
  | 'running'
  | 'cancelling'
  | 'cancelled'
  | 'completed'
  | 'error';

// ── WebSocket messages ──────────────────────────────────────────────────
export interface ProgressUpdate {
  type?: string;
  stage: PipelineStage;
  progress: number;
  message: string;
  detail?: string;
  meta?: {
    segments?: number;
    speakers?: number;
    overlaps?: number;
    duration_seconds?: number;
    interview_mode?: boolean;
    detected_language?: string;
    detected_language_code?: string;
  };
  ts?: number;
}

export interface JobUpdateMessage {
  type: 'job_update';
  job: JobSummary;
}

// ── Transcript data ─────────────────────────────────────────────────────
export interface TranscribedSegment {
  speaker: string;
  start: number;
  end: number;
  text: string;
  confidence: number;
  overlap: boolean;
}

export interface TranscriptionResult {
  segments: TranscribedSegment[];
  duration: number;
  speakers: string[];
  language: string;
  detected_language?: string;
}

// ── Job types ───────────────────────────────────────────────────────────
export interface JobSummary {
  id: string;
  filename: string;
  status: JobStatus;
  language: string | null;
  num_speakers: number | null;
  progress: number;
  message: string;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  duration_seconds: number | null;
  error: string | null;
}

export interface JobDetail extends JobSummary {
  result?: TranscriptionResult;
}

// ── UI helpers ──────────────────────────────────────────────────────────
export interface LogEntry {
  timestamp: Date;
  message: string;
  stage: PipelineStage;
}

export interface UploadResponse {
  job_id: string;
  status: string;
  filename: string;
}

// ── System State Types ──────────────────────────────────────────────────
export type SystemStatus = 'starting' | 'ready' | 'error';

export interface SystemError {
  code: string;
  message: string;
  retryable: boolean;
}

export interface SystemState {
  status: SystemStatus;
  error?: SystemError;
}

export interface Language {
  code: string;
  name: string;
}
