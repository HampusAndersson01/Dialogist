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

export interface Job {
  id: string;
  filename: string;
  file_path: string;
  status: PipelineStage;
  progress: number;
  result: TranscriptionResult | null;
  error: string | null;
}

export interface UploadResponse {
  job_id: string;
  filename: string;
  size_bytes: number;
}

export interface LogEntry {
  timestamp: Date;
  message: string;
  stage: PipelineStage;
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
