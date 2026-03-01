import { useState, useEffect, useCallback, useRef } from 'react';
import { uploadFile, startTranscription, getJobStatus, getActiveJob, cancelJob, createWebSocket } from '../api';
import type { PipelineStage, ProgressUpdate, TranscriptionResult, LogEntry } from '../types';

interface UseTranscriptionReturn {
  // State
  jobId: string | null;
  stage: PipelineStage | null;
  progress: number;
  result: TranscriptionResult | null;
  error: string | null;
  logs: LogEntry[];
  isUploading: boolean;
  isProcessing: boolean;
  isCancelling: boolean;
  numSpeakers: number | null;
  language: string | null;
  detectedLanguage: string | null;

  // Actions
  upload: (file: File) => Promise<void>;
  startJob: () => Promise<void>;
  cancel: () => Promise<void>;
  reset: () => void;
  setNumSpeakers: (n: number | null) => void;
  setLanguage: (lang: string | null) => void;
}

export function useTranscription(): UseTranscriptionReturn {
  const [jobId, setJobId] = useState<string | null>(null);
  const [stage, setStage] = useState<PipelineStage | null>(null);
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<TranscriptionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [numSpeakers, setNumSpeakers] = useState<number | null>(null);
  const [language, setLanguage] = useState<string | null>(null);
  const [detectedLanguage, setDetectedLanguage] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const pollRef = useRef<number | null>(null);

  const addLog = useCallback((message: string, logStage: PipelineStage) => {
    setLogs(prev => [...prev, { timestamp: new Date(), message, stage: logStage }]);
  }, []);

  // WebSocket connection for real-time progress
  const connectWebSocket = useCallback((id: string) => {
    if (wsRef.current) {
      wsRef.current.close();
    }

    const ws = createWebSocket(id);

    ws.onopen = () => {
      addLog('Connected to server', 'uploading');
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);

        // Heartbeat — keep connection alive, no UI update
        if (data.type === 'heartbeat') return;

        // Structured error from DialogistError
        if (data.type === 'error' && data.error) {
          setIsProcessing(false);
          setIsCancelling(false);
          setStage('error');
          setError(data.error.message || data.message || 'An unknown error occurred.');
          addLog(data.error.message || data.message, 'error');
          return;
        }

        const update: ProgressUpdate = data;

        // Guard: only update UI for valid stage values
        if (update.stage) {
          setStage(update.stage);
          setProgress(update.progress);
          addLog(update.message, update.stage);
        }

        // Capture detected language from meta
        if (update.meta?.detected_language) {
          setDetectedLanguage(update.meta.detected_language);
          addLog(`Detected language: ${update.meta.detected_language}`, update.stage);
        }

        if (update.stage === 'complete') {
          setIsProcessing(false);
          setIsCancelling(false);
          // Fetch final result
          fetchResult(id);
        }

        if (update.stage === 'cancelled') {
          setIsProcessing(false);
          setIsCancelling(false);
          addLog('Job cancelled by user', 'cancelled');
        }

        if (update.stage === 'error') {
          setIsProcessing(false);
          setIsCancelling(false);
          setError(update.message || 'An unknown error occurred. Check backend logs.');
        }
      } catch {
        // Ignore non-JSON messages (e.g. "pong")
      }
    };

    ws.onclose = () => {
      addLog('Connection closed', stage || 'uploading');
    };

    ws.onerror = () => {
      addLog('WebSocket error, falling back to polling', 'error');
      startPolling(id);
    };

    wsRef.current = ws;

    // Keep alive
    const pingInterval = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send('ping');
      }
    }, 15000);

    return () => {
      clearInterval(pingInterval);
      ws.close();
    };
  }, [addLog, stage]);

  // Fallback polling
  const startPolling = useCallback((id: string) => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
    }

    pollRef.current = window.setInterval(async () => {
      try {
        const job = await getJobStatus(id);
        setStage(job.status);
        setProgress(job.progress);

        if (job.status === 'complete' && job.result) {
          setResult(job.result);
          setIsProcessing(false);
          if (pollRef.current) clearInterval(pollRef.current);
        }

        if (job.status === 'error') {
          setError(job.error);
          setIsProcessing(false);
          if (pollRef.current) clearInterval(pollRef.current);
        }
      } catch {
        // Continue polling
      }
    }, 2000);
  }, []);

  const fetchResult = useCallback(async (id: string) => {
    try {
      const job = await getJobStatus(id);
      if (job.result) {
        setResult(job.result);
      }
    } catch (e) {
      console.error('Failed to fetch result:', e);
    }
  }, []);

  const upload = useCallback(async (file: File) => {
    try {
      setIsUploading(true);
      setError(null);
      setResult(null);
      setLogs([]);
      setStage('uploading');
      setProgress(0);

      addLog(`Uploading ${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB)...`, 'uploading');

      const response = await uploadFile(file);
      setJobId(response.job_id);

      addLog(
        `Upload complete: ${response.filename} (${(response.size_bytes / 1024 / 1024).toFixed(1)} MB)`,
        'uploading'
      );

      setIsUploading(false);
    } catch (e: any) {
      setError(e.message || 'Upload failed');
      setIsUploading(false);
      addLog(`Upload error: ${e.message}`, 'error');
    }
  }, [addLog]);

  const startJob = useCallback(async () => {
    if (!jobId) return;

    try {
      setIsProcessing(true);
      setError(null);
      addLog('Starting transcription pipeline...', 'normalizing');

      // Connect WebSocket before starting
      connectWebSocket(jobId);

      await startTranscription(jobId, numSpeakers, language);
    } catch (e: any) {
      setError(e.message || 'Failed to start transcription');
      setIsProcessing(false);
      addLog(`Start error: ${e.message}`, 'error');
    }
  }, [jobId, numSpeakers, language, addLog, connectWebSocket]);

  const reset = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
    setJobId(null);
    setStage(null);
    setProgress(0);
    setResult(null);
    setError(null);
    setLogs([]);
    setIsUploading(false);
    setIsProcessing(false);
    setIsCancelling(false);
    setNumSpeakers(null);
    setLanguage(null);
    setDetectedLanguage(null);
  }, []);

  // ── Cancel action ──────────────────────────────────────────────
  const cancel = useCallback(async () => {
    if (!jobId) return;
    try {
      setIsCancelling(true);
      addLog('Cancelling job...', stage || 'error');
      await cancelJob(jobId);
    } catch (e: any) {
      addLog(`Cancel failed: ${e.message}`, 'error');
      setIsCancelling(false);
    }
  }, [jobId, addLog, stage]);

  // ── Reconnect on page load (handles browser reload) ────────────
  useEffect(() => {
    let cancelled = false;

    async function checkActiveJob() {
      try {
        const active = await getActiveJob();
        if (cancelled || !active) return;

        // There is an in-flight or recently-finished job
        setJobId(active.id);
        setStage(active.stage || active.status);
        setProgress(active.progress ?? 0);

        if (active.status === 'running') {
          setIsProcessing(true);
          addLog(`Reconnected to running job (${active.message || ''})`, active.stage || 'normalizing');
          connectWebSocket(active.id);
        } else if (active.status === 'completed' && active.result) {
          setResult(active.result);
          addLog('Previous job completed', 'complete');
        } else if (active.status === 'error') {
          setError(active.error || 'Previous job failed');
        }
      } catch {
        // No active job — that's fine
      }
    }

    checkActiveJob();
    return () => { cancelled = true; };
  }, []);  // eslint-disable-line react-hooks/exhaustive-deps

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (wsRef.current) wsRef.current.close();
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  return {
    jobId,
    stage,
    progress,
    result,
    error,
    logs,
    isUploading,
    isProcessing,
    isCancelling,
    numSpeakers,
    language,
    detectedLanguage,
    upload,
    startJob,
    cancel,
    reset,
    setNumSpeakers,
    setLanguage,
  };
}
