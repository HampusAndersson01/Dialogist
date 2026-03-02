import { useState, useEffect, useCallback, useRef } from 'react';
import {
  createJob as apiCreateJob,
  fetchJobs,
  fetchJob,
  cancelJob as apiCancelJob,
  retryJob as apiRetryJob,
  deleteJob as apiDeleteJob,
  createWebSocket,
} from '../api';
import type {
  PipelineStage,
  ProgressUpdate,
  TranscriptionResult,
  LogEntry,
  JobSummary,
  JobStatus,
} from '../types';

export interface UseTranscriptionReturn {
  // Active job
  jobId: string | null;
  stage: PipelineStage | null;
  progress: number;
  result: TranscriptionResult | null;
  error: string | null;
  logs: LogEntry[];
  isSubmitting: boolean;
  isProcessing: boolean;
  isCancelling: boolean;
  detectedLanguage: string | null;
  singleSpeakerSuggestion: boolean;
  collapseRecovered: boolean;

  // File selection & settings
  selectedFile: File | null;
  numSpeakers: number | null;
  language: string | null;
  selectFile: (file: File) => void;
  setNumSpeakers: (n: number | null) => void;
  setLanguage: (lang: string | null) => void;

  // Job history
  jobs: JobSummary[];
  refreshJobs: () => Promise<void>;

  // Actions
  submit: () => Promise<void>;
  cancel: (jobId?: string) => Promise<void>;
  retry: (jobId: string, numSpeakers?: number | null) => Promise<void>;
  deleteJob: (jobId: string) => Promise<void>;
  viewJob: (jobId: string) => Promise<void>;
  reset: () => void;
}

export function useTranscription(): UseTranscriptionReturn {
  // ── Active-job state ────────────────────────────────────────────────
  const [jobId, setJobId] = useState<string | null>(null);
  const [stage, setStage] = useState<PipelineStage | null>(null);
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<TranscriptionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [detectedLanguage, setDetectedLanguage] = useState<string | null>(null);
  const [singleSpeakerSuggestion, setSingleSpeakerSuggestion] = useState(false);
  const [collapseRecovered, setCollapseRecovered] = useState(false);

  // ── File & settings ─────────────────────────────────────────────────
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [numSpeakers, setNumSpeakers] = useState<number | null>(null);
  const [language, setLanguage] = useState<string | null>(null);

  // ── Job history ─────────────────────────────────────────────────────
  const [jobs, setJobs] = useState<JobSummary[]>([]);

  const wsRef = useRef<WebSocket | null>(null);

  // ── Helpers ─────────────────────────────────────────────────────────

  const addLog = useCallback((message: string, logStage: PipelineStage) => {
    setLogs(prev => [...prev, { timestamp: new Date(), message, stage: logStage }]);
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const list = await fetchJobs();
      setJobs(list);
    } catch {
      // silently fail
    }
  }, []);

  // ── WebSocket ───────────────────────────────────────────────────────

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

        if (data.type === 'heartbeat') return;

        // ── Job state update ──
        if (data.type === 'job_update' && data.job) {
          const job = data.job as JobSummary;
          const st = job.status as JobStatus;

          if (st === 'running') {
            setIsProcessing(true);
          } else if (st === 'completed') {
            setIsProcessing(false);
            setIsCancelling(false);
            // Fetch full result
            fetchJobResult(id);
            refreshJobs();
          } else if (st === 'cancelled') {
            setIsProcessing(false);
            setIsCancelling(false);
            addLog('Job cancelled by user', 'cancelled');
            refreshJobs();
          } else if (st === 'error') {
            setIsProcessing(false);
            setIsCancelling(false);
            setError(job.error || 'An unknown error occurred');
            refreshJobs();
          }
          return;
        }

        // ── Structured error ──
        if (data.type === 'error' && data.error) {
          setIsProcessing(false);
          setIsCancelling(false);
          setStage('error');
          setError(data.error.message || data.message || 'An unknown error occurred.');
          addLog(data.error.message || data.message, 'error');
          return;
        }

        // ── Progress update ──
        if (data.stage) {
          const update: ProgressUpdate = data;
          setStage(update.stage);
          setProgress(update.progress);
          addLog(update.message, update.stage);

          if (update.meta?.detected_language) {
            setDetectedLanguage(update.meta.detected_language);
            addLog(`Detected language: ${update.meta.detected_language}`, update.stage);
          }

          // Track speaker collapse metadata from diarization stage
          if (update.meta?.single_speaker_auto) {
            setSingleSpeakerSuggestion(true);
          }
          if (update.meta?.collapse_recovered) {
            setCollapseRecovered(true);
            addLog('Speaker collapse detected and recovered automatically', update.stage);
          }

          if (update.stage === 'complete') {
            setIsProcessing(false);
            setIsCancelling(false);
            fetchJobResult(id);
            refreshJobs();
          }

          if (update.stage === 'cancelled') {
            setIsProcessing(false);
            setIsCancelling(false);
          }

          if (update.stage === 'error') {
            setIsProcessing(false);
            setIsCancelling(false);
            setError(update.message || 'An unknown error occurred.');
          }
        }
      } catch {
        // Ignore non-JSON (e.g. "pong")
      }
    };

    ws.onclose = () => {
      // silently handle
    };

    ws.onerror = () => {
      addLog('WebSocket error', 'error');
    };

    wsRef.current = ws;

    // Keep-alive ping
    const pingInterval = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send('ping');
      }
    }, 15000);

    return () => {
      clearInterval(pingInterval);
      ws.close();
    };
  }, [addLog, refreshJobs]);

  const fetchJobResult = useCallback(async (id: string) => {
    try {
      const detail = await fetchJob(id);
      if (detail.result) {
        setResult(detail.result);
      }
    } catch (e) {
      console.error('Failed to fetch result:', e);
    }
  }, []);

  // ── Actions ─────────────────────────────────────────────────────────

  const selectFile = useCallback((file: File) => {
    setSelectedFile(file);
    setError(null);
  }, []);

  const submit = useCallback(async () => {
    if (!selectedFile) return;
    try {
      setIsSubmitting(true);
      setError(null);
      setResult(null);
      setLogs([]);
      setStage('uploading');
      setProgress(0);
      setDetectedLanguage(null);
      setSingleSpeakerSuggestion(false);
      setCollapseRecovered(false);

      addLog(`Uploading ${selectedFile.name} (${(selectedFile.size / 1024 / 1024).toFixed(1)} MB)...`, 'uploading');

      const response = await apiCreateJob(selectedFile, numSpeakers, language);
      setJobId(response.job_id);
      setIsSubmitting(false);
      setIsProcessing(true);

      addLog(`Job created — queued`, 'uploading');

      // Connect WebSocket for progress
      connectWebSocket(response.job_id);
      refreshJobs();
    } catch (e: any) {
      setError(e.message || 'Failed to create job');
      setIsSubmitting(false);
      addLog(`Error: ${e.message}`, 'error');
    }
  }, [selectedFile, numSpeakers, language, addLog, connectWebSocket, refreshJobs]);

  const cancel = useCallback(async (cancelId?: string) => {
    const targetId = cancelId || jobId;
    if (!targetId) return;
    try {
      if (targetId === jobId) {
        setIsCancelling(true);
        addLog('Cancelling job...', stage || 'error');
      }
      await apiCancelJob(targetId);
      refreshJobs();
    } catch (e: any) {
      addLog(`Cancel failed: ${e.message}`, 'error');
      if (targetId === jobId) setIsCancelling(false);
    }
  }, [jobId, addLog, stage, refreshJobs]);

  const retry = useCallback(async (retryJobId: string, retryNumSpeakers?: number | null) => {
    try {
      const response = await apiRetryJob(retryJobId, retryNumSpeakers);
      // Switch to the new job
      setJobId(response.job_id);
      setStage('uploading');
      setProgress(0);
      setResult(null);
      setError(null);
      setLogs([]);
      setIsProcessing(true);
      setDetectedLanguage(null);
      setSingleSpeakerSuggestion(false);
      setCollapseRecovered(false);

      addLog(
        retryNumSpeakers
          ? `Retrying with ${retryNumSpeakers} speakers — new job created`
          : 'Retrying — new job created',
        'uploading',
      );
      connectWebSocket(response.job_id);
      refreshJobs();
    } catch (e: any) {
      setError(e.message || 'Retry failed');
    }
  }, [addLog, connectWebSocket, refreshJobs]);

  const deleteJobAction = useCallback(async (delJobId: string) => {
    try {
      await apiDeleteJob(delJobId);
      // If we were viewing this job, clear view
      if (delJobId === jobId) {
        setJobId(null);
        setResult(null);
        setStage(null);
        setError(null);
        setLogs([]);
      }
      refreshJobs();
    } catch (e: any) {
      setError(e.message || 'Delete failed');
    }
  }, [jobId, refreshJobs]);

  const viewJob = useCallback(async (viewJobId: string) => {
    try {
      const detail = await fetchJob(viewJobId);
      setJobId(detail.id);
      setResult(detail.result || null);
      setError(detail.error || null);
      setIsProcessing(false);
      setIsSubmitting(false);
      setIsCancelling(false);
      setLogs([]);

      if (detail.status === 'completed') {
        setStage('complete');
        setProgress(1.0);
      } else if (detail.status === 'error') {
        setStage('error');
        setProgress(0);
      } else if (detail.status === 'cancelled') {
        setStage('cancelled');
        setProgress(0);
      } else if (detail.status === 'running' || detail.status === 'queued') {
        setStage(null);
        setProgress(detail.progress);
        setIsProcessing(true);
        connectWebSocket(detail.id);
      }
    } catch (e: any) {
      setError(e.message || 'Failed to load job');
    }
  }, [connectWebSocket]);

  const reset = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setJobId(null);
    setStage(null);
    setProgress(0);
    setResult(null);
    setError(null);
    setLogs([]);
    setIsSubmitting(false);
    setIsProcessing(false);
    setIsCancelling(false);
    setSelectedFile(null);
    setNumSpeakers(null);
    setLanguage(null);
    setDetectedLanguage(null);
    setSingleSpeakerSuggestion(false);
    setCollapseRecovered(false);
  }, []);

  // ── Initialization: load jobs + reconnect to active ────────────────
  useEffect(() => {
    let cancelled = false;

    async function init() {
      try {
        const allJobs = await fetchJobs();
        if (cancelled) return;
        setJobs(allJobs);

        // Find the active job to reconnect
        const active = allJobs.find(
          (j) => j.status === 'running' || j.status === 'queued' || j.status === 'cancelling'
        );
        if (active) {
          setJobId(active.id);
          setProgress(active.progress);
          setIsProcessing(true);
          addLog(`Reconnected to job (${active.message || active.status})`, 'uploading');
          connectWebSocket(active.id);
        }
      } catch {
        // Backend may not be up yet
      }
    }

    init();
    return () => { cancelled = true; };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  return {
    jobId,
    stage,
    progress,
    result,
    error,
    logs,
    isSubmitting,
    isProcessing,
    isCancelling,
    detectedLanguage,
    singleSpeakerSuggestion,
    collapseRecovered,
    selectedFile,
    numSpeakers,
    language,
    selectFile,
    setNumSpeakers,
    setLanguage,
    jobs,
    refreshJobs,
    submit,
    cancel,
    retry,
    deleteJob: deleteJobAction,
    viewJob,
    reset,
  };
}
