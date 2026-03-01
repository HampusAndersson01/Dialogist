import React from 'react';
import { getDownloadUrl } from '../api';
import type { JobSummary, JobStatus } from '../types';

interface JobHistoryProps {
  jobs: JobSummary[];
  activeJobId: string | null;
  onCancel: (jobId: string) => void;
  onRetry: (jobId: string) => void;
  onDelete: (jobId: string) => void;
  onView: (jobId: string) => void;
}

const statusConfig: Record<JobStatus, { label: string; color: string; bg: string }> = {
  queued:     { label: 'Queued',     color: 'text-yellow-300', bg: 'bg-yellow-500/10 border-yellow-500/30' },
  running:    { label: 'Running',    color: 'text-blue-300',   bg: 'bg-blue-500/10 border-blue-500/30' },
  cancelling: { label: 'Cancelling', color: 'text-orange-300', bg: 'bg-orange-500/10 border-orange-500/30' },
  cancelled:  { label: 'Cancelled',  color: 'text-gray-400',   bg: 'bg-gray-500/10 border-gray-500/30' },
  completed:  { label: 'Completed',  color: 'text-green-300',  bg: 'bg-green-500/10 border-green-500/30' },
  error:      { label: 'Error',      color: 'text-red-300',    bg: 'bg-red-500/10 border-red-500/30' },
};

function formatDate(iso: string | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  return d.toLocaleString('sv-SE', { dateStyle: 'short', timeStyle: 'short' });
}

function formatDuration(seconds: number | null): string {
  if (seconds == null) return '—';
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

export const JobHistory: React.FC<JobHistoryProps> = ({
  jobs,
  activeJobId,
  onCancel,
  onRetry,
  onDelete,
  onView,
}) => {
  if (jobs.length === 0) {
    return (
      <div className="text-center text-gray-600 py-8">
        <p>No jobs yet. Upload an audio file to get started.</p>
      </div>
    );
  }

  return (
    <div className="space-y-2">
      {jobs.map((job) => {
        const cfg = statusConfig[job.status] || statusConfig.error;
        const isActive = job.id === activeJobId;
        const isTerminal = ['completed', 'cancelled', 'error'].includes(job.status);
        const canCancel = job.status === 'queued' || job.status === 'running';
        const canRetry = job.status === 'error' || job.status === 'cancelled' || job.status === 'completed';
        const canDelete = !isActive || isTerminal;
        const canDownload = job.status === 'completed';

        return (
          <div
            key={job.id}
            className={`
              border rounded-lg p-3 transition-all duration-200
              ${isActive ? 'border-purple-500/50 bg-purple-500/5' : 'border-gray-800 bg-gray-900/50 hover:bg-gray-900/80'}
            `}
          >
            <div className="flex items-center justify-between gap-3">
              {/* Left: filename + status */}
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => onView(job.id)}
                    className="text-sm font-medium text-gray-200 hover:text-white truncate text-left"
                    title={job.filename}
                  >
                    {job.filename}
                  </button>
                  <span className={`text-xs px-2 py-0.5 rounded-full border ${cfg.bg} ${cfg.color} shrink-0`}>
                    {cfg.label}
                  </span>
                </div>
                <div className="flex items-center gap-3 mt-1 text-xs text-gray-500">
                  <span>{formatDate(job.created_at)}</span>
                  {job.duration_seconds != null && (
                    <span>Duration: {formatDuration(job.duration_seconds)}</span>
                  )}
                  {job.language && <span>Lang: {job.language.toUpperCase()}</span>}
                  {job.num_speakers && <span>Speakers: {job.num_speakers}</span>}
                </div>
                {/* Progress bar for running/queued */}
                {(job.status === 'running' || job.status === 'cancelling') && (
                  <div className="mt-2">
                    <div className="h-1 bg-gray-800 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-blue-500 rounded-full transition-all duration-500"
                        style={{ width: `${Math.round(job.progress * 100)}%` }}
                      />
                    </div>
                    <p className="text-xs text-gray-500 mt-0.5">{job.message}</p>
                  </div>
                )}
                {/* Error message */}
                {job.status === 'error' && job.error && (
                  <p className="text-xs text-red-400 mt-1 truncate" title={job.error}>
                    {job.error}
                  </p>
                )}
              </div>

              {/* Right: actions */}
              <div className="flex items-center gap-1 shrink-0">
                {canDownload && (
                  <div className="flex gap-1">
                    {['txt', 'srt', 'json'].map((fmt) => (
                      <a
                        key={fmt}
                        href={getDownloadUrl(job.id, fmt)}
                        download
                        className="text-xs px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-gray-300 hover:text-white transition-colors"
                        title={`Download ${fmt.toUpperCase()}`}
                      >
                        {fmt.toUpperCase()}
                      </a>
                    ))}
                  </div>
                )}
                {canCancel && (
                  <button
                    onClick={() => onCancel(job.id)}
                    className="text-xs px-2 py-1 rounded bg-red-900/30 hover:bg-red-900/60 text-red-400 hover:text-red-300 transition-colors"
                    title="Cancel"
                  >
                    Cancel
                  </button>
                )}
                {canRetry && (
                  <button
                    onClick={() => onRetry(job.id)}
                    className="text-xs px-2 py-1 rounded bg-blue-900/30 hover:bg-blue-900/60 text-blue-400 hover:text-blue-300 transition-colors"
                    title="Retry"
                  >
                    Retry
                  </button>
                )}
                {canDelete && (
                  <button
                    onClick={() => onDelete(job.id)}
                    className="text-xs px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-gray-500 hover:text-red-400 transition-colors"
                    title="Delete"
                  >
                    ✕
                  </button>
                )}
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
};
