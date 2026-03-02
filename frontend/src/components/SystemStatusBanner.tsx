import React, { useEffect, useState, useCallback } from 'react';
import { getSystemStatus, systemRetry } from '../api';
import type { SystemStatus, SystemError } from '../types';

interface SystemStatusBannerProps {
  onReady: () => void;
}

/** HuggingFace-related error codes that should show model links. */
const HF_LINK_CODES = new Set([
  'HF_TOKEN_MISSING',
  'HF_LICENSE_REQUIRED',
]);

const HF_LINKS = [
  { label: 'pyannote/speaker-diarization-community-1', url: 'https://huggingface.co/pyannote/speaker-diarization-community-1' },
  { label: 'pyannote/segmentation-3.0', url: 'https://huggingface.co/pyannote/segmentation-3.0' },
];

export const SystemStatusBanner: React.FC<SystemStatusBannerProps> = ({ onReady }) => {
  const [status, setStatus] = useState<SystemStatus>('starting');
  const [error, setError] = useState<SystemError | null>(null);
  const [retrying, setRetrying] = useState(false);

  const pollStatus = useCallback(async () => {
    try {
      const res = await getSystemStatus();
      setStatus(res.status);
      setError(res.error ?? null);
      if (res.status === 'ready') {
        onReady();
      }
    } catch {
      // Backend may not be up yet — keep polling
    }
  }, [onReady]);

  // Poll on mount until ready
  useEffect(() => {
    pollStatus();
    const interval = setInterval(() => {
      // Only poll while starting (not on error — that needs manual retry)
      if (status === 'starting') {
        pollStatus();
      }
    }, 2000);
    return () => clearInterval(interval);
  }, [pollStatus, status]);

  const handleRetry = async () => {
    setRetrying(true);
    setError(null);
    setStatus('starting');
    try {
      const res = await systemRetry();
      setStatus(res.status);
      setError(res.error ?? null);
      if (res.status === 'ready') {
        onReady();
      }
    } catch (e: any) {
      setError({
        code: 'RETRY_FAILED',
        message: e.message || 'Retry request failed. Is the backend running?',
        retryable: true,
      });
      setStatus('error');
    } finally {
      setRetrying(false);
    }
  };

  // ── Starting / Loading ─────────────────────────────────────────────
  if (status === 'starting') {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] gap-6">
        <div className="w-12 h-12 border-4 border-purple-500/30 border-t-purple-500 rounded-full animate-spin" />
        <div className="text-center">
          <h2 className="text-xl font-semibold text-white mb-2">Starting Dialogist</h2>
          <p className="text-gray-400 text-sm">
            {retrying ? 'Retrying initialization...' : 'Loading models — this may take a few minutes on first launch...'}
          </p>
        </div>
      </div>
    );
  }

  // ── Error ──────────────────────────────────────────────────────────
  if (status === 'error' && error) {
    const showHfLinks = HF_LINK_CODES.has(error.code);

    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] gap-6 max-w-lg mx-auto px-4">
        {/* Error Icon */}
        <div className="w-16 h-16 bg-red-500/10 rounded-full flex items-center justify-center">
          <svg className="w-8 h-8 text-red-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-2.5L13.732 4.5c-.77-.833-2.694-.833-3.464 0L3.34 16.5c-.77.833.192 2.5 1.732 2.5z"
            />
          </svg>
        </div>

        {/* Error Message */}
        <div className="text-center space-y-2">
          <h2 className="text-xl font-semibold text-white">Setup Required</h2>
          <p className="text-gray-300 text-sm whitespace-pre-line">{error.message}</p>
          <p className="text-gray-500 text-xs font-mono mt-2">Error code: {error.code}</p>
        </div>

        {/* HuggingFace Links */}
        {showHfLinks && (
          <div className="w-full bg-gray-800/50 border border-gray-700/50 rounded-lg p-4 space-y-2">
            <p className="text-sm font-medium text-gray-300">Accept model licenses:</p>
            {HF_LINKS.map((link) => (
              <a
                key={link.url}
                href={link.url}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center gap-2 text-sm text-blue-400 hover:text-blue-300 transition-colors"
              >
                <svg className="w-4 h-4 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
                </svg>
                {link.label}
              </a>
            ))}
          </div>
        )}

        {/* Retry Button */}
        {error.retryable && (
          <button
            onClick={handleRetry}
            disabled={retrying}
            className="
              px-8 py-3 rounded-xl font-semibold text-white
              bg-purple-600 hover:bg-purple-500
              transition-all duration-200
              shadow-lg shadow-purple-600/25 hover:shadow-purple-500/40
              active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed
            "
          >
            {retrying ? 'Retrying...' : 'Retry'}
          </button>
        )}
      </div>
    );
  }

  // Status is 'ready' — we called onReady, render nothing
  return null;
};
