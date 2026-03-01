import React, { useState, useCallback } from 'react';
import { useTranscription } from './hooks/useTranscription';
import { FileUpload } from './components/FileUpload';
import { ProgressBar } from './components/ProgressBar';
import { LogConsole } from './components/LogConsole';
import { TranscriptViewer } from './components/TranscriptViewer';
import { DownloadButtons } from './components/DownloadButtons';
import { SystemStatusBanner } from './components/SystemStatusBanner';
import { LanguageSelect } from './components/LanguageSelect';
import { JobHistory } from './components/JobHistory';

const App: React.FC = () => {
  const [systemReady, setSystemReady] = useState(false);

  const {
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
    deleteJob,
    viewJob,
    reset,
  } = useTranscription();

  const handleSystemReady = useCallback(() => setSystemReady(true), []);

  const canSubmit = selectedFile && !isProcessing && !isSubmitting;
  const isActive = isProcessing || isSubmitting;
  const showUploadForm = !isActive && stage !== 'complete' && stage !== 'cancelled';

  return (
    <div className="min-h-screen bg-gray-950">
      {/* Header */}
      <header className="border-b border-gray-800/50 bg-gray-950/80 backdrop-blur-sm sticky top-0 z-10">
        <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 bg-purple-500 rounded-lg flex items-center justify-center">
              <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
              </svg>
            </div>
            <div>
              <h1 className="text-lg font-bold text-white">Dialogist</h1>
              <p className="text-xs text-gray-500">Local-first AI transcription with speaker diarization</p>
            </div>
          </div>
          {systemReady && (jobId || result) && (
            <button
              onClick={reset}
              disabled={isActive}
              className="text-sm text-gray-400 hover:text-white px-3 py-1.5 rounded-lg hover:bg-gray-800 transition-colors disabled:opacity-50"
            >
              New Transcription
            </button>
          )}
        </div>
      </header>

      {/* System Status Gate */}
      {!systemReady ? (
        <main className="max-w-5xl mx-auto px-6 py-8">
          <SystemStatusBanner onReady={handleSystemReady} />
        </main>
      ) : (
      /* Main Content */
      <main className="max-w-5xl mx-auto px-6 py-8 space-y-8">

        {/* ── Upload & Settings (when idle) ── */}
        {showUploadForm && (
          <>
            <section>
              <FileUpload
                onFileSelect={selectFile}
                selectedFile={selectedFile}
                disabled={isProcessing}
              />
            </section>

            {selectedFile && (
              <section className="flex flex-col items-center gap-4">
                <div className="flex items-center gap-3">
                  <label className="text-sm text-gray-400">Number of speakers:</label>
                  <input
                    type="number"
                    min={1}
                    max={20}
                    placeholder="Auto"
                    value={numSpeakers ?? ''}
                    onChange={(e) =>
                      setNumSpeakers(e.target.value ? parseInt(e.target.value, 10) : null)
                    }
                    className="
                      w-20 px-3 py-2 bg-gray-800 border border-gray-700 rounded-lg
                      text-white text-center text-sm placeholder-gray-500
                      focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent
                    "
                  />
                  <span className="text-xs text-gray-600">(leave empty for auto-detect)</span>
                </div>
                <LanguageSelect
                  value={language}
                  onChange={setLanguage}
                  disabled={isProcessing}
                />
                <button
                  onClick={submit}
                  disabled={!canSubmit}
                  className="
                    px-8 py-3 rounded-xl font-semibold text-white
                    bg-blue-600 hover:bg-blue-500
                    transition-all duration-200
                    shadow-lg shadow-blue-600/25 hover:shadow-blue-500/40
                    active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed
                  "
                >
                  {isSubmitting ? 'Uploading...' : 'Start Transcription'}
                </button>
              </section>
            )}
          </>
        )}

        {/* ── Cancel Button ── */}
        {isProcessing && (
          <section className="flex justify-center">
            <button
              onClick={() => cancel()}
              disabled={isCancelling}
              className="
                px-8 py-3 rounded-xl font-semibold text-white
                bg-red-600 hover:bg-red-500
                transition-all duration-200
                shadow-lg shadow-red-600/25 hover:shadow-red-500/40
                active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed
              "
            >
              {isCancelling ? 'Cancelling...' : 'Cancel'}
            </button>
          </section>
        )}

        {/* ── Detected Language Banner ── */}
        {detectedLanguage && isProcessing && (
          <section className="bg-blue-500/10 border border-blue-500/30 rounded-lg p-3 text-center">
            <span className="text-blue-300 text-sm">Detected language: <strong>{detectedLanguage}</strong></span>
          </section>
        )}

        {/* ── Error Display ── */}
        {error && (
          <section className="bg-red-500/10 border border-red-500/30 rounded-lg p-4">
            <div className="flex items-start gap-3">
              <span className="text-red-400 text-lg">⚠️</span>
              <div>
                <p className="text-red-400 font-medium">Error</p>
                <p className="text-red-300 text-sm mt-1">{error}</p>
              </div>
            </div>
          </section>
        )}

        {/* ── Progress ── */}
        {(isProcessing || stage === 'complete' || stage === 'cancelled') && (
          <section>
            <ProgressBar stage={stage} progress={progress} />
          </section>
        )}

        {/* ── Log Console ── */}
        {logs.length > 0 && (
          <section>
            <LogConsole logs={logs} />
          </section>
        )}

        {/* ── Downloads ── */}
        {result && jobId && (
          <section>
            <h2 className="text-lg font-semibold text-gray-200 mb-3">Download</h2>
            <DownloadButtons jobId={jobId} />
          </section>
        )}

        {/* ── Transcript ── */}
        {result && (
          <section>
            <h2 className="text-lg font-semibold text-gray-200 mb-3">Transcript</h2>
            <TranscriptViewer result={result} />
          </section>
        )}

        {/* ── Job History ── */}
        <section>
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-lg font-semibold text-gray-200">History</h2>
            <button
              onClick={refreshJobs}
              className="text-xs text-gray-500 hover:text-gray-300 px-2 py-1 rounded hover:bg-gray-800 transition-colors"
            >
              Refresh
            </button>
          </div>
          <JobHistory
            jobs={jobs}
            activeJobId={jobId}
            onCancel={(id) => cancel(id)}
            onRetry={retry}
            onDelete={deleteJob}
            onView={viewJob}
          />
        </section>

      </main>
      )}

      {/* Footer */}
      <footer className="border-t border-gray-800/50 mt-16">
        <div className="max-w-5xl mx-auto px-6 py-4 text-center text-xs text-gray-600">
          Dialogist &mdash; Local-first AI transcription &mdash; GPU accelerated
        </div>
      </footer>
    </div>
  );
};

export default App;
