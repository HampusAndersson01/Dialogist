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
import SettingsPage from './pages/Settings';
import logoSvg from './assets/logo.svg';

type Page = 'home' | 'settings';

const App: React.FC = () => {
  const [systemReady, setSystemReady] = useState(false);
  const [page, setPage] = useState<Page>('home');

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
    deleteJob,
    viewJob,
    reset,
  } = useTranscription();

  const handleSystemReady = useCallback(() => setSystemReady(true), []);

  const canSubmit = selectedFile && !isProcessing && !isSubmitting;
  const isActive = isProcessing || isSubmitting;
  const showUploadForm = !isActive && stage !== 'complete' && stage !== 'cancelled';

  return (
    <div className="min-h-screen flex flex-col bg-gray-950">
      {/* Header */}
      <header className="border-b border-gray-800/50 bg-gray-950/80 backdrop-blur-sm sticky top-0 z-10">
        <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <img src={logoSvg} alt="Dialogist logo" className="w-8 h-8" />
            <div>
              <h1 className="text-lg font-bold text-white">Dialogist</h1>
              <p className="text-xs text-gray-500">Local-first AI transcription with speaker diarization</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            {systemReady && (jobId || result) && page === 'home' && (
              <button
                onClick={reset}
                disabled={isActive}
                className="text-sm text-gray-400 hover:text-white px-3 py-1.5 rounded-lg hover:bg-gray-800 transition-colors disabled:opacity-50"
              >
                New Transcription
              </button>
            )}
            {systemReady && (
              <button
                onClick={() => setPage(page === 'settings' ? 'home' : 'settings')}
                className={`transition-colors p-1.5 rounded-lg hover:bg-gray-800 ${
                  page === 'settings' ? 'text-blue-400 bg-gray-800/50' : 'text-gray-500 hover:text-gray-300'
                }`}
                aria-label="Settings"
                title="Settings"
              >
                <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>
                  <circle cx="12" cy="12" r="3"/>
                </svg>
              </button>
            )}
            <a
              href="https://github.com/HampusAndersson01/Dialogist"
              target="_blank"
              rel="noopener noreferrer"
              className="text-gray-500 hover:text-gray-300 transition-colors"
              aria-label="GitHub repository"
            >
              <svg
                xmlns="http://www.w3.org/2000/svg"
                width="24"
                height="24"
                viewBox="0 0 24 24"
                fill="currentColor"
              >
                <path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12z" />
              </svg>
            </a>
          </div>
        </div>
      </header>

      {/* System Status Gate */}
      {!systemReady ? (
        <main className="flex-1 max-w-5xl mx-auto px-6 py-8 w-full">
          <SystemStatusBanner onReady={handleSystemReady} />
        </main>
      ) : page === 'settings' ? (
      /* Settings Page */
      <main className="flex-1 max-w-5xl mx-auto px-6 py-8 w-full">
        <SettingsPage isProcessing={isActive} onNavigateHome={() => setPage('home')} />
      </main>
      ) : (
      /* Main Content */
      <main className="flex-1 max-w-5xl mx-auto px-6 py-8 space-y-8 w-full">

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

        {/* ── Collapse Recovery Banner ── */}
        {collapseRecovered && (
          <section className="bg-emerald-500/10 border border-emerald-500/30 rounded-lg p-3 flex items-start gap-3">
            <span className="text-emerald-400 text-lg leading-none">✓</span>
            <p className="text-emerald-300 text-sm">
              Speaker collapse was detected and recovered automatically. Multiple speakers are now identified.
            </p>
          </section>
        )}

        {/* ── Single Speaker Suggestion Banner ── */}
        {singleSpeakerSuggestion && !collapseRecovered && result && result.speakers.length <= 1 && jobId && (
          <section className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-3 flex items-start gap-3">
            <span className="text-amber-400 text-lg leading-none">💡</span>
            <div className="flex-1">
              <p className="text-amber-300 text-sm font-medium">Only 1 speaker detected</p>
              <p className="text-amber-400/70 text-xs mt-0.5">
                Auto-detection found a single speaker. If this audio has multiple speakers, try re-running with a fixed speaker count.
              </p>
              <button
                onClick={() => {
                  retry(jobId, 2);
                }}
                className="
                  mt-2 px-4 py-1.5 rounded-lg text-xs font-medium
                  bg-amber-600 hover:bg-amber-500 text-white
                  transition-all duration-200
                "
              >
                Retry with 2 speakers
              </button>
            </div>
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
        <div className="max-w-5xl mx-auto px-6 py-4 flex items-center justify-center gap-2 text-xs text-gray-600">
          <span>Made by <a href="https://github.com/HampusAndersson01" target="_blank" rel="noopener noreferrer" className="text-gray-500 hover:text-gray-300 transition-colors">HampusAndersson01</a></span>
        </div>
      </footer>
    </div>
  );
};

export default App;
