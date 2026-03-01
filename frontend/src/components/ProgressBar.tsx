import React from 'react';
import type { PipelineStage } from '../types';

interface ProgressBarProps {
  stage: PipelineStage | null;
  progress: number;
}

const STAGES: { key: PipelineStage; label: string; icon: string }[] = [
  { key: 'normalizing', label: 'Normalizing', icon: '🔊' },
  { key: 'vad', label: 'VAD', icon: '🎯' },
  { key: 'diarizing', label: 'Diarizing', icon: '👥' },
  { key: 'segmenting', label: 'Segmenting', icon: '✂️' },
  { key: 'transcribing', label: 'Transcribing', icon: '📝' },
  { key: 'assembling', label: 'Assembling', icon: '📦' },
];

function getStageIndex(stage: PipelineStage | null): number {
  if (!stage) return -1;
  return STAGES.findIndex(s => s.key === stage);
}

export const ProgressBar: React.FC<ProgressBarProps> = ({ stage, progress }) => {
  const currentIndex = getStageIndex(stage);
  const isComplete = stage === 'complete';
  const isError = stage === 'error';

  if (!stage || stage === 'uploading') return null;

  const overallProgress = isComplete
    ? 100
    : currentIndex >= 0
    ? ((currentIndex + progress) / STAGES.length) * 100
    : 0;

  return (
    <div className="space-y-4">
      {/* Overall progress bar */}
      <div className="relative">
        <div className="h-2 bg-gray-800 rounded-full overflow-hidden">
          <div
            className={`h-full rounded-full transition-all duration-500 ease-out ${
              isError ? 'bg-red-500' : isComplete ? 'bg-green-500' : 'bg-blue-500 progress-active'
            }`}
            style={{ width: `${overallProgress}%` }}
          />
        </div>
        <div className="text-right mt-1">
          <span className="text-xs text-gray-400">
            {isComplete ? 'Complete' : isError ? 'Error' : `${Math.round(overallProgress)}%`}
          </span>
        </div>
      </div>

      {/* Stage indicators */}
      <div className="flex items-center justify-between">
        {STAGES.map((s, idx) => {
          const isActive = s.key === stage;
          const isDone = currentIndex > idx || isComplete;
          const isPending = currentIndex < idx && !isComplete;

          return (
            <div key={s.key} className="flex flex-col items-center gap-1 flex-1">
              <div
                className={`
                  w-8 h-8 rounded-full flex items-center justify-center text-sm
                  transition-all duration-300
                  ${isDone ? 'bg-green-500/20 text-green-400 ring-1 ring-green-500/50' : ''}
                  ${isActive ? 'bg-blue-500/20 text-blue-400 ring-2 ring-blue-500 scale-110' : ''}
                  ${isPending ? 'bg-gray-800 text-gray-600' : ''}
                  ${isError && isActive ? 'bg-red-500/20 text-red-400 ring-2 ring-red-500' : ''}
                `}
              >
                {isDone ? '✓' : s.icon}
              </div>
              <span
                className={`text-xs font-medium ${
                  isActive ? 'text-blue-400' : isDone ? 'text-green-400' : 'text-gray-600'
                }`}
              >
                {s.label}
              </span>
              {isActive && !isComplete && (
                <span className="text-xs text-gray-400">{Math.round(progress * 100)}%</span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
