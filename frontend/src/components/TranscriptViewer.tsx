import React from 'react';
import type { TranscriptionResult } from '../types';

interface TranscriptViewerProps {
  result: TranscriptionResult;
}

function formatTime(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  return h > 0 ? `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}` : `${m}:${s.toString().padStart(2, '0')}`;
}

const speakerColors: Record<string, string> = {
  'Speaker 1': 'text-blue-400 border-blue-400/30 bg-blue-400/5',
  'Speaker 2': 'text-emerald-400 border-emerald-400/30 bg-emerald-400/5',
  'Speaker 3': 'text-purple-400 border-purple-400/30 bg-purple-400/5',
  'Speaker 4': 'text-amber-400 border-amber-400/30 bg-amber-400/5',
  'Speaker 5': 'text-rose-400 border-rose-400/30 bg-rose-400/5',
  'Speaker 6': 'text-cyan-400 border-cyan-400/30 bg-cyan-400/5',
};

function getSpeakerStyle(speaker: string): string {
  return speakerColors[speaker] || 'text-gray-400 border-gray-400/30 bg-gray-400/5';
}

export const TranscriptViewer: React.FC<TranscriptViewerProps> = ({ result }) => {
  return (
    <div className="space-y-4">
      {/* Summary */}
      <div className="flex flex-wrap gap-3">
        <div className="bg-gray-800/50 rounded-lg px-3 py-2">
          <span className="text-xs text-gray-500">Duration</span>
          <p className="text-sm font-medium text-gray-200">{formatTime(result.duration)}</p>
        </div>
        <div className="bg-gray-800/50 rounded-lg px-3 py-2">
          <span className="text-xs text-gray-500">Speakers</span>
          <p className="text-sm font-medium text-gray-200">{result.speakers.length}</p>
        </div>
        <div className="bg-gray-800/50 rounded-lg px-3 py-2">
          <span className="text-xs text-gray-500">Segments</span>
          <p className="text-sm font-medium text-gray-200">{result.segments.length}</p>
        </div>
        <div className="bg-gray-800/50 rounded-lg px-3 py-2">
          <span className="text-xs text-gray-500">Language</span>
          <p className="text-sm font-medium text-gray-200">{result.language.toUpperCase()}</p>
        </div>
      </div>

      {/* Speaker Legend */}
      <div className="flex flex-wrap gap-2">
        {result.speakers.map(speaker => (
          <span
            key={speaker}
            className={`text-xs px-2 py-1 rounded border ${getSpeakerStyle(speaker)}`}
          >
            {speaker}
          </span>
        ))}
      </div>

      {/* Segments */}
      <div className="space-y-2 max-h-[600px] overflow-y-auto pr-2">
        {result.segments.map((seg, idx) => (
          <div
            key={idx}
            className={`border-l-2 pl-3 py-1 ${getSpeakerStyle(seg.speaker)} rounded-r`}
          >
            <div className="flex items-center gap-2 mb-0.5">
              <span className="text-xs font-semibold">{seg.speaker}</span>
              <span className="text-xs text-gray-500">
                {formatTime(seg.start)} - {formatTime(seg.end)}
              </span>
              {seg.overlap && (
                <span className="text-xs bg-yellow-500/20 text-yellow-400 px-1.5 py-0.5 rounded">
                  overlap
                </span>
              )}
              {seg.confidence < 0.6 && (
                <span className="text-xs bg-red-500/20 text-red-400 px-1.5 py-0.5 rounded">
                  low conf: {(seg.confidence * 100).toFixed(0)}%
                </span>
              )}
            </div>
            <p className="text-sm text-gray-200 leading-relaxed">{seg.text}</p>
          </div>
        ))}
      </div>
    </div>
  );
};
