import React, { useEffect, useRef } from 'react';
import type { LogEntry } from '../types';

interface LogConsoleProps {
  logs: LogEntry[];
}

const stageColors: Record<string, string> = {
  uploading: 'text-gray-400',
  normalizing: 'text-yellow-400',
  vad: 'text-orange-400',
  diarizing: 'text-purple-400',
  segmenting: 'text-cyan-400',
  transcribing: 'text-blue-400',
  assembling: 'text-green-400',
  complete: 'text-green-300',
  error: 'text-red-400',
};

export const LogConsole: React.FC<LogConsoleProps> = ({ logs }) => {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  return (
    <div className="bg-gray-900/80 border border-gray-800 rounded-lg overflow-hidden">
      <div className="flex items-center gap-2 px-4 py-2 bg-gray-900 border-b border-gray-800">
        <div className="flex gap-1.5">
          <div className="w-2.5 h-2.5 rounded-full bg-red-500/60" />
          <div className="w-2.5 h-2.5 rounded-full bg-yellow-500/60" />
          <div className="w-2.5 h-2.5 rounded-full bg-green-500/60" />
        </div>
        <span className="text-xs text-gray-500 ml-2">Pipeline Log</span>
      </div>
      <div className="log-console h-48 overflow-y-auto p-3 space-y-0.5">
        {logs.length === 0 ? (
          <p className="text-gray-600 italic">Waiting for activity...</p>
        ) : (
          logs.map((log, idx) => (
            <div key={idx} className="flex gap-2">
              <span className="text-gray-600 shrink-0">
                {log.timestamp.toLocaleTimeString('sv-SE')}
              </span>
              <span className={`shrink-0 uppercase text-[0.65rem] font-bold tracking-wider w-24 ${stageColors[log.stage] || 'text-gray-400'}`}>
                [{log.stage}]
              </span>
              <span className="text-gray-300">{log.message}</span>
            </div>
          ))
        )}
        <div ref={bottomRef} />
      </div>
    </div>
  );
};
