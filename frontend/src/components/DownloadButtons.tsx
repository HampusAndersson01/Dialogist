import React from 'react';
import { getDownloadUrl } from '../api';

interface DownloadButtonsProps {
  jobId: string;
}

const formats = [
  { key: 'txt', label: 'TXT', icon: '📄', desc: 'Plain text' },
  { key: 'srt', label: 'SRT', icon: '🎬', desc: 'Subtitles' },
  { key: 'md', label: 'Markdown', icon: '📝', desc: 'Formatted' },
  { key: 'json', label: 'JSON', icon: '🔧', desc: 'Structured' },
];

export const DownloadButtons: React.FC<DownloadButtonsProps> = ({ jobId }) => {
  return (
    <div className="flex flex-wrap gap-3">
      {formats.map(fmt => (
        <a
          key={fmt.key}
          href={getDownloadUrl(jobId, fmt.key)}
          download
          className="
            flex items-center gap-2 px-4 py-2.5 rounded-lg
            bg-gray-800 hover:bg-gray-700 border border-gray-700 hover:border-gray-600
            transition-all duration-200
            text-sm font-medium text-gray-200 hover:text-white
          "
        >
          <span>{fmt.icon}</span>
          <div>
            <div>{fmt.label}</div>
            <div className="text-xs text-gray-500">{fmt.desc}</div>
          </div>
        </a>
      ))}
    </div>
  );
};
