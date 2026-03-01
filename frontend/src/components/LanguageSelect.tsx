import React, { useEffect, useState } from 'react';
import { fetchLanguages, type LanguageOption } from '../api';

interface LanguageSelectProps {
  value: string | null;
  onChange: (lang: string | null) => void;
  disabled?: boolean;
}

export const LanguageSelect: React.FC<LanguageSelectProps> = ({ value, onChange, disabled }) => {
  const [languages, setLanguages] = useState<LanguageOption[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    fetchLanguages()
      .then((langs) => {
        if (!cancelled) setLanguages(langs);
      })
      .catch((err) => {
        console.error('Failed to fetch languages:', err);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => { cancelled = true; };
  }, []);

  return (
    <div className="flex items-center gap-3">
      <label className="text-sm text-gray-400">Language:</label>
      <select
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value === '' ? null : e.target.value)}
        disabled={disabled || loading}
        className="
          px-3 py-2 bg-gray-800 border border-gray-700 rounded-lg
          text-white text-sm
          focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent
          disabled:opacity-50
        "
      >
        <option value="">Auto Detect</option>
        {languages.map((lang) => (
          <option key={lang.code} value={lang.code}>
            {lang.name}
          </option>
        ))}
      </select>
      {loading && (
        <span className="text-xs text-gray-600">Loading...</span>
      )}
    </div>
  );
};
