import React from 'react';

interface SelectProps {
  label: string;
  description?: string;
  value: string;
  options: Array<{ value: string; label: string }>;
  onChange: (value: string) => void;
  disabled?: boolean;
  error?: string;
}

export const Select: React.FC<SelectProps> = ({
  label,
  description,
  value,
  options,
  onChange,
  disabled,
  error,
}) => (
  <div className="py-2">
    <div className="flex items-center justify-between mb-1">
      <div className="flex-1 min-w-0 mr-4">
        <label className="text-sm font-medium text-gray-200">{label}</label>
        {description && <p className="text-xs text-gray-500 mt-0.5">{description}</p>}
      </div>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        className="
          px-3 py-1.5 bg-gray-800 border border-gray-700 rounded-lg
          text-white text-sm
          focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent
          disabled:opacity-50 disabled:cursor-not-allowed
          min-w-[140px]
        "
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
    </div>
    {error && <p className="text-xs text-red-400 mt-1">{error}</p>}
  </div>
);
