import React from 'react';

interface NumberInputProps {
  label: string;
  description?: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onChange: (value: number) => void;
  disabled?: boolean;
  unit?: string;
  error?: string;
}

export const NumberInput: React.FC<NumberInputProps> = ({
  label,
  description,
  value,
  min,
  max,
  step,
  onChange,
  disabled,
  unit,
  error,
}) => (
  <div className="py-2">
    <div className="flex items-center justify-between">
      <div className="flex-1 min-w-0 mr-4">
        <label className="text-sm font-medium text-gray-200">{label}</label>
        {description && <p className="text-xs text-gray-500 mt-0.5">{description}</p>}
      </div>
      <div className="flex items-center gap-2">
        <input
          type="number"
          value={value}
          min={min}
          max={max}
          step={step}
          onChange={(e) => onChange(parseFloat(e.target.value) || 0)}
          disabled={disabled}
          className="
            w-24 px-3 py-1.5 bg-gray-800 border border-gray-700 rounded-lg
            text-white text-sm text-right font-mono tabular-nums
            focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent
            disabled:opacity-50 disabled:cursor-not-allowed
          "
        />
        {unit && <span className="text-xs text-gray-500">{unit}</span>}
      </div>
    </div>
    {error && <p className="text-xs text-red-400 mt-1">{error}</p>}
  </div>
);
