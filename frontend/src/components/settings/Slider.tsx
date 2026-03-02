import React from 'react';

interface SliderProps {
  label: string;
  description?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  disabled?: boolean;
  unit?: string;
  error?: string;
}

export const Slider: React.FC<SliderProps> = ({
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
    <div className="flex items-center justify-between mb-1">
      <div className="flex-1 min-w-0 mr-4">
        <label className="text-sm font-medium text-gray-200">{label}</label>
        {description && <p className="text-xs text-gray-500 mt-0.5">{description}</p>}
      </div>
      <span className="text-sm font-mono text-blue-400 tabular-nums">
        {value}{unit && <span className="text-gray-500 ml-0.5">{unit}</span>}
      </span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      disabled={disabled}
      className="w-full h-1.5 bg-gray-700 rounded-full appearance-none cursor-pointer
        [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-4 [&::-webkit-slider-thumb]:h-4
        [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-blue-500
        [&::-webkit-slider-thumb]:hover:bg-blue-400 [&::-webkit-slider-thumb]:cursor-pointer
        [&::-webkit-slider-thumb]:shadow-md
        disabled:opacity-50 disabled:cursor-not-allowed"
    />
    <div className="flex justify-between text-xs text-gray-600 mt-0.5">
      <span>{min}{unit}</span>
      <span>{max}{unit}</span>
    </div>
    {error && <p className="text-xs text-red-400 mt-1">{error}</p>}
  </div>
);
