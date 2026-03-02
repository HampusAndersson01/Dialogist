import React, { useState, useEffect, useCallback } from 'react';
import { fetchSettings, updateSettings, resetSettings } from '../api';
import type { AppSettings, SettingsValidationError } from '../types';
import { Section } from '../components/settings/Section';
import { Toggle } from '../components/settings/Toggle';
import { Slider } from '../components/settings/Slider';
import { Select } from '../components/settings/Select';
import { NumberInput } from '../components/settings/NumberInput';

const MODEL_OPTIONS = [
  { value: 'tiny', label: 'Tiny' },
  { value: 'base', label: 'Base' },
  { value: 'small', label: 'Small' },
  { value: 'medium', label: 'Medium' },
  { value: 'large-v2', label: 'Large v2' },
  { value: 'large-v3', label: 'Large v3' },
];

const LOG_LEVEL_OPTIONS = [
  { value: 'DEBUG', label: 'Debug' },
  { value: 'INFO', label: 'Info' },
  { value: 'WARNING', label: 'Warning' },
  { value: 'ERROR', label: 'Error' },
  { value: 'CRITICAL', label: 'Critical' },
];

// Keys that require a container restart
const RESTART_KEYS = new Set(['model_size', 'gpu_enabled']);

interface SettingsPageProps {
  isProcessing: boolean;
  onNavigateHome: () => void;
}

type SaveStatus = 'idle' | 'saving' | 'saved' | 'error';

const SettingsPage: React.FC<SettingsPageProps> = ({ isProcessing, onNavigateHome }) => {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [original, setOriginal] = useState<AppSettings | null>(null);
  const [loading, setLoading] = useState(true);
  const [saveStatus, setSaveStatus] = useState<SaveStatus>('idle');
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [restartRequired, setRestartRequired] = useState<string[]>([]);
  const [saveError, setSaveError] = useState<string | null>(null);

  // Load settings on mount
  useEffect(() => {
    loadSettings();
  }, []);

  const loadSettings = async () => {
    try {
      setLoading(true);
      const data = await fetchSettings();
      setSettings(data);
      setOriginal(data);
    } catch (err) {
      setSaveError('Failed to load settings');
    } finally {
      setLoading(false);
    }
  };

  // Detect if restart-required settings have changed
  useEffect(() => {
    if (!settings || !original) return;
    const changed: string[] = [];
    for (const key of RESTART_KEYS) {
      if ((settings as any)[key] !== (original as any)[key]) {
        changed.push(key);
      }
    }
    setRestartRequired(changed);
  }, [settings, original]);

  // Check if anything has changed
  const hasChanges = settings && original && JSON.stringify(settings) !== JSON.stringify(original);

  // Validation
  const validate = useCallback((): boolean => {
    if (!settings) return false;
    const errs: Record<string, string> = {};

    if (settings.confidence_threshold < 0 || settings.confidence_threshold > 1) {
      errs.confidence_threshold = 'Must be between 0 and 1';
    }
    if (settings.max_segment_length <= 0 || settings.max_segment_length > 300) {
      errs.max_segment_length = 'Must be between 0.1 and 300';
    }
    if (settings.segment_padding < 0 || settings.segment_padding > 5) {
      errs.segment_padding = 'Must be between 0 and 5';
    }
    if (settings.merge_gap_threshold < 0 || settings.merge_gap_threshold > 10) {
      errs.merge_gap_threshold = 'Must be between 0 and 10';
    }
    if (settings.diarization_timeout < 60 || settings.diarization_timeout > 7200) {
      errs.diarization_timeout = 'Must be between 60 and 7200 seconds';
    }
    if (settings.diarization.min_speakers < 1 || settings.diarization.min_speakers > 20) {
      errs['diarization.min_speakers'] = 'Must be between 1 and 20';
    }
    if (settings.diarization.max_speakers < 1 || settings.diarization.max_speakers > 20) {
      errs['diarization.max_speakers'] = 'Must be between 1 and 20';
    }
    if (settings.diarization.max_speakers < settings.diarization.min_speakers) {
      errs['diarization.max_speakers'] = 'Must be ≥ min speakers';
    }
    if (settings.diarization.recluster_threshold < 0.5 || settings.diarization.recluster_threshold > 0.95) {
      errs['diarization.recluster_threshold'] = 'Must be between 0.50 and 0.95';
    }
    if (settings.diarization.min_segment_ms < 0 || settings.diarization.min_segment_ms > 5000) {
      errs['diarization.min_segment_ms'] = 'Must be between 0 and 5000';
    }
    if (settings.diarization.smooth_window_ms < 0 || settings.diarization.smooth_window_ms > 5000) {
      errs['diarization.smooth_window_ms'] = 'Must be between 0 and 5000';
    }

    setErrors(errs);
    return Object.keys(errs).length === 0;
  }, [settings]);

  // Update a top-level setting
  const set = <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => {
    if (!settings) return;
    setSettings({ ...settings, [key]: value });
    setSaveStatus('idle');
  };

  // Update a diarization sub-setting
  const setDiar = <K extends keyof AppSettings['diarization']>(
    key: K,
    value: AppSettings['diarization'][K],
  ) => {
    if (!settings) return;
    setSettings({
      ...settings,
      diarization: { ...settings.diarization, [key]: value },
    });
    setSaveStatus('idle');
  };

  const handleSave = async () => {
    if (!settings || !validate()) return;

    setSaveStatus('saving');
    setSaveError(null);

    try {
      const res = await updateSettings(settings);
      setSettings(res.settings);
      setOriginal(res.settings);
      setRestartRequired(res.restart_required || []);
      setSaveStatus('saved');
      setErrors({});
      // Auto-clear success message after 3s
      setTimeout(() => setSaveStatus((s) => (s === 'saved' ? 'idle' : s)), 3000);
    } catch (err: any) {
      setSaveStatus('error');
      if (err?.errors) {
        const errs: Record<string, string> = {};
        for (const e of (err as SettingsValidationError).errors) {
          errs[e.field] = e.message;
        }
        setErrors(errs);
        setSaveError('Validation failed. Check highlighted fields.');
      } else if (err?.error?.message) {
        setSaveError(err.error.message);
      } else {
        setSaveError('Failed to save settings');
      }
    }
  };

  const handleReset = async () => {
    if (!confirm('Reset all settings to factory defaults? This cannot be undone.')) return;

    setSaveStatus('saving');
    setSaveError(null);

    try {
      const res = await resetSettings();
      setSettings(res.settings);
      setOriginal(res.settings);
      setRestartRequired(res.restart_required || []);
      setErrors({});
      setSaveStatus('saved');
      setTimeout(() => setSaveStatus((s) => (s === 'saved' ? 'idle' : s)), 3000);
    } catch (err: any) {
      setSaveStatus('error');
      setSaveError(err?.error?.message || 'Failed to reset settings');
    }
  };

  const isValid = settings ? Object.keys(errors).length === 0 : false;
  const canSave = hasChanges && !isProcessing && saveStatus !== 'saving';

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24">
        <div className="text-gray-400 text-sm">Loading settings…</div>
      </div>
    );
  }

  if (!settings) {
    return (
      <div className="flex items-center justify-center py-24">
        <div className="text-red-400 text-sm">Failed to load settings</div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-bold text-white">Settings</h2>
          <p className="text-sm text-gray-500 mt-1">Configure transcription, diarization, and system options</p>
        </div>
        <button
          onClick={onNavigateHome}
          className="text-sm text-gray-400 hover:text-white px-3 py-1.5 rounded-lg hover:bg-gray-800 transition-colors"
        >
          ← Back
        </button>
      </div>

      {/* Restart banner */}
      {restartRequired.length > 0 && saveStatus === 'saved' && (
        <div className="bg-amber-500/10 border border-amber-500/30 rounded-lg p-3 flex items-start gap-3">
          <span className="text-amber-400 text-lg leading-none">⚠</span>
          <div>
            <p className="text-amber-300 text-sm font-medium">Restart required</p>
            <p className="text-amber-400/70 text-xs mt-0.5">
              Changes to {restartRequired.join(', ')} will take effect after restarting the container.
            </p>
          </div>
        </div>
      )}

      {/* Job running warning */}
      {isProcessing && (
        <div className="bg-blue-500/10 border border-blue-500/30 rounded-lg p-3 flex items-start gap-3">
          <span className="text-blue-400 text-lg leading-none">ℹ</span>
          <p className="text-blue-300 text-sm">
            Settings cannot be changed while a transcription is running.
          </p>
        </div>
      )}

      {/* ── General ── */}
      <Section title="General" description="Core model and system settings">
        <Select
          label="Whisper model"
          description="Larger models are more accurate but slower and use more VRAM"
          value={settings.model_size}
          options={MODEL_OPTIONS}
          onChange={(v) => set('model_size', v)}
          disabled={isProcessing}
        />
        <Toggle
          label="GPU acceleration"
          description="Use NVIDIA CUDA for faster processing (requires compatible GPU)"
          checked={settings.gpu_enabled}
          onChange={(v) => set('gpu_enabled', v)}
          disabled={isProcessing}
        />
        <Select
          label="Log level"
          description="Controls the verbosity of backend logging"
          value={settings.log_level}
          options={LOG_LEVEL_OPTIONS}
          onChange={(v) => set('log_level', v)}
          disabled={isProcessing}
        />
      </Section>

      {/* ── Transcription ── */}
      <Section title="Transcription" description="Fine-tune transcription behavior">
        <Slider
          label="Confidence threshold"
          description="Minimum confidence for accepted transcription segments"
          value={settings.confidence_threshold}
          min={0}
          max={1}
          step={0.05}
          onChange={(v) => set('confidence_threshold', parseFloat(v.toFixed(2)))}
          disabled={isProcessing}
          error={errors.confidence_threshold}
        />
        <NumberInput
          label="Max segment length"
          description="Maximum duration of a single transcription segment"
          value={settings.max_segment_length}
          min={1}
          max={300}
          step={1}
          onChange={(v) => set('max_segment_length', v)}
          disabled={isProcessing}
          unit="sec"
          error={errors.max_segment_length}
        />
        <Slider
          label="Segment padding"
          description="Extra time added around segment boundaries"
          value={settings.segment_padding}
          min={0}
          max={2}
          step={0.05}
          onChange={(v) => set('segment_padding', parseFloat(v.toFixed(2)))}
          disabled={isProcessing}
          unit="s"
          error={errors.segment_padding}
        />
        <Slider
          label="Merge gap threshold"
          description="Maximum gap between segments of the same speaker to merge"
          value={settings.merge_gap_threshold}
          min={0}
          max={5}
          step={0.1}
          onChange={(v) => set('merge_gap_threshold', parseFloat(v.toFixed(1)))}
          disabled={isProcessing}
          unit="s"
          error={errors.merge_gap_threshold}
        />
        <NumberInput
          label="Diarization timeout"
          description="Maximum time allowed for speaker identification"
          value={settings.diarization_timeout}
          min={60}
          max={7200}
          step={60}
          onChange={(v) => set('diarization_timeout', v)}
          disabled={isProcessing}
          unit="sec"
          error={errors.diarization_timeout}
        />
      </Section>

      {/* ── Diarization ── */}
      <Section title="Diarization" description="Speaker detection and clustering parameters">
        <NumberInput
          label="Min speakers"
          description="Minimum number of speakers to detect"
          value={settings.diarization.min_speakers}
          min={1}
          max={20}
          step={1}
          onChange={(v) => setDiar('min_speakers', Math.round(v))}
          disabled={isProcessing}
          error={errors['diarization.min_speakers']}
        />
        <NumberInput
          label="Max speakers"
          description="Maximum number of speakers to detect"
          value={settings.diarization.max_speakers}
          min={1}
          max={20}
          step={1}
          onChange={(v) => setDiar('max_speakers', Math.round(v))}
          disabled={isProcessing}
          error={errors['diarization.max_speakers']}
        />
        <Toggle
          label="Refine short segments"
          description="Re-assign very short speaker segments to improve accuracy"
          checked={settings.diarization.refine_short_segments}
          onChange={(v) => setDiar('refine_short_segments', v)}
          disabled={isProcessing}
        />
        <NumberInput
          label="Min segment duration"
          description="Segments shorter than this are candidates for refinement"
          value={settings.diarization.min_segment_ms}
          min={0}
          max={5000}
          step={50}
          onChange={(v) => setDiar('min_segment_ms', Math.round(v))}
          disabled={isProcessing}
          unit="ms"
          error={errors['diarization.min_segment_ms']}
        />
        <NumberInput
          label="Smooth window"
          description="Window size for smoothing speaker transitions"
          value={settings.diarization.smooth_window_ms}
          min={0}
          max={5000}
          step={50}
          onChange={(v) => setDiar('smooth_window_ms', Math.round(v))}
          disabled={isProcessing}
          unit="ms"
          error={errors['diarization.smooth_window_ms']}
        />
        <Toggle
          label="Reclustering"
          description="Second-pass agglomerative clustering for better speaker separation"
          checked={settings.diarization.recluster}
          onChange={(v) => setDiar('recluster', v)}
          disabled={isProcessing}
        />
        {settings.diarization.recluster && (
          <Slider
            label="Recluster threshold"
            description="Similarity threshold for merging speaker clusters"
            value={settings.diarization.recluster_threshold}
            min={0.5}
            max={0.95}
            step={0.01}
            onChange={(v) => setDiar('recluster_threshold', parseFloat(v.toFixed(2)))}
            disabled={isProcessing}
            error={errors['diarization.recluster_threshold']}
          />
        )}
        <Toggle
          label="Preprocess audio"
          description="Apply DC offset removal and loudness normalization before diarization"
          checked={settings.diarization.preprocess_audio}
          onChange={(v) => setDiar('preprocess_audio', v)}
          disabled={isProcessing}
        />
        <Toggle
          label="Collapse detection"
          description="Auto-detect when multiple speakers are collapsed into one and re-run diarization"
          checked={settings.diarization.collapse_detection}
          onChange={(v) => setDiar('collapse_detection', v)}
          disabled={isProcessing}
        />
        <Toggle
          label="Debug mode"
          description="Enable verbose diarization logging for troubleshooting"
          checked={settings.diarization.debug}
          onChange={(v) => setDiar('debug', v)}
          disabled={isProcessing}
        />
      </Section>

      {/* ── Save bar ── */}
      <div className="sticky bottom-0 bg-gray-950/90 backdrop-blur-sm border-t border-gray-800/50 -mx-6 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          {saveStatus === 'saved' && (
            <span className="text-green-400 text-sm flex items-center gap-1.5">
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
              </svg>
              Settings saved
            </span>
          )}
          {saveStatus === 'error' && saveError && (
            <span className="text-red-400 text-sm">{saveError}</span>
          )}
          {isProcessing && hasChanges && (
            <span className="text-amber-400 text-sm">Save disabled while job is running</span>
          )}
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={handleReset}
            disabled={isProcessing || saveStatus === 'saving'}
            className="
              px-4 py-2 rounded-lg font-medium text-sm
              text-gray-400 hover:text-white
              border border-gray-700 hover:border-gray-600
              hover:bg-gray-800
              transition-all duration-200
              disabled:opacity-40 disabled:cursor-not-allowed
            "
          >
            Reset to Defaults
          </button>
          <button
            onClick={handleSave}
            disabled={!canSave || !isValid}
            className="
              px-6 py-2 rounded-lg font-medium text-white text-sm
              bg-blue-600 hover:bg-blue-500
              transition-all duration-200
              shadow-lg shadow-blue-600/20 hover:shadow-blue-500/30
              disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-blue-600
            "
          >
            {saveStatus === 'saving' ? 'Saving…' : 'Save Settings'}
          </button>
        </div>
      </div>
    </div>
  );
};

export default SettingsPage;
