/**
 * SignBridge AI — Settings Page
 */

import { RotateCcw, Monitor, Sun, Moon } from 'lucide-react';
import { useSettings } from '../hooks/useSettings';

export default function SettingsPage() {
  const { settings, updateSetting, resetSettings } = useSettings();

  return (
    <div className="max-w-2xl mx-auto space-y-8">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold">Settings</h2>
          <p className="text-sm text-slate-400 mt-1">Customize your SignBridge AI experience</p>
        </div>
        <button
          onClick={resetSettings}
          className="flex items-center gap-1.5 rounded-lg bg-white/5 px-3 py-2 text-sm font-medium text-slate-400 hover:text-white hover:bg-white/10 transition-colors border border-white/5"
          aria-label="Reset to defaults"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset
        </button>
      </div>

      {/* Appearance */}
      <Section title="Appearance">
        <div className="space-y-4">
          <div>
            <label className="text-sm font-medium text-slate-300 block mb-2">Theme</label>
            <div className="flex gap-2">
              {([
                { value: 'dark', icon: Moon, label: 'Dark' },
                { value: 'light', icon: Sun, label: 'Light' },
                { value: 'system', icon: Monitor, label: 'System' },
              ] as const).map(({ value, icon: Icon, label }) => (
                <button
                  key={value}
                  onClick={() => updateSetting('theme', value)}
                  className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors border ${
                    settings.theme === value
                      ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-400'
                      : 'border-white/5 bg-white/[0.02] text-slate-400 hover:bg-white/5'
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="text-sm font-medium text-slate-300 block mb-2">Text Size</label>
            <div className="flex gap-2">
              {(['normal', 'large', 'xlarge'] as const).map((size) => (
                <button
                  key={size}
                  onClick={() => updateSetting('textSize', size)}
                  className={`rounded-lg px-4 py-2 text-sm font-medium transition-colors border ${
                    settings.textSize === size
                      ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-400'
                      : 'border-white/5 bg-white/[0.02] text-slate-400 hover:bg-white/5'
                  }`}
                >
                  {size.charAt(0).toUpperCase() + size.slice(1)}
                </button>
              ))}
            </div>
          </div>

          <Toggle
            label="High Contrast"
            description="Increase contrast for better visibility"
            checked={settings.highContrast}
            onChange={(v) => updateSetting('highContrast', v)}
          />
          <Toggle
            label="Reduced Motion"
            description="Minimize animations for accessibility"
            checked={settings.reducedMotion}
            onChange={(v) => updateSetting('reducedMotion', v)}
          />
        </div>
      </Section>

      {/* Camera */}
      <Section title="Camera">
        <Toggle
          label="Mirror Camera"
          description="Flip the camera horizontally (selfie mode)"
          checked={settings.mirrorCamera}
          onChange={(v) => updateSetting('mirrorCamera', v)}
        />
      </Section>

      {/* Landmarks */}
      <Section title="Landmark Display">
        <div className="space-y-3">
          <Toggle
            label="Hand Landmarks"
            description="Show hand skeleton overlay on camera"
            checked={settings.showHandLandmarks}
            onChange={(v) => updateSetting('showHandLandmarks', v)}
          />
          <Toggle
            label="Pose Skeleton"
            description="Show body pose detection overlay"
            checked={settings.showPose}
            onChange={(v) => updateSetting('showPose', v)}
          />
          <Toggle
            label="Face Landmarks"
            description="Show facial landmark overlay (coming soon)"
            checked={settings.showFaceLandmarks}
            onChange={(v) => updateSetting('showFaceLandmarks', v)}
            disabled
          />
        </div>
      </Section>

      {/* Recognition */}
      <Section title="Recognition">
        <div className="space-y-4">
          <RangeInput
            label="Confidence Threshold"
            value={settings.confidenceThreshold}
            min={0.3}
            max={0.95}
            step={0.05}
            format={(v) => `${(v * 100).toFixed(0)}%`}
            onChange={(v) => updateSetting('confidenceThreshold', v)}
          />
          <RangeInput
            label="Sequence Length"
            value={settings.sequenceLength}
            min={10}
            max={60}
            step={5}
            format={(v) => `${v} frames`}
            onChange={(v) => updateSetting('sequenceLength', v)}
          />
        </div>
      </Section>

      {/* Speech */}
      <Section title="Text-to-Speech">
        <RangeInput
          label="Speech Rate"
          value={settings.speechRate}
          min={0.5}
          max={2.0}
          step={0.1}
          format={(v) => `${v.toFixed(1)}×`}
          onChange={(v) => updateSetting('speechRate', v)}
        />
      </Section>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-2xl border border-white/5 bg-white/[0.02] p-5">
      <h3 className="text-sm font-semibold uppercase tracking-widest text-slate-400 mb-4">{title}</h3>
      {children}
    </div>
  );
}

function Toggle({
  label,
  description,
  checked,
  onChange,
  disabled,
}: {
  label: string;
  description: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <div
      className={`flex items-center justify-between py-2 ${disabled ? 'opacity-40' : ''}`}
    >
      <div>
        <p className="text-sm font-medium text-white">{label}</p>
        <p className="text-xs text-slate-500">{description}</p>
      </div>
      <button
        onClick={() => !disabled && onChange(!checked)}
        disabled={disabled}
        className={`flex h-6 w-11 items-center rounded-full p-0.5 transition-colors ${
          checked ? 'bg-cyan-500' : 'bg-white/10'
        }`}
        role="switch"
        aria-checked={checked}
        aria-label={label}
      >
        <div
          className={`h-5 w-5 rounded-full bg-white shadow-sm transition-transform ${
            checked ? 'translate-x-5' : 'translate-x-0'
          }`}
        />
      </button>
    </div>
  );
}

function RangeInput({
  label,
  value,
  min,
  max,
  step,
  format,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
  onChange: (v: number) => void;
}) {
  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <label className="text-sm font-medium text-white">{label}</label>
        <span className="text-sm font-semibold text-cyan-400 tabular-nums">{format(value)}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full h-1.5 rounded-full bg-white/10 appearance-none cursor-pointer accent-cyan-500"
        aria-label={label}
      />
    </div>
  );
}
