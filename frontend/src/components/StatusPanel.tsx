/**
 * SignBridge AI — Status Panel Component
 *
 * Displays AI model status, FPS, confidence, and sequence buffer progress.
 */

import { Activity, Cpu, Brain, Layers, Eye, EyeOff } from 'lucide-react';
import type { ModelInfo, PredictionResult } from '../types';

interface StatusPanelProps {
  fps: number;
  modelInfo: ModelInfo | null;
  lastPrediction: PredictionResult | null;
  cameraActive: boolean;
  wsConnected: boolean;
}

export default function StatusPanel({
  fps,
  modelInfo,
  lastPrediction,
  cameraActive,
  wsConnected,
}: StatusPanelProps) {
  const bufferProgress = lastPrediction?.buffer_progress ?? 0;
  const confidence = lastPrediction?.raw_prediction?.confidence ?? 0;
  const hasLeftHand = lastPrediction?.has_left_hand ?? false;
  const hasRightHand = lastPrediction?.has_right_hand ?? false;
  const hasPose = lastPrediction?.has_pose ?? false;

  return (
    <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-4 backdrop-blur-sm space-y-4">
      <h3 className="text-xs font-semibold uppercase tracking-widest text-slate-400">
        AI Status
      </h3>

      {/* Status indicators */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <StatusItem
          icon={<Activity className="h-3.5 w-3.5" />}
          label="Camera"
          value={cameraActive ? 'Active' : 'Off'}
          active={cameraActive}
        />
        <StatusItem
          icon={<Brain className="h-3.5 w-3.5" />}
          label="AI Model"
          value={modelInfo?.is_demo ? 'Demo' : modelInfo?.is_loaded ? 'Ready' : 'Not Loaded'}
          active={modelInfo?.is_loaded ?? false}
          warning={modelInfo?.is_demo}
        />
        <StatusItem
          icon={<Cpu className="h-3.5 w-3.5" />}
          label="Device"
          value={modelInfo?.device?.toUpperCase() ?? 'CPU'}
          active
        />
        <StatusItem
          icon={<Layers className="h-3.5 w-3.5" />}
          label="WebSocket"
          value={wsConnected ? 'Connected' : 'Disconnected'}
          active={wsConnected}
        />
      </div>

      {/* Model info */}
      {modelInfo && (
        <div className="rounded-xl bg-white/[0.03] p-3 text-xs text-slate-400 space-y-1">
          <div className="flex justify-between">
            <span>Model</span>
            <span className="text-white font-medium">{modelInfo.name}</span>
          </div>
          <div className="flex justify-between">
            <span>Classes</span>
            <span className="text-white font-medium">{modelInfo.num_classes}</span>
          </div>
        </div>
      )}

      {/* FPS */}
      <div className="flex items-center justify-between">
        <span className="text-xs text-slate-400">FPS</span>
        <span
          className={`text-lg font-bold tabular-nums ${
            fps >= 20 ? 'text-emerald-400' : fps >= 10 ? 'text-amber-400' : 'text-red-400'
          }`}
        >
          {fps}
        </span>
      </div>

      {/* Confidence */}
      <div>
        <div className="flex items-center justify-between mb-1.5">
          <span className="text-xs text-slate-400">Confidence</span>
          <span className="text-sm font-semibold text-white tabular-nums">
            {(confidence * 100).toFixed(0)}%
          </span>
        </div>
        <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
          <div
            className={`h-full rounded-full transition-all duration-300 ${
              confidence >= 0.75
                ? 'bg-gradient-to-r from-emerald-500 to-cyan-500'
                : confidence >= 0.5
                  ? 'bg-gradient-to-r from-amber-500 to-orange-500'
                  : 'bg-gradient-to-r from-red-500 to-pink-500'
            }`}
            style={{ width: `${confidence * 100}%` }}
          />
        </div>
      </div>

      {/* Sequence buffer */}
      <div>
        <div className="flex items-center justify-between mb-1.5">
          <span className="text-xs text-slate-400">Sequence</span>
          <span className="text-xs text-slate-400 tabular-nums">
            {lastPrediction?.buffer_frames ?? 0}/{lastPrediction?.sequence_length ?? 30}
          </span>
        </div>
        <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
          <div
            className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-500 transition-all duration-200"
            style={{ width: `${bufferProgress * 100}%` }}
          />
        </div>
      </div>

      {/* Detection status */}
      <div className="flex items-center gap-2 flex-wrap">
        <DetectionBadge label="Left Hand" active={hasLeftHand} />
        <DetectionBadge label="Right Hand" active={hasRightHand} />
        <DetectionBadge label="Pose" active={hasPose} />
      </div>

      {/* Demo mode warning */}
      {modelInfo?.is_demo && (
        <div className="rounded-lg bg-amber-500/10 border border-amber-500/20 px-3 py-2 text-xs text-amber-300">
          <strong>DEMO MODE</strong> — Predictions are simulated.
          <br />
          Train a model for real recognition.
        </div>
      )}
    </div>
  );
}

function StatusItem({
  icon,
  label,
  value,
  active,
  warning,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  active: boolean;
  warning?: boolean;
}) {
  return (
    <div className="flex items-center gap-2 rounded-lg bg-white/[0.03] p-2">
      <div
        className={`flex h-7 w-7 items-center justify-center rounded-lg ${
          warning
            ? 'bg-amber-500/10 text-amber-400'
            : active
              ? 'bg-emerald-500/10 text-emerald-400'
              : 'bg-white/5 text-slate-500'
        }`}
      >
        {icon}
      </div>
      <div className="min-w-0">
        <div className="text-[10px] text-slate-500">{label}</div>
        <div className="text-xs font-medium truncate">{value}</div>
      </div>
    </div>
  );
}

function DetectionBadge({ label, active }: { label: string; active: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
        active
          ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
          : 'bg-white/5 text-slate-500 border border-white/5'
      }`}
    >
      {active ? (
        <Eye className="h-2.5 w-2.5" />
      ) : (
        <EyeOff className="h-2.5 w-2.5" />
      )}
      {label}
    </span>
  );
}
