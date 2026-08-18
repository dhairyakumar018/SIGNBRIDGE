/**
 * SignBridge AI — Prediction Display Component
 *
 * Shows the currently recognized sign with confidence.
 */

import { Sparkles } from 'lucide-react';
import type { RawPrediction } from '../types';

interface PredictionDisplayProps {
  prediction: RawPrediction | null;
  isDemo: boolean;
}

export default function PredictionDisplay({ prediction, isDemo }: PredictionDisplayProps) {
  const rawSign = prediction?.sign ?? '—';
  const displaySign = rawSign === 'NO_HANDS_DETECTED' ? 'SHOW HANDS' : rawSign.replace(/_/g, ' ');
  const confidence = prediction?.confidence ?? 0;
  const topPredictions = prediction?.top_predictions ?? [];

  const isHighConfidence = confidence >= 0.75;

  return (
    <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5 backdrop-blur-sm">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-xs font-semibold uppercase tracking-widest text-slate-400">
          Current Sign
        </h3>
        {isDemo && (
          <span className="rounded-full bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-400 border border-amber-500/20">
            DEMO
          </span>
        )}
      </div>

      {/* Main prediction */}
      <div className="flex items-center gap-4">
        <div
          className={`flex h-14 min-w-[4rem] items-center justify-center rounded-xl px-4 ${
            isHighConfidence
              ? 'bg-gradient-to-br from-cyan-500/20 to-indigo-500/20 border border-cyan-500/20'
              : 'bg-white/5 border border-white/5'
          }`}
        >
          <span
            className={`text-xl font-bold ${
              isHighConfidence ? 'text-cyan-300' : 'text-slate-400'
            }`}
          >
            {displaySign}
          </span>
        </div>

        <div className="space-y-1">
          <div className="flex items-center gap-1.5">
            <Sparkles
              className={`h-3.5 w-3.5 ${
                isHighConfidence ? 'text-cyan-400' : 'text-slate-500'
              }`}
            />
            <span className="text-sm font-semibold tabular-nums">
              {(confidence * 100).toFixed(1)}%
            </span>
          </div>
          <p className="text-xs text-slate-500">
            {rawSign === 'NO_HANDS_DETECTED'
              ? 'Raise hands inside frame'
              : isHighConfidence
                ? 'High confidence'
                : 'Low confidence — keep signing'}
          </p>
        </div>
      </div>

      {/* Top predictions */}
      {topPredictions.length > 1 && (
        <div className="mt-4 flex flex-wrap gap-2">
          {topPredictions.slice(1, 4).map((pred, i) => (
            <span
              key={i}
              className="inline-flex items-center gap-1 rounded-lg bg-white/[0.03] px-2 py-1 text-[11px] text-slate-400"
            >
              {pred.sign.replace(/_/g, ' ')}
              <span className="text-slate-500 tabular-nums">
                {(pred.confidence * 100).toFixed(0)}%
              </span>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
