/**
 * SignBridge AI — History Page
 */

import { useState } from 'react';
import { Volume2, Copy, Check, Trash2, Clock, AlertCircle } from 'lucide-react';
import { useHistory } from '../hooks/useHistory';
import { getTTS } from '../services/tts';

export default function HistoryPage() {
  const { history, deleteEntry, clearHistory } = useHistory();
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleSpeak = (text: string) => {
    getTTS().speak(text);
  };

  const handleCopy = async (id: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const formatTime = (ts: number) => {
    const d = new Date(ts);
    return d.toLocaleString();
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold">Translation History</h2>
          <p className="text-sm text-slate-400 mt-1">
            {history.length} saved translation{history.length !== 1 ? 's' : ''}
          </p>
        </div>
        {history.length > 0 && (
          <button
            onClick={clearHistory}
            className="flex items-center gap-1.5 rounded-lg bg-red-500/10 px-3 py-2 text-sm font-medium text-red-400 hover:bg-red-500/20 transition-colors border border-red-500/20"
            aria-label="Clear all history"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear All
          </button>
        )}
      </div>

      {history.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-20 text-center">
          <Clock className="h-12 w-12 text-slate-600 mb-4" />
          <h3 className="text-lg font-semibold text-slate-400">No history yet</h3>
          <p className="text-sm text-slate-500 mt-1 max-w-xs">
            Translated sentences will appear here when you save them from the translator.
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {history.map((entry) => (
            <div
              key={entry.id}
              className="rounded-2xl border border-white/5 bg-white/[0.02] p-4 hover:bg-white/[0.04] transition-colors"
            >
              <div className="flex items-start justify-between gap-4">
                <div className="flex-1 min-w-0">
                  <p className="text-lg text-white leading-relaxed">"{entry.sentence}"</p>
                  <div className="flex items-center gap-3 mt-2 text-xs text-slate-500">
                    <span className="flex items-center gap-1">
                      <Clock className="h-3 w-3" />
                      {formatTime(entry.createdAt)}
                    </span>
                    <span>{entry.words.length} words</span>
                    {entry.words.some((w) => w.isDemo) && (
                      <span className="flex items-center gap-1 text-amber-500">
                        <AlertCircle className="h-3 w-3" />
                        Demo
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    onClick={() => handleSpeak(entry.sentence)}
                    className="flex h-8 w-8 items-center justify-center rounded-lg bg-white/5 text-slate-400 hover:text-cyan-400 hover:bg-cyan-500/10 transition-colors"
                    aria-label="Speak this sentence"
                  >
                    <Volume2 className="h-4 w-4" />
                  </button>
                  <button
                    onClick={() => handleCopy(entry.id, entry.sentence)}
                    className="flex h-8 w-8 items-center justify-center rounded-lg bg-white/5 text-slate-400 hover:text-white hover:bg-white/10 transition-colors"
                    aria-label="Copy text"
                  >
                    {copiedId === entry.id ? <Check className="h-4 w-4 text-emerald-400" /> : <Copy className="h-4 w-4" />}
                  </button>
                  <button
                    onClick={() => deleteEntry(entry.id)}
                    className="flex h-8 w-8 items-center justify-center rounded-lg bg-white/5 text-slate-400 hover:text-red-400 hover:bg-red-500/10 transition-colors"
                    aria-label="Delete entry"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>

              {/* Word bubbles */}
              <div className="flex flex-wrap gap-1 mt-3">
                {entry.words.map((w, i) => (
                  <span
                    key={i}
                    className="rounded-md bg-white/5 px-1.5 py-0.5 text-[10px] text-slate-400"
                    title={`${(w.confidence * 100).toFixed(0)}% confidence`}
                  >
                    {w.word}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
