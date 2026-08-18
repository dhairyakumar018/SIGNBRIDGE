/**
 * SignBridge AI — Sentence Builder Component
 *
 * Displays the translated text with controls for speak, delete, clear.
 */

import { Volume2, Delete, Trash2, Copy, Check, Edit3 } from 'lucide-react';
import { useState } from 'react';
import { getTTS } from '../services/tts';
import type { SentenceWord } from '../types';

interface SentenceBuilderProps {
  sentence: string;
  words: SentenceWord[];
  onDelete: () => void;
  onClear: () => void;
  onEdit: (text: string) => void;
  onSave: () => void;
  onPresetPhrase?: (phrase: string) => void;
  speechRate: number;
  speechVoice: string;
}

export default function SentenceBuilderUI({
  sentence,
  words,
  onDelete,
  onClear,
  onEdit,
  onSave,
  onPresetPhrase,
  speechRate,
  speechVoice,
}: SentenceBuilderProps) {
  const [copied, setCopied] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [editText, setEditText] = useState('');
  const tts = getTTS();

  const handleSpeak = () => {
    if (sentence.trim()) {
      tts.speak(sentence, speechRate, speechVoice);
    }
  };

  const handleCopy = async () => {
    if (sentence.trim()) {
      await navigator.clipboard.writeText(sentence);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleStartEdit = () => {
    setEditText(sentence);
    setIsEditing(true);
  };

  const handleSaveEdit = () => {
    onEdit(editText);
    setIsEditing(false);
  };

  return (
    <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-5 backdrop-blur-sm">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-xs font-semibold uppercase tracking-widest text-slate-400">
          Translated Text
        </h3>
        <span className="text-xs text-slate-500 tabular-nums">{words.length} words</span>
      </div>

      {/* Sentence display / edit area */}
      <div className="min-h-[5rem] rounded-xl bg-black/20 border border-white/5 p-4 mb-4">
        {isEditing ? (
          <div className="space-y-2">
            <textarea
              value={editText}
              onChange={(e) => setEditText(e.target.value)}
              className="w-full bg-transparent text-lg text-white resize-none outline-none placeholder-slate-600"
              rows={2}
              autoFocus
              aria-label="Edit translated text"
            />
            <div className="flex gap-2">
              <button
                onClick={handleSaveEdit}
                className="rounded-lg bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-400 hover:bg-cyan-500/20 transition-colors"
              >
                Save
              </button>
              <button
                onClick={() => setIsEditing(false)}
                className="rounded-lg bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-400 hover:bg-white/10 transition-colors"
              >
                Cancel
              </button>
            </div>
          </div>
        ) : sentence.trim() ? (
          <p className="text-lg leading-relaxed text-white">
            "{sentence}"
          </p>
        ) : (
          <p className="text-lg text-slate-600 italic">
            Start signing to see translated text...
          </p>
        )}
      </div>

      {/* Word bubbles */}
      {words.length > 0 && !isEditing && (
        <div className="flex flex-wrap gap-1.5 mb-4">
          {words.map((w, i) => (
            <span
              key={i}
              className={`inline-flex items-center rounded-lg px-2 py-1 text-xs font-medium ${
                w.isDemo
                  ? 'bg-amber-500/10 text-amber-300 border border-amber-500/10'
                  : 'bg-cyan-500/10 text-cyan-300 border border-cyan-500/10'
              }`}
              title={`Confidence: ${(w.confidence * 100).toFixed(1)}%`}
            >
              {w.word}
            </span>
          ))}
        </div>
      )}

      {/* Quick Day-to-Day Conversation Phrases */}
      {onPresetPhrase && (
        <div className="mb-4">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
            Quick Everyday Conversation Phrases
          </div>
          <div className="flex flex-wrap gap-1.5">
            {[
              'Hello how are you',
              'Thank you very much',
              'Please help me',
              'Good morning',
              'Nice to meet you',
              'Where is the bathroom',
            ].map((phrase) => (
              <button
                key={phrase}
                onClick={() => onPresetPhrase(phrase)}
                className="rounded-lg bg-white/[0.04] hover:bg-cyan-500/10 hover:text-cyan-300 text-[11px] text-slate-400 px-2.5 py-1 transition-colors border border-white/5"
              >
                💬 {phrase}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Action buttons */}
      <div className="flex flex-wrap items-center gap-2">
        <button
          onClick={handleSpeak}
          disabled={!sentence.trim()}
          className="flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-lg shadow-cyan-500/20 transition-all hover:shadow-cyan-500/30 hover:brightness-110 disabled:opacity-30 disabled:cursor-not-allowed disabled:shadow-none"
          aria-label="Speak translated text"
        >
          <Volume2 className="h-4 w-4" />
          Speak
        </button>

        <button
          onClick={onDelete}
          disabled={words.length === 0}
          className="flex items-center gap-1.5 rounded-xl bg-white/5 px-3 py-2.5 text-sm font-medium text-slate-300 hover:bg-white/10 transition-colors disabled:opacity-30 disabled:cursor-not-allowed border border-white/5"
          aria-label="Delete last word"
        >
          <Delete className="h-4 w-4" />
          Delete
        </button>

        <button
          onClick={onClear}
          disabled={words.length === 0}
          className="flex items-center gap-1.5 rounded-xl bg-white/5 px-3 py-2.5 text-sm font-medium text-slate-300 hover:bg-white/10 transition-colors disabled:opacity-30 disabled:cursor-not-allowed border border-white/5"
          aria-label="Clear all text"
        >
          <Trash2 className="h-4 w-4" />
          Clear
        </button>

        <button
          onClick={handleCopy}
          disabled={!sentence.trim()}
          className="flex items-center gap-1.5 rounded-xl bg-white/5 px-3 py-2.5 text-sm font-medium text-slate-300 hover:bg-white/10 transition-colors disabled:opacity-30 disabled:cursor-not-allowed border border-white/5"
          aria-label="Copy text to clipboard"
        >
          {copied ? <Check className="h-4 w-4 text-emerald-400" /> : <Copy className="h-4 w-4" />}
          {copied ? 'Copied' : 'Copy'}
        </button>

        <button
          onClick={handleStartEdit}
          disabled={words.length === 0 || isEditing}
          className="flex items-center gap-1.5 rounded-xl bg-white/5 px-3 py-2.5 text-sm font-medium text-slate-300 hover:bg-white/10 transition-colors disabled:opacity-30 disabled:cursor-not-allowed border border-white/5"
          aria-label="Edit text manually"
        >
          <Edit3 className="h-4 w-4" />
          Edit
        </button>

        <button
          onClick={onSave}
          disabled={!sentence.trim()}
          className="ml-auto flex items-center gap-1.5 rounded-xl bg-emerald-500/10 px-3 py-2.5 text-sm font-medium text-emerald-400 hover:bg-emerald-500/20 transition-colors disabled:opacity-30 disabled:cursor-not-allowed border border-emerald-500/20"
          aria-label="Save to history"
        >
          Save
        </button>
      </div>
    </div>
  );
}
