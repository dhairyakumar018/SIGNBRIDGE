/**
 * SignBridge AI — Learn Page
 *
 * Interactive sign learning with visual guides and practice mode.
 */

import { useState } from 'react';
import { GraduationCap, Play, ChevronRight, Lock } from 'lucide-react';

const SIGN_LIBRARY = [
  { name: 'HELLO', difficulty: 'Easy', description: 'Wave your hand with fingers spread', unlocked: true },
  { name: 'THANK YOU', difficulty: 'Easy', description: 'Touch your chin and move hand forward', unlocked: true },
  { name: 'YES', difficulty: 'Easy', description: 'Make a fist and nod it up and down', unlocked: true },
  { name: 'NO', difficulty: 'Easy', description: 'Extend index and middle finger, snap them together', unlocked: true },
  { name: 'PLEASE', difficulty: 'Easy', description: 'Flat hand on chest, move in circular motion', unlocked: true },
  { name: 'SORRY', difficulty: 'Medium', description: 'Make a fist and rub it on your chest', unlocked: true },
  { name: 'GOOD', difficulty: 'Easy', description: 'Thumbs up gesture', unlocked: true },
  { name: 'BAD', difficulty: 'Easy', description: 'Thumbs down gesture', unlocked: true },
  { name: 'HELP', difficulty: 'Medium', description: 'Place fist on open palm and lift both up', unlocked: true },
  { name: 'STOP', difficulty: 'Easy', description: 'Open palm facing forward', unlocked: true },
];

export default function Learn() {
  const [selectedSign, setSelectedSign] = useState<typeof SIGN_LIBRARY[0] | null>(null);

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="text-center">
        <div className="inline-flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-500 to-purple-600 shadow-lg shadow-violet-500/20 mb-4">
          <GraduationCap className="h-8 w-8 text-white" />
        </div>
        <h2 className="text-3xl font-bold">Learn ISL Signs</h2>
        <p className="mt-2 text-slate-400 max-w-md mx-auto">
          Practice Indian Sign Language signs with real-time AI feedback.
          Start with basic signs and progress to more complex ones.
        </p>
      </div>

      {/* Sign grid */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {SIGN_LIBRARY.map((sign) => (
          <button
            key={sign.name}
            onClick={() => setSelectedSign(sign)}
            className={`group relative rounded-2xl border p-5 text-left transition-all duration-200 ${
              selectedSign?.name === sign.name
                ? 'border-cyan-500/30 bg-cyan-500/5'
                : 'border-white/5 bg-white/[0.02] hover:bg-white/[0.05] hover:border-white/10'
            }`}
          >
            <div className="flex items-start justify-between mb-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500/20 to-violet-500/20 text-lg font-bold text-indigo-300">
                {sign.name.charAt(0)}
              </div>
              {sign.unlocked ? (
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                    sign.difficulty === 'Easy'
                      ? 'bg-emerald-500/10 text-emerald-400'
                      : 'bg-amber-500/10 text-amber-400'
                  }`}
                >
                  {sign.difficulty}
                </span>
              ) : (
                <Lock className="h-4 w-4 text-slate-500" />
              )}
            </div>
            <h3 className="text-lg font-bold text-white mb-1">{sign.name.replace(/_/g, ' ')}</h3>
            <p className="text-xs text-slate-400 leading-relaxed">{sign.description}</p>
            <div className="mt-3 flex items-center gap-1 text-xs text-cyan-400 opacity-0 group-hover:opacity-100 transition-opacity">
              <span>Practice</span>
              <ChevronRight className="h-3 w-3" />
            </div>
          </button>
        ))}
      </div>

      {/* Selected sign detail */}
      {selectedSign && (
        <div className="rounded-2xl border border-white/5 bg-white/[0.03] p-6 backdrop-blur-sm">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-2xl font-bold">{selectedSign.name.replace(/_/g, ' ')}</h3>
            <button
              onClick={() => setSelectedSign(null)}
              className="text-slate-400 hover:text-white text-sm"
            >
              Close
            </button>
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            {/* Instructions */}
            <div className="space-y-4">
              <div className="rounded-xl bg-black/20 p-4 border border-white/5">
                <h4 className="text-sm font-semibold text-slate-300 mb-2">How to sign</h4>
                <p className="text-sm text-slate-400 leading-relaxed">{selectedSign.description}</p>
              </div>

              <div className="rounded-xl bg-indigo-500/5 p-4 border border-indigo-500/10">
                <h4 className="text-sm font-semibold text-indigo-300 mb-2">Tips</h4>
                <ul className="text-xs text-slate-400 space-y-1">
                  <li>• Keep your hand clearly visible in the camera</li>
                  <li>• Use good lighting — avoid backlighting</li>
                  <li>• Start slowly, then increase speed</li>
                  <li>• Practice with both hands if applicable</li>
                </ul>
              </div>
            </div>

            {/* Practice area placeholder */}
            <div className="flex flex-col items-center justify-center rounded-xl bg-black/20 border border-white/5 p-8 min-h-[200px]">
              <Play className="h-12 w-12 text-slate-500 mb-3" />
              <p className="text-sm text-slate-400 text-center">
                Open the camera on the <strong className="text-white">Translate</strong> page to practice this sign
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
