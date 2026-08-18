/**
 * SignBridge AI — About Page
 */

import {
  Heart,
  Brain,
  Camera,
  Cpu,
  Globe,
  Lock,
  AlertTriangle,
} from 'lucide-react';

export default function About() {
  return (
    <div className="max-w-3xl mx-auto space-y-8">
      {/* Hero */}
      <div className="text-center py-8">
        <h2 className="text-4xl font-bold mb-3">
          About <span className="text-cyan-400">SignBridge AI</span>
        </h2>
        <p className="text-lg text-slate-400 max-w-xl mx-auto leading-relaxed">
          An open-source AI system for real-time Indian Sign Language recognition.
          Bridging communication through technology.
        </p>
      </div>

      {/* Tech stack */}
      <div className="rounded-2xl border border-white/5 bg-white/[0.02] p-6">
        <h3 className="text-lg font-bold mb-4">Technology</h3>
        <div className="grid sm:grid-cols-2 gap-4">
          <TechCard icon={Camera} title="Computer Vision" desc="MediaPipe for real-time hand, pose, and face landmark detection" />
          <TechCard icon={Brain} title="AI Model" desc="Temporal BiLSTM neural network for sequence-based sign recognition" />
          <TechCard icon={Cpu} title="Local Inference" desc="All processing runs on your device — no cloud API required" />
          <TechCard icon={Globe} title="Web-Based" desc="React + TypeScript frontend, FastAPI + Python backend" />
        </div>
      </div>

      {/* Privacy */}
      <div className="rounded-2xl border border-emerald-500/10 bg-emerald-500/5 p-6">
        <div className="flex items-center gap-3 mb-4">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-500/10">
            <Lock className="h-5 w-5 text-emerald-400" />
          </div>
          <h3 className="text-lg font-bold text-emerald-300">Privacy First</h3>
        </div>
        <div className="space-y-3 text-sm text-slate-400">
          <p>🔒 <strong className="text-emerald-300">Your camera feed stays on your device.</strong></p>
          <p>SignBridge AI processes everything locally. Your webcam data is never uploaded to any server by default.</p>
          <ul className="list-disc list-inside space-y-1 ml-4">
            <li>Camera frames are processed in-browser using MediaPipe</li>
            <li>Only extracted landmark coordinates (not images) are sent to the local backend</li>
            <li>No recordings are stored without your explicit permission</li>
            <li>No cloud AI APIs are required for core functionality</li>
          </ul>
        </div>
      </div>

      {/* Ethics */}
      <div className="rounded-2xl border border-amber-500/10 bg-amber-500/5 p-6">
        <div className="flex items-center gap-3 mb-4">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-500/10">
            <AlertTriangle className="h-5 w-5 text-amber-400" />
          </div>
          <h3 className="text-lg font-bold text-amber-300">Important Disclaimer</h3>
        </div>
        <div className="text-sm text-slate-400 space-y-3">
          <p>
            This system is an <strong className="text-white">assistive technology prototype</strong> and
            should not be described as a perfect replacement for professional human sign-language interpretation.
          </p>
          <p>Recognition accuracy can vary based on:</p>
          <ul className="list-disc list-inside space-y-1 ml-4">
            <li>Signer's style and speed</li>
            <li>Lighting conditions and camera angle</li>
            <li>Background complexity</li>
            <li>Training dataset coverage</li>
            <li>Hand occlusion</li>
          </ul>
          <p className="font-medium text-amber-300">
            We do not claim "100% accurate sign language translation."
            Only measured performance on the actual evaluation dataset is reported.
          </p>
        </div>
      </div>

      {/* Architecture */}
      <div className="rounded-2xl border border-white/5 bg-white/[0.02] p-6">
        <h3 className="text-lg font-bold mb-4">Architecture</h3>
        <div className="rounded-xl bg-black/30 p-4 font-mono text-xs text-slate-400 leading-relaxed overflow-x-auto">
          <pre>{`Camera → Frame Capture → MediaPipe Detection
  ├── Left Hand (21 landmarks)
  ├── Right Hand (21 landmarks)
  └── Pose (33 landmarks)
          ↓
  Landmark Normalization
          ↓
  Sequence Buffer (30 frames)
          ↓
  Temporal AI Model (BiLSTM)
          ↓
  ├── Sign Prediction
  └── Confidence Score
          ↓
  Prediction Smoothing
          ↓
  Sentence Builder → TTS`}</pre>
        </div>
      </div>

      {/* Open source */}
      <div className="rounded-2xl border border-white/5 bg-white/[0.02] p-6 text-center">
        <Heart className="h-8 w-8 text-pink-400 mx-auto mb-3" />
        <h3 className="text-lg font-bold mb-2">Open Source</h3>
        <p className="text-sm text-slate-400 mb-4">
          SignBridge AI is released under the MIT License.
          Contributions are welcome!
        </p>
        <p className="text-xs text-slate-500">
          Built with ❤️ for the Indian Sign Language community
        </p>
      </div>
    </div>
  );
}

function TechCard({
  icon: Icon,
  title,
  desc,
}: {
  icon: React.ElementType;
  title: string;
  desc: string;
}) {
  return (
    <div className="flex items-start gap-3 rounded-xl bg-white/[0.03] p-4 border border-white/5">
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-cyan-500/10">
        <Icon className="h-4 w-4 text-cyan-400" />
      </div>
      <div>
        <h4 className="text-sm font-semibold text-white">{title}</h4>
        <p className="text-xs text-slate-400 mt-0.5">{desc}</p>
      </div>
    </div>
  );
}
