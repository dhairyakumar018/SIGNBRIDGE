/**
 * SignBridge AI — Camera View Component
 *
 * Webcam feed with landmark overlay canvas.
 */

import { useRef, useEffect } from 'react';
import {
  Camera,
  CameraOff,
  FlipHorizontal,
  AlertTriangle,
} from 'lucide-react';
import type { FrameLandmarks } from '../types';
import {
  drawHandLandmarks,
  drawPoseLandmarks,
  clearCanvas,
} from '../utils/landmarkDrawer';

interface CameraViewProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  cameraActive: boolean;
  cameraError: string | null;
  onToggleCamera: () => void;
  landmarks: FrameLandmarks | null;
  mirror: boolean;
  onToggleMirror: () => void;
  showHandLandmarks: boolean;
  showPose: boolean;
}

export default function CameraView({
  videoRef,
  cameraActive,
  cameraError,
  onToggleCamera,
  landmarks,
  mirror,
  onToggleMirror,
  showHandLandmarks,
  showPose,
}: CameraViewProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Draw landmarks on canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Match canvas to video dimensions
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    clearCanvas(ctx, canvas.width, canvas.height);

    if (!landmarks || !cameraActive) return;

    const opts = {
      mirror,
      canvasWidth: canvas.width,
      canvasHeight: canvas.height,
    };

    if (showHandLandmarks) {
      if (landmarks.leftHand) {
        drawHandLandmarks(ctx, landmarks.leftHand, true, opts);
      }
      if (landmarks.rightHand) {
        drawHandLandmarks(ctx, landmarks.rightHand, false, opts);
      }
    }

    if (showPose && landmarks.pose) {
      drawPoseLandmarks(ctx, landmarks.pose, opts);
    }
  }, [landmarks, cameraActive, mirror, showHandLandmarks, showPose, videoRef]);

  return (
    <div className="relative overflow-hidden rounded-2xl border border-white/5 bg-black/40">
      {/* Video + Canvas container */}
      <div className="relative aspect-[4/3] w-full bg-slate-900">
        {/* Video element */}
        <video
          ref={videoRef}
          className={`absolute inset-0 h-full w-full object-cover ${
            mirror ? 'scale-x-[-1]' : ''
          } ${cameraActive ? 'opacity-100' : 'opacity-0'}`}
          autoPlay
          playsInline
          muted
        />

        {/* Landmark overlay canvas */}
        <canvas
          ref={canvasRef}
          className={`absolute inset-0 h-full w-full ${
            mirror ? 'scale-x-[-1]' : ''
          }`}
          style={{ pointerEvents: 'none' }}
        />

        {/* Inactive state */}
        {!cameraActive && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-4">
            <div className="flex h-20 w-20 items-center justify-center rounded-full bg-white/5 border border-white/10">
              <CameraOff className="h-8 w-8 text-slate-400" />
            </div>
            <div className="text-center">
              <p className="text-sm font-medium text-slate-300">Camera is off</p>
              <p className="mt-1 text-xs text-slate-500">
                Click the button below to start
              </p>
            </div>
          </div>
        )}

        {/* Error state */}
        {cameraError && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-red-950/50 backdrop-blur-sm">
            <AlertTriangle className="h-8 w-8 text-red-400" />
            <p className="max-w-xs text-center text-sm text-red-300">{cameraError}</p>
          </div>
        )}

        {/* Detection indicators overlay */}
        {cameraActive && landmarks && (
          <div className="absolute bottom-3 left-3 flex items-center gap-2">
            {landmarks.leftHand && (
              <span className="rounded-full bg-cyan-500/20 px-2 py-0.5 text-[10px] font-medium text-cyan-300 border border-cyan-500/30 backdrop-blur-sm">
                ✋ Left
              </span>
            )}
            {landmarks.rightHand && (
              <span className="rounded-full bg-pink-500/20 px-2 py-0.5 text-[10px] font-medium text-pink-300 border border-pink-500/30 backdrop-blur-sm">
                🤚 Right
              </span>
            )}
          </div>
        )}
      </div>

      {/* Camera controls bar */}
      <div className="flex items-center justify-between border-t border-white/5 bg-white/[0.02] px-4 py-2.5">
        <button
          onClick={onToggleCamera}
          className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-all duration-200 ${
            cameraActive
              ? 'bg-red-500/10 text-red-400 hover:bg-red-500/20 border border-red-500/20'
              : 'bg-cyan-500/10 text-cyan-400 hover:bg-cyan-500/20 border border-cyan-500/20'
          }`}
          aria-label={cameraActive ? 'Stop camera' : 'Start camera'}
        >
          {cameraActive ? (
            <>
              <CameraOff className="h-4 w-4" />
              Stop Camera
            </>
          ) : (
            <>
              <Camera className="h-4 w-4" />
              Start Camera
            </>
          )}
        </button>

        <button
          onClick={onToggleMirror}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
            mirror
              ? 'bg-white/10 text-white'
              : 'bg-white/5 text-slate-400 hover:text-white'
          }`}
          aria-label={mirror ? 'Disable mirror' : 'Enable mirror'}
        >
          <FlipHorizontal className="h-3.5 w-3.5" />
          Mirror
        </button>
      </div>
    </div>
  );
}
