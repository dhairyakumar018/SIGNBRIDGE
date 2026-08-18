/**
 * SignBridge AI — Canvas Landmark Drawing Utilities
 *
 * Draws hand skeletons, pose landmarks, and connection lines on a canvas overlay.
 */

import type { LandmarkPoint } from '../types';

// Hand landmark connections (MediaPipe hand topology)
const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [0, 9], [9, 10], [10, 11], [11, 12],   // Middle
  [0, 13], [13, 14], [14, 15], [15, 16], // Ring
  [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
  [5, 9], [9, 13], [13, 17],             // Palm
];

// Pose landmark connections (upper body)
const POSE_CONNECTIONS: [number, number][] = [
  [11, 12], // Shoulders
  [11, 13], [13, 15], // Left arm
  [12, 14], [14, 16], // Right arm
  [11, 23], [12, 24], // Torso
  [23, 24], // Hips
];

interface DrawOptions {
  mirror?: boolean;
  canvasWidth: number;
  canvasHeight: number;
}

function toCanvas(lm: LandmarkPoint, opts: DrawOptions): { x: number; y: number } {
  const x = opts.mirror ? (1 - lm.x) * opts.canvasWidth : lm.x * opts.canvasWidth;
  const y = lm.y * opts.canvasHeight;
  return { x, y };
}

export function drawHandLandmarks(
  ctx: CanvasRenderingContext2D,
  landmarks: LandmarkPoint[],
  isLeft: boolean,
  opts: DrawOptions
): void {
  if (!landmarks || landmarks.length === 0) return;

  const color = isLeft ? '#00E5FF' : '#FF6090';
  const connColor = isLeft ? 'rgba(0, 229, 255, 0.5)' : 'rgba(255, 96, 144, 0.5)';

  // Draw connections
  ctx.strokeStyle = connColor;
  ctx.lineWidth = 2;
  for (const [i, j] of HAND_CONNECTIONS) {
    if (i < landmarks.length && j < landmarks.length) {
      const a = toCanvas(landmarks[i], opts);
      const b = toCanvas(landmarks[j], opts);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
  }

  // Draw landmarks
  for (const lm of landmarks) {
    const { x, y } = toCanvas(lm, opts);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = 'rgba(0, 0, 0, 0.3)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

export function drawPoseLandmarks(
  ctx: CanvasRenderingContext2D,
  landmarks: LandmarkPoint[],
  opts: DrawOptions
): void {
  if (!landmarks || landmarks.length === 0) return;

  const color = '#A78BFA';
  const connColor = 'rgba(167, 139, 250, 0.4)';

  // Draw connections
  ctx.strokeStyle = connColor;
  ctx.lineWidth = 3;
  for (const [i, j] of POSE_CONNECTIONS) {
    if (i < landmarks.length && j < landmarks.length) {
      const visI = landmarks[i].visibility ?? 1;
      const visJ = landmarks[j].visibility ?? 1;
      if (visI < 0.3 || visJ < 0.3) continue;

      const a = toCanvas(landmarks[i], opts);
      const b = toCanvas(landmarks[j], opts);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
  }

  // Draw key pose points
  const keyPoints = [11, 12, 13, 14, 15, 16, 23, 24]; // Upper body
  for (const idx of keyPoints) {
    if (idx >= landmarks.length) continue;
    const vis = landmarks[idx].visibility ?? 1;
    if (vis < 0.3) continue;

    const { x, y } = toCanvas(landmarks[idx], opts);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function clearCanvas(ctx: CanvasRenderingContext2D, width: number, height: number): void {
  ctx.clearRect(0, 0, width, height);
}
