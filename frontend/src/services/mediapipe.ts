/**
 * SignBridge AI — MediaPipe Vision Service
 *
 * Runs MediaPipe Hand & Pose Landmarkers locally in browser using WebAssembly.
 * Extracts 21 hand landmarks (x,y,z per hand) and 33 pose landmarks (x,y,z,visibility).
 */

import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';
import type { FrameLandmarks, LandmarkPoint } from '../types';

export class MediaPipeVision {
  private handLandmarker: HandLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;
  private isInitialized = false;
  private isInitializing = false;

  async initialize(): Promise<boolean> {
    if (this.isInitialized) return true;
    if (this.isInitializing) return false;

    this.isInitializing = true;

    try {
      // Load WASM fileset from Google CDN
      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
      );

      // Initialize Hand Landmarker (supports 2 hands)
      this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      // Initialize Pose Landmarker
      this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      this.isInitialized = true;
      this.isInitializing = false;
      console.log('✅ MediaPipe Vision initialized with GPU acceleration');
      return true;
    } catch (err) {
      console.warn('GPU initialization failed for MediaPipe, falling back to CPU:', err);
      try {
        const vision = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
        );

        this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
        });

        this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numPoses: 1,
        });

        this.isInitialized = true;
        this.isInitializing = false;
        console.log('✅ MediaPipe Vision initialized with CPU');
        return true;
      } catch (cpuErr) {
        console.error('Failed to initialize MediaPipe:', cpuErr);
        this.isInitializing = false;
        return false;
      }
    }
  }

  detectForVideo(video: HTMLVideoElement, timestamp: number): FrameLandmarks | null {
    if (!this.isInitialized || !video || video.readyState < 2) return null;

    let leftHand: LandmarkPoint[] | null = null;
    let rightHand: LandmarkPoint[] | null = null;
    let pose: LandmarkPoint[] | null = null;

    // Detect Hands
    if (this.handLandmarker) {
      try {
        const handResults = this.handLandmarker.detectForVideo(video, timestamp);
        if (handResults && handResults.landmarks && handResults.handedness) {
          for (let i = 0; i < handResults.landmarks.length; i++) {
            const handednessLabel = handResults.handedness[i][0]?.categoryName || 'Right';
            const lms: LandmarkPoint[] = handResults.landmarks[i].map((lm) => ({
              x: lm.x,
              y: lm.y,
              z: lm.z,
            }));

            if (handednessLabel === 'Left') {
              leftHand = lms;
            } else {
              rightHand = lms;
            }
          }
        }
      } catch (e) {
        // Suppress frame timing jitter errors
      }
    }

    // Detect Pose
    if (this.poseLandmarker) {
      try {
        const poseResults = this.poseLandmarker.detectForVideo(video, timestamp);
        if (poseResults && poseResults.landmarks && poseResults.landmarks.length > 0) {
          pose = poseResults.landmarks[0].map((lm) => ({
            x: lm.x,
            y: lm.y,
            z: lm.z,
            visibility: lm.visibility,
          }));
        }
      } catch (e) {
        // Suppress frame timing jitter errors
      }
    }

    return {
      leftHand,
      rightHand,
      pose,
      timestamp,
    };
  }

  close() {
    if (this.handLandmarker) {
      this.handLandmarker.close();
      this.handLandmarker = null;
    }
    if (this.poseLandmarker) {
      this.poseLandmarker.close();
      this.poseLandmarker = null;
    }
    this.isInitialized = false;
  }

  get ready(): boolean {
    return this.isInitialized;
  }
}

// Singleton instance
export const mediaPipeVision = new MediaPipeVision();
