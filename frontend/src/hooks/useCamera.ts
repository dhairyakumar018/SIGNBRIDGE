/**
 * SignBridge AI — Camera Hook
 *
 * Manages webcam access, permissions, and stream lifecycle.
 */

import { useState, useCallback, useRef, useEffect } from 'react';
import type { CameraStatus } from '../types';
import { CONFIG } from '../utils/config';

interface UseCameraReturn {
  status: CameraStatus;
  error: string | null;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  startCamera: () => Promise<void>;
  stopCamera: () => void;
  toggleCamera: () => Promise<void>;
}

export function useCamera(): UseCameraReturn {
  const [status, setStatus] = useState<CameraStatus>('idle');
  const [error, setError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const startCamera = useCallback(async () => {
    setStatus('requesting');
    setError(null);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: CONFIG.CAMERA_WIDTH },
          height: { ideal: CONFIG.CAMERA_HEIGHT },
          facingMode: 'user',
          frameRate: { ideal: CONFIG.TARGET_FPS },
        },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setStatus('active');
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Camera unavailable';

      if (message.includes('Permission') || message.includes('NotAllowed')) {
        setStatus('denied');
        setError('Camera permission denied. Please allow camera access in your browser settings.');
      } else if (message.includes('NotFound') || message.includes('DevicesNotFound')) {
        setStatus('error');
        setError('No camera found. Please connect a webcam and try again.');
      } else {
        setStatus('error');
        setError(`Camera error: ${message}`);
      }
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setStatus('idle');
    setError(null);
  }, []);

  const toggleCamera = useCallback(async () => {
    if (status === 'active') {
      stopCamera();
    } else {
      await startCamera();
    }
  }, [status, startCamera, stopCamera]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  return {
    status,
    error,
    videoRef,
    startCamera,
    stopCamera,
    toggleCamera,
  };
}
