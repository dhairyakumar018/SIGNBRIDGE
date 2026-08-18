/**
 * SignBridge AI — FPS Counter Hook
 */

import { useRef, useState, useCallback, useEffect } from 'react';

export function useFPS() {
  const [fps, setFps] = useState(0);
  const frameTimesRef = useRef<number[]>([]);
  const rafRef = useRef<number>(0);
  const activeRef = useRef(false);

  const tick = useCallback(() => {
    const now = performance.now();
    const frameTimes = frameTimesRef.current;

    frameTimes.push(now);

    // Keep only last second of frame times
    while (frameTimes.length > 0 && frameTimes[0] < now - 1000) {
      frameTimes.shift();
    }

    setFps(frameTimes.length);

    if (activeRef.current) {
      rafRef.current = requestAnimationFrame(tick);
    }
  }, []);

  const start = useCallback(() => {
    if (!activeRef.current) {
      activeRef.current = true;
      frameTimesRef.current = [];
      rafRef.current = requestAnimationFrame(tick);
    }
  }, [tick]);

  const stop = useCallback(() => {
    activeRef.current = false;
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
    }
    setFps(0);
  }, []);

  // Cleanup
  useEffect(() => {
    return () => {
      activeRef.current = false;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  return { fps, start, stop };
}
