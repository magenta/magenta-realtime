import {useEffect, useState} from 'react';
import {MONO_DETECTION} from '../constants';
import {onNativeEvent} from './useA2aState';

/**
 * Detects a stereo input that is really mono: one channel stays silent for a
 * while (see MONO_DETECTION) as the other carries signal. Returns the Mono
 * channel-mode value to suggest, or null. Both channels silent keeps the
 * current state.
 */
export function useFalseStereo(
  channelMode: number,
  enabled: boolean,
): number | null {
  const [suggestion, setSuggestion] = useState<number | null>(null);

  useEffect(() => {
    setSuggestion(null);
    if (!enabled || channelMode > 0) return;
    // Channel-mode protocol: 0 = stereo 1+2, -n = stereo pair starting at n.
    const firstChannel = channelMode === 0 ? 1 : -channelMode;
    let lopsidedFrames = 0;
    return onNativeEvent('frame', frame => {
      const leftActive = frame.rawInPeakL >= MONO_DETECTION.silentPeak;
      const rightActive = frame.rawInPeakR >= MONO_DETECTION.silentPeak;
      if (leftActive !== rightActive) {
        lopsidedFrames++;
        if (lopsidedFrames >= MONO_DETECTION.frames) {
          setSuggestion(leftActive ? firstChannel : firstChannel + 1);
        }
      } else if (leftActive && rightActive) {
        lopsidedFrames = 0;
        setSuggestion(null);
      }
    });
  }, [channelMode, enabled]);

  // Dev only: `debugFalseStereo('left' | 'right' | null)` in the console
  // shows the suggestion as if that side were the active one, or clears it.
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    const firstChannel = channelMode === 0 ? 1 : Math.abs(channelMode);
    window.debugFalseStereo = side =>
      setSuggestion(
        side === 'left'
          ? firstChannel
          : side === 'right'
            ? firstChannel + 1
            : null,
      );
    return () => {
      delete window.debugFalseStereo;
    };
  }, [channelMode]);

  return suggestion;
}

declare global {
  interface Window {
    debugFalseStereo?: (side: 'left' | 'right' | null) => void;
  }
}
