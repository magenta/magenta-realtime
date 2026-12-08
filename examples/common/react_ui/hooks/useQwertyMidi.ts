import {useState, useRef, useCallback, useEffect} from 'react';

const KEY_TO_SEMITONE: Record<string, number> = {
  a: 0,
  w: 1,
  s: 2,
  e: 3,
  d: 4,
  f: 5,
  t: 6,
  g: 7,
  y: 8,
  h: 9,
  u: 10,
  j: 11,
  k: 12,
  o: 13,
  l: 14,
  p: 15,
  ';': 16,
};

export const SEMITONE_TO_KEY: Record<number, string> = Object.fromEntries(
  Object.entries(KEY_TO_SEMITONE).map(([key, semi]) => [semi, key]),
);

export interface UseQwertyMidiOptions {
  enabled: boolean;
  defaultBaseNote?: number;
  minOctaveOffset?: number;
  maxOctaveOffset?: number;
  onNoteEvent: (note: number, on: boolean) => void;
}

export interface UseQwertyMidiResult {
  baseNote: number;
  octaveOffset: number;
  octaveNumber: number;
  octaveLabel: string;
  handleOctaveDown: () => void;
  handleOctaveUp: () => void;
  canOctaveDown: boolean;
  canOctaveUp: boolean;
}

export function useQwertyMidi({
  enabled,
  defaultBaseNote = 48,
  minOctaveOffset = -2,
  maxOctaveOffset = 4,
  onNoteEvent,
}: UseQwertyMidiOptions): UseQwertyMidiResult {
  const [octaveOffset, setOctaveOffset] = useState(0);
  const pressedKeys = useRef<Map<string, number>>(new Map());

  const onNoteEventRef = useRef(onNoteEvent);
  onNoteEventRef.current = onNoteEvent;

  const currentBaseNote = defaultBaseNote + octaveOffset * 12;
  const baseNoteRef = useRef(currentBaseNote);
  baseNoteRef.current = currentBaseNote;

  const handleOctaveDown = useCallback(() => {
    setOctaveOffset(prev => Math.max(minOctaveOffset, prev - 1));
  }, [minOctaveOffset]);

  const handleOctaveUp = useCallback(() => {
    setOctaveOffset(prev => Math.min(maxOctaveOffset, prev + 1));
  }, [maxOctaveOffset]);

  useEffect(() => {
    if (!enabled) {
      pressedKeys.current.forEach(note => {
        onNoteEventRef.current(note, false);
      });
      pressedKeys.current.clear();
      return;
    }

    const handleDown = (e: KeyboardEvent) => {
      if (
        document.activeElement instanceof HTMLInputElement ||
        document.activeElement instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const key = e.key.toLowerCase();
      if (key === 'z') {
        e.preventDefault();
        if (e.repeat) return;
        handleOctaveDown();
        return;
      }
      if (key === 'x') {
        e.preventDefault();
        if (e.repeat) return;
        handleOctaveUp();
        return;
      }
      const semi = KEY_TO_SEMITONE[key];
      if (semi === undefined) return;
      e.preventDefault();
      if (e.repeat) return;
      if (pressedKeys.current.has(key)) return;
      const note = baseNoteRef.current + semi;
      if (note < 0 || note > 127) return;
      pressedKeys.current.set(key, note);
      onNoteEventRef.current(note, true);
    };

    const handleUp = (e: KeyboardEvent) => {
      const key = e.key.toLowerCase();
      const note = pressedKeys.current.get(key);
      if (note === undefined) return;
      pressedKeys.current.delete(key);
      onNoteEventRef.current(note, false);
    };

    const handleBlur = () => {
      pressedKeys.current.forEach(note => {
        onNoteEventRef.current(note, false);
      });
      pressedKeys.current.clear();
    };

    window.addEventListener('keydown', handleDown);
    window.addEventListener('keyup', handleUp);
    window.addEventListener('blur', handleBlur);
    return () => {
      window.removeEventListener('keydown', handleDown);
      window.removeEventListener('keyup', handleUp);
      window.removeEventListener('blur', handleBlur);
      handleBlur();
    };
  }, [enabled, handleOctaveDown, handleOctaveUp]);

  const octaveNumber = Math.floor(currentBaseNote / 12) - 1;
  const octaveLabel = `C${octaveNumber}`;

  return {
    baseNote: currentBaseNote,
    octaveOffset,
    octaveNumber,
    octaveLabel,
    handleOctaveDown,
    handleOctaveUp,
    canOctaveDown: octaveOffset > minOctaveOffset,
    canOctaveUp: octaveOffset < maxOctaveOffset,
  };
}
