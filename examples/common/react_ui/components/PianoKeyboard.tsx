/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
import {useRef, useCallback, type PointerEvent} from 'react';
import {SEMITONE_TO_KEY} from '../hooks/useQwertyMidi';
import styles from './PianoKeyboard.module.css';

export interface PianoKeyboardProps {
  activeNotes: number[];
  accentColor: string;
  startNote?: number; // MIDI note number
  endNote?: number;
  keyboardMidiEnabled?: boolean;
  onNoteOn?: (note: number) => void;
  onNoteOff?: (note: number) => void;
  whiteKeyColor?: string;
  blackKeyColor?: string;
  /** Show "C0", "C1", … labels on every C key */
  showOctaveLabels?: boolean;
  /** Gap between white keys in px (default 2) */
  gap?: number;
  /** Border radius for keys in px (default 4) */
  keyBorderRadius?: number;
  /** Font size for octave labels in px (default 9) */
  octaveLabelFontSize?: number;
  /** Font size for QWERTY key labels in px (default 20) */
  qwertyLabelFontSize?: number;
  /** MIDI note for QWERTY mapping base (defaults to startNote) */
  keyboardBaseNote?: number;
}

const BLACK_KEYS = new Set([1, 3, 6, 8, 10]);

function octaveLabel(midiNote: number): string | null {
  if (midiNote % 12 !== 0) return null;
  const octave = Math.floor(midiNote / 12) - 1;
  return `C${octave}`;
}

export function PianoKeyboard({
  activeNotes,
  accentColor,
  startNote = 60,
  endNote = 76,
  keyboardMidiEnabled = false,
  onNoteOn,
  onNoteOff,
  whiteKeyColor = '#FAFAFA',
  blackKeyColor = '#000',
  showOctaveLabels = false,
  gap = 2,
  keyBorderRadius = 4,
  octaveLabelFontSize = 9,
  qwertyLabelFontSize = 20,
  keyboardBaseNote,
}: PianoKeyboardProps) {
  const activeSet = new Set(activeNotes);
  const containerRef = useRef<HTMLDivElement | null>(null);
  // Track which note is currently held by the pointer
  const heldNoteRef = useRef<number | null>(null);

  const getNoteFromPoint = useCallback(
    (x: number, y: number): number | null => {
      const els = document.elementsFromPoint(x, y);
      for (const el of els) {
        const noteAttr = (el as HTMLElement).dataset?.note;
        if (noteAttr !== undefined) return parseInt(noteAttr, 10);
      }
      return null;
    },
    [],
  );

  const handlePointerDown = useCallback(
    (e: PointerEvent) => {
      e.preventDefault();
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
      const note = getNoteFromPoint(e.clientX, e.clientY);
      if (note !== null) {
        heldNoteRef.current = note;
        onNoteOn?.(note);
      }
    },
    [onNoteOn, getNoteFromPoint],
  );

  const handlePointerMove = useCallback(
    (e: PointerEvent) => {
      if (heldNoteRef.current === null) return;
      const note = getNoteFromPoint(e.clientX, e.clientY);
      if (note !== null && note !== heldNoteRef.current) {
        // Glissando: release old note, press new one
        onNoteOff?.(heldNoteRef.current);
        heldNoteRef.current = note;
        onNoteOn?.(note);
      }
    },
    [onNoteOn, onNoteOff, getNoteFromPoint],
  );

  const handlePointerUp = useCallback(() => {
    if (heldNoteRef.current !== null) {
      onNoteOff?.(heldNoteRef.current);
      heldNoteRef.current = null;
    }
  }, [onNoteOff]);

  const baseNote = keyboardBaseNote ?? startNote;

  // Generate white keys first
  const whiteKeys: {note: number; label?: string; whiteIdx: number}[] = [];
  let whiteIdx = 0;
  for (let n = startNote; n <= endNote; n++) {
    if (!BLACK_KEYS.has(n % 12)) {
      const keyLabel = SEMITONE_TO_KEY[n - baseNote]?.toUpperCase();
      whiteKeys.push({note: n, label: keyLabel, whiteIdx});
      whiteIdx++;
    }
  }
  const whiteKeyCount = whiteIdx;

  // Generate black keys centered over white key seams
  const blackKeys: {note: number; label?: string; leftExpr: string}[] = [];
  for (let n = startNote; n <= endNote; n++) {
    if (BLACK_KEYS.has(n % 12)) {
      const prevWhite = n - 1;
      const prevKey = whiteKeys.find(k => k.note === prevWhite);
      if (prevKey) {
        const wIdx = prevKey.whiteIdx;
        const whiteKeyWidthExpr = `((100% - ${(whiteKeyCount - 1) * gap}px) / ${whiteKeyCount})`;
        const leftExpr = `calc(${wIdx + 1} * ${whiteKeyWidthExpr} + ${wIdx} * ${gap}px + ${gap / 2}px - (${whiteKeyWidthExpr} * 0.7 / 2))`;
        const keyLabel = SEMITONE_TO_KEY[n - baseNote]?.toUpperCase();
        blackKeys.push({note: n, label: keyLabel, leftExpr});
      }
    }
  }

  const whiteKeyWidthExpr = `((100% - ${(whiteKeyCount - 1) * gap}px) / ${whiteKeyCount})`;

  return (
    <div
      ref={containerRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      className={styles.track}
      style={{gap: `${gap}px`}}
    >
      {/* White Keys */}
      {whiteKeys.map(key => {
        const isActive = activeSet.has(key.note);
        const oLabel = showOctaveLabels ? octaveLabel(key.note) : null;
        return (
          <div
            key={key.note}
            className={styles.whiteKey}
            data-note={key.note}
            style={{
              backgroundColor: isActive ? accentColor : whiteKeyColor,
              borderRadius: `${keyBorderRadius}px`,
            }}
          >
            <div className={styles.whiteKeyLip} />
            {/* QWERTY label */}
            {keyboardMidiEnabled && key.label && (
              <span
                className={styles.whiteKeyLabel}
                style={{
                  fontSize: `${qwertyLabelFontSize}px`,
                  color: blackKeyColor,
                }}
              >
                {key.label}
              </span>
            )}
            {/* Octave label (C0, C1, …) */}
            {!keyboardMidiEnabled && oLabel && (
              <span
                className={styles.octaveLabel}
                style={{
                  fontSize: `${octaveLabelFontSize}px`,
                  color: isActive ? 'rgba(0,0,0,0.6)' : 'rgba(0,0,0,0.35)',
                }}
              >
                {oLabel}
              </span>
            )}
          </div>
        );
      })}

      {/* Black Keys Overlay */}
      {blackKeys.map(key => {
        const isActive = activeSet.has(key.note);
        return (
          <div
            key={key.note}
            className={styles.blackKey}
            data-note={key.note}
            style={{
              left: key.leftExpr,
              width: `calc(${whiteKeyWidthExpr} * 0.7)`,
              backgroundColor: isActive ? accentColor : blackKeyColor,
              borderBottomLeftRadius: `${keyBorderRadius}px`,
              borderBottomRightRadius: `${keyBorderRadius}px`,
            }}
          >
            <div className={styles.blackKeyLip} />
            {keyboardMidiEnabled && key.label && (
              <span
                className={styles.blackKeyLabel}
                style={{
                  fontSize: `${qwertyLabelFontSize}px`,
                  color: isActive ? blackKeyColor : whiteKeyColor,
                }}
              >
                {key.label}
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}
