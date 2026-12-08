import {createContext, useContext, useEffect, useRef, useState} from 'react';
import {onNativeEvent, sendUiPref} from '../hooks/useA2aState';
import type {MidiEvent, MidiMapping} from '../ipc';
import {type MidiTargetContext, runMidiTarget} from './midiTargets';

/** Marks a learnable control's wrapper in learn mode (see MidiLearnable). */
export const LEARNABLE_ATTR = 'data-midi-learnable';

export type MidiMappings = Record<string, MidiMapping>;

export interface MidiLearn {
  learning: boolean;
  setLearning: (on: boolean) => void;
  /** The control waiting for a MIDI message. */
  selected: string | undefined;
  select: (id: string) => void;
  mappings: MidiMappings;
}

const MidiLearnContext = createContext<MidiLearn | null>(null);
export const MidiLearnProvider = MidiLearnContext.Provider;

export function useMidiLearn(): MidiLearn | null {
  return useContext(MidiLearnContext);
}

const sameMessage = (m: MidiMapping, e: MidiEvent) =>
  m.type === e.type && m.channel === e.channel && m.number === e.number;

const isTextField = (target: EventTarget | null) =>
  target instanceof HTMLInputElement ||
  target instanceof HTMLTextAreaElement ||
  target instanceof HTMLSelectElement;

/**
 * Learn mode and dispatch. While a control is selected in learn mode, each
 * MIDI message becomes its mapping (taken from any control that had it) and
 * runs it, so the control responds right away; otherwise each message runs
 * the control it's mapped to.
 */
export function useMidiLearnState(
  mappings: MidiMappings,
  target: MidiTargetContext,
): MidiLearn {
  const [learning, setLearningState] = useState(false);
  const [selected, setSelected] = useState<string>();
  // The MIDI listener is installed once; it reads the latest values here.
  const latest = useRef({learning, selected, mappings, target});
  latest.current = {learning, selected, mappings, target};

  const setLearning = (on: boolean) => {
    setLearningState(on);
    if (!on) setSelected(undefined);
  };

  useEffect(
    () =>
      onNativeEvent('midiEvent', event => {
        const {learning, selected, mappings, target} = latest.current;
        if (learning && selected) {
          const current = mappings[selected];
          if (!current || !sameMessage(current, event)) {
            const next: MidiMappings = {};
            for (const [id, m] of Object.entries(mappings)) {
              if (!sameMessage(m, event)) next[id] = m;
            }
            next[selected] = {
              type: event.type,
              channel: event.channel,
              number: event.number,
            };
            sendUiPref('midiMappings', next);
          }
          runMidiTarget(selected, event, target);
          return;
        }
        for (const [id, m] of Object.entries(mappings)) {
          if (sameMessage(m, event)) {
            runMidiTarget(id, event, target);
            return;
          }
        }
      }),
    [],
  );

  useEffect(() => {
    if (!learning) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setLearningState(false);
        setSelected(undefined);
      } else if (
        (e.key === 'Delete' || e.key === 'Backspace') &&
        !isTextField(e.target)
      ) {
        const {selected, mappings} = latest.current;
        if (!selected || !(selected in mappings)) return;
        const next = {...mappings};
        delete next[selected];
        sendUiPref('midiMappings', next);
      }
    };
    // A click anywhere that isn't a learnable control deselects.
    const onPointerDown = (e: PointerEvent) => {
      if (
        !(e.target instanceof Element) ||
        !e.target.closest(`[${LEARNABLE_ATTR}]`)
      ) {
        setSelected(undefined);
      }
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('pointerdown', onPointerDown, true);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('pointerdown', onPointerDown, true);
    };
  }, [learning]);

  return {learning, setLearning, selected, select: setSelected, mappings};
}
