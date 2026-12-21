import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from 'react';
import {onNativeEvent, sendUiPref} from '../hooks/useA2aState';
import type {MidiEvent, MidiMapping} from '../ipc';
import {
  isContinuousTarget,
  type MidiTargetContext,
  runMidiTarget,
} from './midiTargets';
import {
  detectMidiMode,
  isRelativeStep,
  isTwisterBankNotice,
} from './detectMidiMode';
import {useMidiFeedback} from './useMidiFeedback';
import {
  mappingFromEvent,
  recordMappingSnapshot,
  syncMappingSnapshot,
} from './mappingSnapshot';
import type {A2aState} from '../hooks/useA2aState';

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
  setMode: (id: string, mode: 'absolute' | 'relative') => void;
  removeMapping: (id: string) => void;
  detecting: boolean;
  detectionEvent?: MidiEvent;
}

const MidiLearnContext = createContext<MidiLearn | null>(null);
export const MidiLearnProvider = MidiLearnContext.Provider;

export function useMidiLearn(): MidiLearn | null {
  return useContext(MidiLearnContext);
}

const sameMessage = (m: MidiMapping, e: MidiEvent) =>
  m.type === e.type &&
  m.channel === e.channel &&
  m.number === e.number &&
  (m.source === undefined || m.source === e.source);

// Reassignment only replaces a mapping for this exact source. A source-less
// legacy mapping is a fallback and must not be deleted for a known device.
const sameAssignment = (m: MidiMapping, e: MidiEvent) =>
  sameMessage(m, e) && m.source === e.source;

const isTextField = (target: EventTarget | null) =>
  target instanceof HTMLInputElement ||
  target instanceof HTMLTextAreaElement ||
  target instanceof HTMLSelectElement;

/**
 * Learn mode and dispatch. The first eligible MIDI message after selecting a
 * control becomes its mapping (taken from any control that had it).
 * Ambiguous continuous CCs are buffered until their mode is chosen; otherwise
 * each message runs the control it is mapped to.
 */
export function useMidiLearnState(
  mappings: MidiMappings,
  target: MidiTargetContext,
  state: A2aState,
): MidiLearn {
  const {refresh: refreshFeedback} = useMidiFeedback(mappings, state);
  const [learning, setLearningState] = useState(false);
  const [selected, setSelected] = useState<string>();
  const [detecting, setDetecting] = useState(false);
  const [detectionEvent, setDetectionEvent] = useState<MidiEvent>();
  const sample = useRef<{id: string; events: MidiEvent[]} | null>(null);
  const decided = useRef<string | undefined>();
  const armed = useRef<string | undefined>();
  const pressedRoles = useRef(new Set<string>());
  const select = (id: string | undefined) => {
    if (id !== latest.current.selected || (id && armed.current !== id)) {
      armed.current = id;
      latest.current.selected = id;
      sample.current = null;
      decided.current = undefined;
      setDetecting(false);
      setDetectionEvent(undefined);
      setSelected(id);
    }
  };
  const setMode = (id: string, mode: 'absolute' | 'relative') => {
    const {mappings, target} = latest.current;
    const pending = sample.current?.id === id ? sample.current.events : [];
    const event = pending[pending.length - 1];
    const mapping = event
      ? mappingFromEvent(event, mode, mappings[id])
      : mappings[id] && {...mappings[id], mode};
    if (!mapping) return;
    const next: MidiMappings = {};
    for (const [otherId, other] of Object.entries(mappings)) {
      if (otherId !== id && (!event || !sameAssignment(other, event)))
        next[otherId] = other;
    }
    next[id] = mapping;
    recordMappingSnapshot(latest.current, next);
    sample.current = null;
    select(undefined);
    sendUiPref('midiMappings', next);
    const events = mode === 'relative' ? pending : event ? [event] : [];
    for (const item of events) runMidiTarget(id, item, target, mapping);
  };
  // The MIDI listener is installed once; it reads the latest values here.
  const latest = useRef({
    learning,
    selected,
    mappings,
    mappingsProp: mappings,
    pendingMappings: [] as MidiMappings[],
    target,
  });
  syncMappingSnapshot(latest.current, mappings);
  latest.current.learning = learning;
  latest.current.selected = selected;
  latest.current.target = target;

  const setLearning = (on: boolean) => {
    setLearningState(on);
    if (!on) select(undefined);
  };

  const removeMapping = useCallback((id: string) => {
    const current = latest.current.mappings;
    if (!(id in current)) return;
    const next = {...current};
    delete next[id];
    recordMappingSnapshot(latest.current, next);
    sendUiPref('midiMappings', next);
  }, []);

  useEffect(
    () =>
      onNativeEvent('midiEvent', event => {
        const {learning, selected, mappings, target} = latest.current;
        // A Twister's default bank messages must never become mappings. Its
        // system channel can be configured, so only recognize the default.
        if (isTwisterBankNotice(event)) {
          if (event.value === 127) refreshFeedback();
          return;
        }
        if (learning && selected && armed.current === selected) {
          const continuous = isContinuousTarget(selected);
          const tweak = selected === 'macroTweak' || selected === 'fineTweak';
          if (continuous && event.type !== 'cc') return;
          const pendingFirst =
            sample.current?.id === selected
              ? sample.current.events[0]
              : undefined;
          if (
            pendingFirst &&
            (!sameMessage(pendingFirst, event) ||
              pendingFirst.source !== event.source)
          )
            return;
          let mode: MidiMapping['mode'];
          let events = [event];
          if (continuous && decided.current !== selected) {
            if (tweak) {
              if (!isRelativeStep(event.value)) return;
              mode = 'relative';
            } else {
              const old = sample.current;
              const first = old?.events[0];
              if (!old || old.id !== selected || !first) {
                sample.current = {id: selected, events: []};
              }
              sample.current!.events.push(event);
              mode = detectMidiMode(sample.current!.events);
              if (!mode) {
                setDetectionEvent(event);
                setDetecting(true);
                return;
              }
              events = mode === 'relative' ? sample.current!.events : [event];
            }
            sample.current = null;
            decided.current = selected;
            setDetecting(false);
            setDetectionEvent(undefined);
          } else {
            mode = mappings[selected]?.mode;
          }
          const current = mappings[selected];
          const nextMapping = mappingFromEvent(event, mode, current);
          if (
            !current ||
            !sameMessage(current, event) ||
            current.source !== event.source ||
            current.mode !== mode
          ) {
            const next: MidiMappings = {};
            for (const [id, m] of Object.entries(mappings)) {
              if (!sameAssignment(m, event)) next[id] = m;
            }
            next[selected] = nextMapping;
            recordMappingSnapshot(latest.current, next);
            sendUiPref('midiMappings', next);
          }
          select(undefined);
          if (
            selected.startsWith('role:') &&
            event.type === 'cc' &&
            event.value > 0
          )
            pressedRoles.current.add(selected);
          for (const e of events)
            runMidiTarget(selected, e, target, nextMapping);
          return;
        }
        const entries = Object.entries(mappings);
        // A legacy source-less entry must not shadow an exact device match.
        const match =
          entries.find(
            ([, m]) => m.source === event.source && sameMessage(m, event),
          ) ??
          entries.find(
            ([, m]) => m.source === undefined && sameMessage(m, event),
          );
        if (match) {
          const [id, m] = match;
          let mapping = m;
          if (m.source === undefined && event.source !== undefined) {
            mapping = {...m, source: event.source};
            const next = {...mappings, [id]: mapping};
            recordMappingSnapshot(latest.current, next);
            sendUiPref('midiMappings', next);
          }
          if (id.startsWith('role:') && event.type === 'cc') {
            if (event.value > 0) pressedRoles.current.add(id);
            else if (pressedRoles.current.delete(id)) refreshFeedback();
          }
          runMidiTarget(id, event, target, mapping);
        }
      }),
    [refreshFeedback],
  );

  useEffect(() => {
    if (!learning) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setLearningState(false);
        select(undefined);
      } else if (
        (e.key === 'Delete' || e.key === 'Backspace') &&
        !isTextField(e.target)
      ) {
        const {selected, mappings} = latest.current;
        if (!selected) return;
        select(undefined);
        if (!(selected in mappings)) {
          sample.current = null;
          decided.current = undefined;
          setDetecting(false);
          setDetectionEvent(undefined);
          return;
        }
        const next = {...mappings};
        delete next[selected];
        recordMappingSnapshot(latest.current, next);
        decided.current = undefined;
        sample.current = null;
        setDetecting(false);
        setDetectionEvent(undefined);
        sendUiPref('midiMappings', next);
      }
    };
    // A click anywhere that isn't a learnable control deselects.
    const onPointerDown = (e: PointerEvent) => {
      if (
        !(e.target instanceof Element) ||
        !e.target.closest(`[${LEARNABLE_ATTR}]`)
      ) {
        select(undefined);
      }
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('pointerdown', onPointerDown, true);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('pointerdown', onPointerDown, true);
    };
  }, [learning]);

  return {
    learning,
    setLearning,
    selected,
    select,
    mappings,
    setMode,
    removeMapping,
    detecting,
    detectionEvent,
  };
}
