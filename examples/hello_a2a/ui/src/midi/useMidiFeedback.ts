import {useCallback, useEffect, useRef, useState} from 'react';
import type {A2aState} from '../hooks/useA2aState';
import {onNativeEvent} from '../hooks/useA2aState';
import {
  A2aParamIndex as P,
  postA2aMessage,
  type MidiEvent,
  type MidiMapping,
} from '../ipc';
import type {MidiMappings} from './useMidiLearn';

const KNOBS: Record<string, P> = {
  temperature: P.Temperature,
  topk: P.TopK,
  coherence: P.DadAlpha,
  style: P.CfgMusicCoCa,
  input: P.CfgAudio,
  role: P.CfgRole,
  inputGain: P.InputGainDb,
  outputGain: P.OutputGainDb,
};
const clamp = (x: number) => Math.max(0, Math.min(127, Math.round(x)));
// Inverse of ccToBipolar, preserving the exact centre.
const bipolarCC = (x: number) => clamp(64 + x * (x <= 0 ? 64 : 63));

/** Read the same value and direction as the displayed control. */
export function feedbackValue(id: string, state: A2aState): number | undefined {
  const p = state.params;
  if (id === 'macroTweak' || id === 'fineTweak') {
    const value = p[id === 'macroTweak' ? P.StyleVariant : P.StyleSubVariant];
    if (value === undefined || !Number.isFinite(value)) return;
    const wrapped = ((Math.round(value) % 1024) + 1024) % 1024;
    const signed = wrapped >= 512 ? wrapped - 1024 : wrapped;
    return bipolarCC(signed < 0 ? signed / 512 : signed / 511);
  }
  if (id === 'mirror') {
    if (state.mirrorGuided === undefined) return;
    if (state.mirrorGuided) {
      const a = p[P.CoarseStyle],
        b = p[P.FineStyle];
      if (a === undefined || b === undefined) return;
      return bipolarCC((a + b) / 2);
    }
    const v = p[P.LiveInputStyle];
    return v === undefined ? undefined : bipolarCC(v * 2 - 1);
  }
  if (id === 'coarseStyle' || id === 'fineStyle') {
    const v = p[id === 'coarseStyle' ? P.CoarseStyle : P.FineStyle];
    return v === undefined ? undefined : bipolarCC(-v);
  }
  const index = KNOBS[id];
  if (index === undefined) return;
  const spec = state.paramSpecs?.[index],
    value = p[index];
  if (!spec || value === undefined || spec.max <= spec.min) return;
  return clamp(((value - spec.min) * 127) / (spec.max - spec.min));
}

/** Feedback follows the application position for both absolute and relative input. */
export function feedbackMessage(
  id: string,
  mapping: MidiMapping,
  state: A2aState,
) {
  if (
    mapping.type !== 'cc' ||
    mapping.source === undefined ||
    mapping.source === 0
  )
    return;
  const value = feedbackValue(id, state);
  if (value === undefined || !Number.isFinite(value)) return;
  // Avoid the most common relative tick values in ring feedback. Accelerated
  // ticks can still overlap feedback, so echo filtering remains imperfect.
  const output =
    mapping.mode === 'relative' && value >= 61 && value <= 67 && value !== 64
      ? value <= 61
        ? 60
        : value <= 65
          ? 64
          : 68
      : value;
  return {
    type: 'midiFeedback' as const,
    source: mapping.source,
    channel: mapping.channel,
    number: mapping.number,
    value: output,
  };
}

/** One role may control several indicator addresses on the same device. */
export function feedbackMessages(
  id: string,
  mapping: MidiMapping,
  state: A2aState,
) {
  const role = id.startsWith('role:') ? id.slice(5) : undefined;
  if (role && ['auto', 'drums', 'bass', 'other'].includes(role)) {
    if (
      !Array.isArray(state.roles) ||
      mapping.type !== 'cc' ||
      mapping.source === undefined ||
      mapping.source === 0
    )
      return [];
    const active =
      role === 'auto' ? state.roles.length === 0 : state.roles.includes(role);
    const routes = mapping.feedbackRoutes ?? [
      {channel: mapping.channel, number: mapping.number, on: 127, off: 0},
    ];
    if (!Array.isArray(routes)) return [];
    return routes
      .filter(
        r =>
          r !== null &&
          typeof r === 'object' &&
          [r.channel, r.number, r.on, r.off].every(Number.isInteger) &&
          r.channel >= 0 &&
          r.channel <= 15 &&
          [r.number, r.on, r.off].every(n => n >= 0 && n <= 127),
      )
      .map(r => ({
        type: 'midiFeedback' as const,
        source: mapping.source!,
        channel: r.channel,
        number: r.number,
        value: active ? r.on : r.off,
      }));
  }
  const message = feedbackMessage(id, mapping, state);
  return message ? [message] : [];
}

type EchoEntry = {value: number; time: number};

/** Limit the time in which a matching input can be treated as feedback echo. */
export function isRecentFeedbackEcho(
  entries: EchoEntry[],
  value: number,
  now: number,
) {
  const index = entries.findIndex(
    entry =>
      entry.value === value && now - entry.time >= 0 && now - entry.time < 25,
  );
  if (index < 0) return false;
  entries.splice(index, 1);
  return true;
}

export function useMidiFeedback(mappings: MidiMappings, state: A2aState) {
  const sent = useRef(new Map<string, number>());
  const history = useRef(new Map<string, EchoEntry[]>());
  const previousMappings = useRef('');
  const [generation, setGeneration] = useState(0);
  const refresh = useCallback(() => {
    sent.current.clear();
    setGeneration(n => n + 1);
  }, []);
  useEffect(() => onNativeEvent('midiSetupChanged', refresh), [refresh]);
  useEffect(() => {
    const signature = JSON.stringify(mappings);
    if (signature !== previousMappings.current) {
      sent.current.clear();
      previousMappings.current = signature;
    }
    for (const [id, mapping] of Object.entries(mappings)) {
      for (const message of feedbackMessages(id, mapping, state)) {
        const key = `${message.source}:${message.channel}:${message.number}`;
        if (sent.current.get(key) === message.value) continue;
        sent.current.set(key, message.value);
        const now = performance.now();
        const recent = (history.current.get(key) ?? []).filter(
          entry => now - entry.time < 25,
        );
        recent.push({
          value: message.value,
          time: now,
        });
        history.current.set(key, recent.slice(-32));
        postA2aMessage(message);
      }
    }
  }, [mappings, state, generation]);
  const isEcho = useCallback((event: MidiEvent) => {
    if (event.type !== 'cc' || event.source === undefined) return false;
    const entries =
      history.current.get(`${event.source}:${event.channel}:${event.number}`) ??
      [];
    return isRecentFeedbackEcho(entries, event.value, performance.now());
  }, []);
  return {refresh, isEcho};
}
