import {useCallback, useEffect, useRef, useState} from 'react';
import type {A2aState} from '../hooks/useA2aState';
import {onNativeEvent} from '../hooks/useA2aState';
import {A2aParamIndex as P, postA2aMessage, type MidiMapping} from '../ipc';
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
  return {
    type: 'midiFeedback' as const,
    source: mapping.source,
    channel: mapping.channel,
    number: mapping.number,
    value,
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
      mapping.source === undefined ||
      mapping.source === 0 ||
      (mapping.type !== 'cc' && !mapping.feedbackRoutes)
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

export function useMidiFeedback(mappings: MidiMappings, state: A2aState) {
  const sent = useRef(new Map<string, number>());
  const requests = useRef(new Map<string, number>());
  const nextRequest = useRef(0);
  const retries = useRef(new Map<string, {value: number; count: number}>());
  const previousMappings = useRef('');
  const [generation, setGeneration] = useState(0);
  const refresh = useCallback(() => {
    sent.current.clear();
    requests.current.clear();
    retries.current.clear();
    setGeneration(n => n + 1);
  }, []);
  useEffect(() => onNativeEvent('midiSetupChanged', refresh), [refresh]);
  useEffect(() => {
    const timers = new Set<ReturnType<typeof setTimeout>>();
    const unsubscribe = onNativeEvent('midiFeedbackFailed', message => {
      const key = `${message.source}:${message.channel}:${message.number}`;
      if (requests.current.get(key) !== message.requestId) return;
      const retry = retries.current.get(key);
      const count = retry?.value === message.value ? retry.count : 0;
      retries.current.set(key, {value: message.value, count: count + 1});
      const timer = setTimeout(
        () => {
          timers.delete(timer);
          if (requests.current.get(key) !== message.requestId) return;
          sent.current.delete(key);
          setGeneration(n => n + 1);
        },
        count < 3 ? 100 * (count + 1) : 30000,
      );
      timers.add(timer);
    });
    return () => {
      unsubscribe();
      timers.forEach(clearTimeout);
    };
  }, []);
  useEffect(() => {
    const disabled = state.uiPrefs?.midiFeedbackDisabled ?? {};
    const signature = JSON.stringify([mappings, disabled]);
    if (signature !== previousMappings.current) {
      sent.current.clear();
      requests.current.clear();
      retries.current.clear();
      previousMappings.current = signature;
    }
    const outputs = new Map<
      string,
      NonNullable<ReturnType<typeof feedbackMessage>>
    >();
    for (const [id, mapping] of Object.entries(mappings)) {
      for (const message of feedbackMessages(id, mapping, state)) {
        if (disabled[String(message.source)] === true) continue;
        const key = `${message.source}:${message.channel}:${message.number}`;
        outputs.set(key, message);
      }
    }
    for (const [key, message] of outputs) {
      if (sent.current.get(key) === message.value) continue;
      if (retries.current.get(key)?.value !== message.value)
        retries.current.delete(key);
      sent.current.set(key, message.value);
      const requestId = ++nextRequest.current;
      requests.current.set(key, requestId);
      postA2aMessage({...message, requestId});
    }
  }, [mappings, state, generation]);
  return {refresh};
}
