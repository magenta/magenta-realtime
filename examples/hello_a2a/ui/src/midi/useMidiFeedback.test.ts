import {describe, expect, it} from 'vitest';
import type {A2aState} from '../hooks/useA2aState';
import {A2aParamIndex as P} from '../ipc';
import {
  feedbackMessage,
  feedbackMessages,
  feedbackValue,
  isRecentFeedbackEcho,
} from './useMidiFeedback';

const state = (
  params: A2aState['params'],
  extra: Partial<A2aState> = {},
): A2aState => ({params, calibrationLog: [], ...extra});

describe('MIDI feedback values', () => {
  it('scales and clamps parameter ranges', () => {
    const spec = {min: -60, max: 12, step: 0.1, default: 0};
    const make = (v: number) =>
      state({[P.InputGainDb]: v}, {paramSpecs: {[P.InputGainDb]: spec}});
    expect(feedbackValue('inputGain', make(-60))).toBe(0);
    expect(feedbackValue('inputGain', make(-24))).toBe(64);
    expect(feedbackValue('inputGain', make(12))).toBe(127);
    expect(feedbackValue('inputGain', make(20))).toBe(127);
  });
  it('preserves the bipolar centre and reversed style direction', () => {
    expect(feedbackValue('coarseStyle', state({[P.CoarseStyle]: -1}))).toBe(
      127,
    );
    expect(feedbackValue('coarseStyle', state({[P.CoarseStyle]: 0}))).toBe(64);
    expect(feedbackValue('fineStyle', state({[P.FineStyle]: 1}))).toBe(0);
  });
  it('maps signed Macro and Fine tweak positions around the centre', () => {
    expect(feedbackValue('macroTweak', state({[P.StyleVariant]: 0}))).toBe(64);
    expect(feedbackValue('macroTweak', state({[P.StyleVariant]: 512}))).toBe(0);
    expect(feedbackValue('macroTweak', state({[P.StyleVariant]: 511}))).toBe(
      127,
    );
    expect(feedbackValue('fineTweak', state({[P.StyleSubVariant]: 768}))).toBe(
      32,
    );
    expect(feedbackValue('fineTweak', state({[P.StyleSubVariant]: 256}))).toBe(
      96,
    );
    expect(feedbackValue('fineTweak', state({}))).toBeUndefined();
  });
  it('uses the displayed mirror value in both modes', () => {
    expect(
      feedbackValue(
        'mirror',
        state({[P.LiveInputStyle]: 0.5}, {mirrorGuided: false}),
      ),
    ).toBe(64);
    expect(
      feedbackValue(
        'mirror',
        state({[P.CoarseStyle]: -1, [P.FineStyle]: 1}, {mirrorGuided: true}),
      ),
    ).toBe(64);
    expect(
      feedbackValue(
        'mirror',
        state({[P.CoarseStyle]: -1}, {mirrorGuided: true}),
      ),
    ).toBeUndefined();
  });
  it('reports role and Auto state to all configured indicators', () => {
    const mapping = {
      type: 'cc' as const,
      source: 123,
      channel: 1,
      number: 20,
      feedbackRoutes: [
        {channel: 2, number: 20, on: 47, off: 24},
        {channel: 2, number: 36, on: 47, off: 24},
      ],
    };
    expect(
      feedbackMessages('role:auto', mapping, state({}, {roles: []})).map(
        m => m.value,
      ),
    ).toEqual([47, 47]);
    expect(
      feedbackMessages('role:auto', mapping, state({}, {roles: ['bass']})).map(
        m => m.value,
      ),
    ).toEqual([24, 24]);
    expect(
      feedbackMessages('role:bass', mapping, state({}, {roles: ['bass']})).map(
        m => [m.number, m.value],
      ),
    ).toEqual([
      [20, 47],
      [36, 47],
    ]);
    expect(
      feedbackMessages('role:drums', mapping, state({}, {roles: ['bass']})).map(
        m => m.value,
      ),
    ).toEqual([24, 24]);
    expect(feedbackMessages('role:auto', mapping, state({}))).toEqual([]);
    expect(
      feedbackMessages(
        'role:auto',
        {...mapping, source: undefined},
        state({}, {roles: []}),
      ),
    ).toEqual([]);
  });
  it('ignores malformed feedback routes safely', () => {
    const base = {type: 'cc' as const, source: 123, channel: 1, number: 20};
    const invalid = {...base, feedbackRoutes: {} as never};
    expect(
      feedbackMessages('role:auto', invalid, state({}, {roles: []})),
    ).toEqual([]);
    const mixed = {
      ...base,
      feedbackRoutes: [
        null,
        {channel: 2, number: 36, on: 47, off: 24},
      ] as never,
    };
    expect(
      feedbackMessages('role:auto', mixed, state({}, {roles: []})),
    ).toHaveLength(1);
  });
  it('does not send for buttons or unknown values', () => {
    expect(feedbackValue('play', state({}))).toBeUndefined();
    expect(feedbackValue('temperature', state({}))).toBeUndefined();
  });
  it('sends application position for relative CCs to the learned source', () => {
    const s = state({[P.LiveInputStyle]: 0.5}, {mirrorGuided: false});
    const mapping = {
      type: 'cc' as const,
      source: 123,
      channel: 0,
      number: 32,
      mode: 'relative' as const,
    };
    expect(feedbackMessage('mirror', mapping, s)).toEqual({
      type: 'midiFeedback',
      source: 123,
      channel: 0,
      number: 32,
      value: 64,
    });
    expect(
      feedbackMessage('mirror', {...mapping, source: undefined}, s),
    ).toBeUndefined();
    expect(
      feedbackMessage('mirror', {...mapping, type: 'note'}, s),
    ).toBeUndefined();
  });
  it('keeps relative feedback away from common encoder step messages', () => {
    const spec = {min: 0, max: 127, step: 1, default: 64};
    const mapping = {
      type: 'cc' as const,
      source: 123,
      channel: 0,
      number: 39,
      mode: 'relative' as const,
    };
    for (let value = 0; value <= 127; value++) {
      const s = state(
        {[P.Temperature]: value},
        {paramSpecs: {[P.Temperature]: spec}},
      );
      const feedback = feedbackMessage('temperature', mapping, s)!;
      expect([61, 62, 63, 65, 66, 67]).not.toContain(feedback.value);
      expect(Math.abs(feedback.value - value)).toBeLessThanOrEqual(2);
    }
  });
});

it('suppresses one recent echo only once, without suppressing later turns', () => {
  const entries = [
    {value: 68, time: 100},
    {value: 70, time: 100},
  ];
  expect(isRecentFeedbackEcho(entries, 68, 110)).toBe(true);
  expect(isRecentFeedbackEcho(entries, 68, 111)).toBe(false);
  expect(isRecentFeedbackEcho(entries, 70, 125)).toBe(false);
});
