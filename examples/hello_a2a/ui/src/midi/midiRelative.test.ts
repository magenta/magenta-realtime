import {beforeEach, describe, expect, it, vi} from 'vitest';
import type {MidiEvent, MidiMapping} from '../ipc';
import {detectMidiMode, isTwisterBankNotice} from './detectMidiMode';

vi.mock('../hooks/useA2aState', () => ({sendParam: vi.fn()}));
vi.mock('../ipc', async importOriginal => ({
  ...(await importOriginal<typeof import('../ipc')>()),
  postA2aMessage: vi.fn(),
}));
import {sendParam} from '../hooks/useA2aState';
import {A2aParamIndex, postA2aMessage} from '../ipc';
import {runMidiTarget} from './midiTargets';

const event = (value: number): MidiEvent => ({
  type: 'cc',
  channel: 0,
  number: 16,
  value,
  source: 42,
});
const relative: MidiMapping = {
  type: 'cc',
  channel: 0,
  number: 16,
  mode: 'relative',
};
const context = {presetIds: new Set<string>(), paramSpecs: undefined};

describe('relative MIDI', () => {
  beforeEach(() => vi.clearAllMocks());
  it('detects relative only after three samples and chooses absolute for an outside value', () => {
    expect(detectMidiMode([event(65), event(63)])).toBeUndefined();
    expect(detectMidiMode([event(65), event(63), event(65)])).toBe('relative');
    expect(detectMidiMode([event(65), event(12)])).toBe('absolute');
    expect(detectMidiMode([event(62), event(66), event(65)])).toBe('relative');
    expect(detectMidiMode([event(56), event(60), event(74)])).toBe('relative');
    expect(detectMidiMode([event(46)])).toBe('absolute');
  });
  it('sends relative steps independently including accelerated values', () => {
    for (const value of [65, 65, 63, 66, 60])
      runMidiTarget('macroTweak', event(value), context, relative);
    expect(vi.mocked(postA2aMessage).mock.calls.map(([m]) => m)).toEqual([
      {type: 'midiRelative', id: 'macroTweak', delta: 1},
      {type: 'midiRelative', id: 'macroTweak', delta: 1},
      {type: 'midiRelative', id: 'macroTweak', delta: -1},
      {type: 'midiRelative', id: 'macroTweak', delta: 2},
      {type: 'midiRelative', id: 'macroTweak', delta: -4},
    ]);
  });
  it('keeps old mappings absolute and steps other relative knobs', () => {
    const ctx = {
      presetIds: new Set<string>(),
      paramSpecs: {
        [A2aParamIndex.Temperature]: {min: 0, max: 3, step: 0.01, default: 1},
      },
    };
    runMidiTarget('temperature', event(127), ctx);
    expect(sendParam).toHaveBeenCalledWith(A2aParamIndex.Temperature, 3);
    runMidiTarget('temperature', event(63), ctx, relative);
    expect(postA2aMessage).toHaveBeenCalledWith({
      type: 'midiRelative',
      id: 'temperature',
      delta: -1,
    });
  });
  it('maps each tweak reset to its own parameter and ignores release', () => {
    runMidiTarget('macroTweakReset', event(127), context);
    runMidiTarget('fineTweakReset', event(127), context);
    runMidiTarget('macroTweakReset', event(0), context);
    expect(vi.mocked(sendParam).mock.calls).toEqual([
      [A2aParamIndex.StyleVariant, 0],
      [A2aParamIndex.StyleSubVariant, 0],
    ]);
  });
  it('does not mistake another controller for Twister bank messages', () => {
    const notice = {
      ...event(127),
      channel: 3,
      number: 2,
      sourceName: 'Midi Fighter Twister',
    };
    expect(isTwisterBankNotice(notice)).toBe(true);
    expect(isTwisterBankNotice({...notice, value: 0})).toBe(true);
    expect(
      isTwisterBankNotice({...notice, sourceName: 'Other controller'}),
    ).toBe(false);
    expect(isTwisterBankNotice({...notice, channel: 0})).toBe(false);
  });
});
