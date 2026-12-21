import {beforeEach, describe, expect, it, vi} from 'vitest';
import type {MidiEvent, MidiMapping} from '../ipc';

const harness = vi.hoisted(() => ({
  slots: [] as unknown[],
  index: 0,
  listener: undefined as ((e: unknown) => void) | undefined,
  send: vi.fn(),
  run: vi.fn(),
  refresh: vi.fn(),
  windowListeners: new Map<string, (event: unknown) => void>(),
}));
vi.mock('react', () => ({
  createContext: () => ({}),
  useCallback: (fn: unknown) => fn,
  useContext: () => null,
  useRef: (initial: unknown) => {
    const i = harness.index++;
    return harness.slots[i] ?? (harness.slots[i] = {current: initial});
  },
  useState: (initial?: unknown) => {
    const i = harness.index++;
    if (!(i in harness.slots)) harness.slots[i] = initial;
    return [
      harness.slots[i],
      (v: unknown) => {
        harness.slots[i] = v;
      },
    ];
  },
  useEffect: (fn: () => unknown, deps?: unknown[]) => {
    const i = harness.index++;
    const prior = harness.slots[i] as
      | {deps?: unknown[]; cleanup?: () => void}
      | undefined;
    if (
      !prior ||
      !deps ||
      !prior.deps ||
      deps.some((d, n) => d !== prior.deps![n])
    ) {
      prior?.cleanup?.();
      const cleanup = fn();
      harness.slots[i] = {
        deps,
        cleanup: typeof cleanup === 'function' ? cleanup : undefined,
      };
    }
  },
}));
vi.mock('../hooks/useA2aState', () => ({
  onNativeEvent: (_: string, fn: (e: unknown) => void) => {
    harness.listener = fn;
    return () => {
      if (harness.listener === fn) harness.listener = undefined;
    };
  },
  sendUiPref: harness.send,
}));
vi.mock('./useMidiFeedback', () => ({
  useMidiFeedback: () => ({refresh: harness.refresh, isEcho: () => false}),
}));
vi.mock('./midiTargets', () => ({
  isContinuousTarget: (id: string) =>
    ['temperature', 'macroTweak', 'fineTweak'].includes(id),
  runMidiTarget: harness.run,
}));
import {useMidiLearnState} from './useMidiLearn';
import type {A2aState} from '../hooks/useA2aState';

const ev = (number: number, value: number): MidiEvent => ({
  type: 'cc',
  channel: 0,
  number,
  value,
  source: 42,
});
const ctx = {presetIds: new Set<string>(), paramSpecs: undefined};
const state = {params: {}, calibrationLog: []} as A2aState;
let mappings: Record<string, MidiMapping>;
const render = () => {
  harness.index = 0;
  return useMidiLearnState(mappings, ctx, state);
};
const input = (event: MidiEvent) => harness.listener!(event);

describe('one-shot MIDI learning', () => {
  beforeEach(() => {
    harness.slots = [];
    harness.windowListeners.clear();
    vi.stubGlobal('window', {
      addEventListener: (name: string, fn: (event: unknown) => void) =>
        harness.windowListeners.set(name, fn),
      removeEventListener: (name: string) =>
        harness.windowListeners.delete(name),
    });
    vi.stubGlobal('HTMLInputElement', class {});
    vi.stubGlobal('HTMLTextAreaElement', class {});
    vi.stubGlobal('HTMLSelectElement', class {});
    harness.listener = undefined;
    harness.send.mockReset();
    harness.run.mockReset();
    harness.refresh.mockReset();
    mappings = {};
    harness.send.mockImplementation((_key, value) => {
      mappings = value;
    });
  });
  it('disarms after learning and relearns only after selecting again', () => {
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('temperature');
    midi = render();
    input(ev(40, 100));
    midi = render();
    expect(mappings.temperature.number).toBe(40);
    input(ev(44, 80));
    midi = render();
    expect(mappings.temperature.number).toBe(40);
    expect(harness.send).toHaveBeenCalledTimes(1);
    midi.select('temperature');
    midi = render();
    input(ev(44, 100));
    expect(mappings.temperature.number).toBe(44);
    expect(harness.send).toHaveBeenCalledTimes(2);
  });
  it('does not let another encoder steal an unresolved relative mapping', () => {
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('temperature');
    render();
    input(ev(40, 65));
    input(ev(44, 100));
    input(ev(40, 65));
    input(ev(40, 65));
    expect(mappings.temperature).toMatchObject({number: 40, mode: 'relative'});
  });
  it('does not allow the old encoder to interrupt a pending remap', () => {
    mappings = {
      temperature: {
        type: 'cc',
        channel: 0,
        number: 40,
        source: 42,
        mode: 'relative',
      },
    };
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('temperature');
    render();
    input(ev(44, 65));
    input(ev(40, 65));
    input(ev(44, 65));
    input(ev(44, 65));
    expect(mappings.temperature).toMatchObject({number: 44, mode: 'relative'});
  });
  it('deselects when a mapping is deleted', () => {
    mappings = {
      temperature: {
        type: 'cc',
        channel: 0,
        number: 40,
        source: 42,
        mode: 'absolute',
      },
    };
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('temperature');
    midi = render();
    harness.windowListeners.get('keydown')!({key: 'Backspace', target: null});
    midi = render();
    expect(midi.selected).toBeUndefined();
    expect(mappings.temperature).toBeUndefined();
    input(ev(44, 90));
    expect(mappings.temperature).toBeUndefined();
  });
  it('preserves independent mappings for controllers sharing a channel and CC', () => {
    mappings = {
      temperature: {
        type: 'cc',
        channel: 0,
        number: 40,
        source: 42,
        mode: 'relative',
      },
    };
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('style');
    render();
    input({...ev(40, 100), source: 99});
    expect(mappings.temperature.source).toBe(42);
    expect(mappings.style.source).toBe(99);
    render();
    harness.run.mockClear();
    input({...ev(40, 110), source: 99});
    expect(harness.run.mock.calls[0][0]).toBe('style');
  });
  it('disarms after choosing a mode during detection', () => {
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('temperature');
    render();
    input(ev(40, 65));
    midi = render();
    expect(midi.detecting).toBe(true);
    midi.setMode('temperature', 'relative');
    midi = render();
    expect(midi.selected).toBeUndefined();
    expect(mappings.temperature).toMatchObject({number: 40, mode: 'relative'});
    input(ev(44, 80));
    expect(mappings.temperature.number).toBe(40);
  });
  it('learns button and accelerated fixed-relative tweak only once', () => {
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('play');
    render();
    input(ev(16, 127));
    midi = render();
    expect(mappings.play.number).toBe(16);
    midi.select('macroTweak');
    render();
    input(ev(34, 56));
    midi = render();
    expect(mappings.macroTweak).toMatchObject({number: 34, mode: 'relative'});
    input(ev(35, 90));
    expect(mappings.macroTweak.number).toBe(34);
  });
  it('does not let source-less events drive or erase a source-bound mapping', () => {
    mappings = {
      temperature: {
        type: 'cc',
        channel: 0,
        number: 40,
        source: 42,
        mode: 'relative',
      },
    };
    let midi = render();
    const noSource = {...ev(40, 100), source: undefined};
    input(noSource);
    expect(harness.run).not.toHaveBeenCalled();
    midi.setLearning(true);
    midi = render();
    midi.select('style');
    render();
    input(noSource);
    expect(mappings.temperature.source).toBe(42);
    expect(mappings.style.source).toBeUndefined();
  });
  it('detects relative mode when relearning a legacy source-less mapping', () => {
    mappings = {temperature: {type: 'cc', channel: 0, number: 40}};
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('temperature');
    render();
    input({...ev(40, 65), source: 99});
    input({...ev(40, 65), source: 99});
    input({...ev(40, 65), source: 99});
    expect(mappings.temperature).toMatchObject({
      number: 40,
      source: 99,
      mode: 'relative',
    });
  });
  it('can relearn the same encoder when an old absolute guess was wrong', () => {
    mappings = {
      temperature: {
        type: 'cc',
        channel: 0,
        number: 40,
        source: 42,
        mode: 'absolute',
      },
    };
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('temperature');
    render();
    input(ev(40, 56));
    input(ev(40, 65));
    input(ev(40, 74));
    expect(mappings.temperature).toMatchObject({number: 40, mode: 'relative'});
  });
  it('relearns a wrong relative classification as absolute', () => {
    mappings = {
      temperature: {
        type: 'cc',
        channel: 0,
        number: 40,
        source: 42,
        mode: 'relative',
      },
    };
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('temperature');
    render();
    input(ev(40, 127));
    expect(mappings.temperature.mode).toBe('absolute');
  });
  it('prefers an exact source over a legacy source-less mapping', () => {
    mappings = {
      legacy: {type: 'cc', channel: 0, number: 40},
      temperature: {
        type: 'cc',
        channel: 0,
        number: 40,
        source: 42,
        mode: 'relative',
      },
    };
    render();
    input(ev(40, 65));
    expect(harness.run.mock.calls[0][0]).toBe('temperature');
    expect(harness.send).not.toHaveBeenCalled();
  });
  it('refreshes feedback on role button release', () => {
    mappings = {'role:bass': {type: 'cc', channel: 0, number: 40, source: 42}};
    render();
    input(ev(40, 0));
    expect(harness.refresh).not.toHaveBeenCalled();
    input(ev(40, 127));
    input(ev(40, 0));
    expect(harness.refresh).toHaveBeenCalledOnce();
  });
  it('removes a preset mapping without losing a concurrently bound source', () => {
    mappings = {
      temperature: {type: 'cc', channel: 0, number: 40},
      'preset:old': {type: 'note', channel: 0, number: 7},
    };
    const midi = render();
    input(ev(40, 100));
    midi.removeMapping('preset:old');
    expect(mappings.temperature.source).toBe(42);
    expect(mappings['preset:old']).toBeUndefined();
  });
  it('reassigns only the matching source, retaining a source-less mapping', () => {
    mappings = {
      old: {type: 'cc', channel: 0, number: 40, source: 42},
      legacy: {type: 'cc', channel: 0, number: 40},
    };
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('play');
    render();
    input(ev(40, 100));
    expect(mappings.old).toBeUndefined();
    expect(mappings.legacy).toBeDefined();
    expect(mappings.play.source).toBe(42);
  });
  it('continues receiving from a controller with feedback disabled', () => {
    mappings = {
      temperature: {
        type: 'cc',
        channel: 0,
        number: 40,
        source: 42,
        mode: 'absolute',
      },
    };
    harness.index = 0;
    useMidiLearnState(mappings, ctx, {
      ...state,
      uiPrefs: {midiFeedbackDisabled: {'42': true}},
    });
    input(ev(40, 100));
    expect(harness.run).toHaveBeenCalledOnce();
  });
  it('refreshes after releasing a role button used to learn the mapping', () => {
    let midi = render();
    midi.setLearning(true);
    midi = render();
    midi.select('role:bass');
    render();
    input(ev(40, 127));
    render();
    input(ev(40, 0));
    expect(harness.refresh).toHaveBeenCalledOnce();
  });
});
