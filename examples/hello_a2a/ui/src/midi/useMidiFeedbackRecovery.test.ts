import {beforeEach, describe, expect, it, vi} from 'vitest';
import type {A2aState} from '../hooks/useA2aState';
import {A2aParamIndex as P} from '../ipc';

const harness = vi.hoisted(() => ({
  slots: [] as unknown[],
  index: 0,
  listeners: new Map<string, (event: never) => void>(),
  send: vi.fn(),
}));
vi.mock('react', async importOriginal => ({
  ...(await importOriginal<typeof import('react')>()),
  useRef: (initial: unknown) => {
    const i = harness.index++;
    return harness.slots[i] ?? (harness.slots[i] = {current: initial});
  },
  useState: (initial: unknown) => {
    const i = harness.index++;
    if (!(i in harness.slots)) harness.slots[i] = initial;
    return [
      harness.slots[i],
      (next: unknown) => {
        harness.slots[i] =
          typeof next === 'function' ? next(harness.slots[i]) : next;
      },
    ];
  },
  useCallback: (fn: unknown) => {
    harness.index++;
    return fn;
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
  onNativeEvent: (name: string, fn: (event: never) => void) => {
    harness.listeners.set(name, fn);
    return () => harness.listeners.delete(name);
  },
}));
vi.mock('../ipc', async importOriginal => {
  const actual = await importOriginal<typeof import('../ipc')>();
  return {...actual, postA2aMessage: harness.send};
});
import {useMidiFeedback} from './useMidiFeedback';

const mappings = {
  temperature: {
    type: 'cc' as const,
    channel: 0,
    number: 40,
    source: 42,
    mode: 'absolute' as const,
  },
};
const render = (value: number, disabled: Record<string, boolean> = {}) => {
  harness.index = 0;
  return useMidiFeedback(mappings, {
    params: {[P.Temperature]: value},
    calibrationLog: [],
    uiPrefs: {midiFeedbackDisabled: disabled},
    paramSpecs: {[P.Temperature]: {min: 0, max: 127, step: 1, default: 0}},
  } as A2aState);
};

describe('feedback recovery', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    harness.slots = [];
    harness.listeners.clear();
    harness.send.mockReset();
  });
  it('disables feedback only for the selected source and refreshes on re-enable', () => {
    render(10);
    expect(harness.send).toHaveBeenCalledTimes(1);
    render(11, {'42': true});
    expect(harness.send).toHaveBeenCalledTimes(1);
    render(11, {'43': true});
    expect(harness.send).toHaveBeenCalledTimes(2);
    expect(harness.send).toHaveBeenLastCalledWith(
      expect.objectContaining({source: 42, value: 11}),
    );
  });
  it('retries failures with a bounded delay, then keeps retrying slowly', () => {
    render(10);
    const failure = {source: 42, channel: 0, number: 40, value: 10};
    for (let i = 0; i < 3; i++) {
      const requestId = harness.send.mock.lastCall![0].requestId;
      harness.listeners.get('midiFeedbackFailed')!({
        ...failure,
        requestId,
      } as never);
      vi.advanceTimersByTime(500);
      render(10);
    }
    expect(harness.send).toHaveBeenCalledTimes(4);
    const requestId = harness.send.mock.lastCall![0].requestId;
    harness.listeners.get('midiFeedbackFailed')!({
      ...failure,
      requestId,
    } as never);
    vi.advanceTimersByTime(500);
    render(10);
    expect(harness.send).toHaveBeenCalledTimes(4);
    vi.advanceTimersByTime(30000);
    render(10);
    expect(harness.send).toHaveBeenCalledTimes(5);
  });
  it('does not retry stale failures after feedback is disabled', () => {
    render(10);
    const requestId = harness.send.mock.lastCall![0].requestId;
    harness.listeners.get('midiFeedbackFailed')!({
      source: 42,
      channel: 0,
      number: 40,
      value: 10,
      requestId,
    } as never);
    render(10, {'42': true});
    vi.advanceTimersByTime(1000);
    render(10, {'42': true});
    expect(harness.send).toHaveBeenCalledTimes(1);
  });
  it('sends one stable value when indicator routes overlap', () => {
    const shared = {
      type: 'cc' as const,
      channel: 0,
      number: 10,
      source: 42,
      feedbackRoutes: [{channel: 1, number: 20, on: 127, off: 0}],
    };
    const roles = {'role:bass': shared, 'role:auto': shared};
    const show = () => {
      harness.index = 0;
      useMidiFeedback(roles, {params: {}, calibrationLog: [], roles: []});
    };
    show();
    show();
    expect(harness.send).toHaveBeenCalledTimes(1);
    expect(harness.send).toHaveBeenCalledWith(
      expect.objectContaining({value: 127}),
    );
  });
});
