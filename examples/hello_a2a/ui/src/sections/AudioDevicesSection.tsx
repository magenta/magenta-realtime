import {postA2aMessage} from '../ipc';
import type {A2aState} from '../hooks/useA2aState';

/** Device selects live in the Display's DeviceBar; these stay for now. */
export function AudioDevicesSection({state}: {state: A2aState}) {
  return (
    <fieldset>
      <legend>Audio devices</legend>
      <button onClick={() => postA2aMessage({type: 'listDevices'})}>
        Refresh
      </button>
      <p>
        Reported latency: in {state.latency?.inLatencyMs.toFixed(1) ?? '—'} ms,
        out {state.latency?.outLatencyMs.toFixed(1) ?? '—'} ms
      </p>
      <p>Device buffer size: {state.settings?.bufferSize || '—'} frames</p>
    </fieldset>
  );
}
