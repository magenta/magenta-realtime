import {postA2aMessage} from '../ipc';
import type {A2aState} from '../hooks/useA2aState';

export function CalibrationSection({state}: {state: A2aState}) {
  return (
    <fieldset disabled={!!state.settings?.inputFile}>
      <legend>Latency calibration</legend>
      <button onClick={() => postA2aMessage({type: 'applyEstimatedOffset'})}>
        Apply estimated offset
      </button>
    </fieldset>
  );
}
