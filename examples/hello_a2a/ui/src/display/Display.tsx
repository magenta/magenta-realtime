import {A2aParamIndex} from '../ipc';
import type {A2aState} from '../hooks/useA2aState';
import {useFalseStereo} from '../hooks/useFalseStereo';
import {DeviceBar} from './DeviceBar';
import styles from './Display.module.css';
import {PlaceholderMode} from './PlaceholderMode';
import {useDisplayTimeline} from './timeline';
import {WaveformMode} from './WaveformMode';

export const DISPLAY_MODES = ['Waveform', 'Mode 2', 'Mode 3'] as const;
export type DisplayMode = (typeof DISPLAY_MODES)[number];

/**
 * The app's central readout. Owns what all modes share (background, glass
 * sheen, device bar, the frame timeline every visualizer reads, and input
 * analysis such as false-stereo detection); each mode owns its own content
 * and styles. Only the shown mode is mounted; the shared parts keep running
 * regardless, so switching back loses nothing.
 */
export function Display({state, mode}: {state: A2aState; mode: DisplayMode}) {
  const display = useDisplayTimeline();
  // Device inputs only; skipped when an input file is playing.
  const monoSuggestion = useFalseStereo(
    state.params[A2aParamIndex.InputChannelMode] ?? 0,
    !state.settings?.inputFile,
  );
  return (
    <div className={styles.display}>
      {mode === 'Waveform' ? (
        <WaveformMode
          state={state}
          display={display}
          monoSuggestion={monoSuggestion}
        />
      ) : (
        <PlaceholderMode name={mode} />
      )}
      <DeviceBar state={state} />
    </div>
  );
}
