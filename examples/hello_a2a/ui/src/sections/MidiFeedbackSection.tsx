import type {A2aState} from '../hooks/useA2aState';
import {sendUiPref} from '../hooks/useA2aState';
import styles from './MidiFeedbackSection.module.css';

export function MidiFeedbackSection({state}: {state: A2aState}) {
  const disabled = state.uiPrefs?.midiFeedbackDisabled ?? {};
  const sources = state.midiSources ?? [];
  return (
    <fieldset className={styles.section}>
      <legend>MIDI feedback</legend>
      <p>Send control values to connected MIDI devices.</p>
      {sources.length === 0 && (
        <p>No compatible MIDI feedback devices connected.</p>
      )}
      {sources.map(source => (
        <label key={source.id} className={styles.device}>
          <input
            type="checkbox"
            checked={disabled[String(source.id)] !== true}
            onChange={event => {
              const next = {...disabled};
              if (event.target.checked) delete next[String(source.id)];
              else next[String(source.id)] = true;
              sendUiPref('midiFeedbackDisabled', next);
            }}
          />
          {source.name}
        </label>
      ))}
      <p>
        If a device echoes MIDI and controls move unexpectedly, turn off its
        feedback or disable MIDI Thru on the device.
      </p>
    </fieldset>
  );
}
