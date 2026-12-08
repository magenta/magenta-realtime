import {Close, SaveOutlined} from '@mui/icons-material';
import CircularProgress from '@mui/material/CircularProgress';
import Tooltip from '@mui/material/Tooltip';
import {A2aButton} from '../components/A2aButton';
import {ErrorAnchor} from '../components/ErrorAnchor';
import type {A2aState} from '../hooks/useA2aState';
import type {Presets} from '../hooks/usePresets';
import {type CurrentPrompt, postA2aMessage} from '../ipc';
import styles from './CurrentPromptSection.module.css';

function describe(prompt: CurrentPrompt | null | undefined) {
  switch (prompt?.kind) {
    case 'preset':
    case 'unsaved':
      return {status: 'Preset', name: prompt.name};
    case 'text':
      return {status: 'Text', name: prompt.name};
    case 'audio':
      return {status: 'Audio', name: prompt.filename ?? prompt.name};
    default:
      return {status: 'None', name: undefined};
  }
}

/** What's playing now, read-only, with Save when it can be saved. */
export function CurrentPromptSection({
  state,
  presets,
}: {
  state: A2aState;
  presets: Presets;
}) {
  const {status, name} = describe(state.currentPrompt);
  return (
    <section className={styles.readout}>
      <div className={styles.text}>
        <span className={`caption ${styles.status}`}>
          Current prompt · {status}
        </span>
        <span
          // A new key per prompt remounts the span, restarting the flash.
          key={`${status}:${name}`}
          className={`${styles.name} ${name ? '' : styles.auto}`}
        >
          {name ?? 'Style chosen based on input…'}
        </span>
      </div>
      {state.encoderStatus === 1 && (
        <CircularProgress
          size={16}
          color="inherit"
          className={styles.spinner}
        />
      )}
      <div className={styles.actions}>
        {presets.saveable && (
          <ErrorAnchor kind="preset">
            <span className={styles.anchor}>
              <Tooltip title="Save preset" placement="bottom" arrow>
                <span className={styles.anchor}>
                  <A2aButton
                    icon={<SaveOutlined />}
                    aria-label="Save preset"
                    onClick={presets.save}
                  />
                </span>
              </Tooltip>
            </span>
          </ErrorAnchor>
        )}
        {name && (
          <Tooltip title="Clear prompt" placement="bottom" arrow>
            <A2aButton
              icon={<Close />}
              aria-label="Clear prompt"
              onClick={() => postA2aMessage({type: 'clearPrompt'})}
            />
          </Tooltip>
        )}
      </div>
    </section>
  );
}
