import {Add, InfoOutlined, Remove, RestartAlt} from '@mui/icons-material';
import Tooltip from '@mui/material/Tooltip';
import {Fragment} from 'react';
import {A2aParamIndex} from '../ipc';
import {type A2aState, sendParam} from '../hooks/useA2aState';
import styles from './StyleTweaksSection.module.css';
import {MidiLearnable} from '../midi/MidiLearnable';

const WHEELS = [
  {label: 'Macro', index: A2aParamIndex.StyleVariant, midiId: 'macroTweak'},
  {label: 'Fine', index: A2aParamIndex.StyleSubVariant, midiId: 'fineTweak'},
] as const;

/** Native offsets the style tokens by each variant modulo this, so variants
 * form a ring: 1023 is the same offset as −1. */
const VARIANTS = 1024;

/** Native's 0…1023, shown as −512…511 so a step back from 0 reads as −1. */
function toSigned(value: number) {
  const v = ((Math.round(value) % VARIANTS) + VARIANTS) % VARIANTS;
  return v >= VARIANTS / 2 ? v - VARIANTS : v;
}

function toNative(signed: number) {
  return ((signed % VARIANTS) + VARIANTS) % VARIANTS;
}

/** The first two style variants. The third auto-increments on its own. */
export function StyleTweaksSection({state}: {state: A2aState}) {
  return (
    <section className={`panel panelOutset ${styles.section}`}>
      <span className={`caption ${styles.title}`}>
        Style tweaks
        <Tooltip
          title='Allows you to explore "adjacent" prompts in a fine-grained way.'
          arrow
          placement="top"
        >
          <span className={styles.info}>
            <InfoOutlined fontSize="inherit" />
          </span>
        </Tooltip>
      </span>
      <div className={styles.wheels}>
        {WHEELS.map(({label, index, midiId}) => {
          const value = toSigned(state.params[index] ?? 0);
          return (
            <Fragment key={index}>
              <span className={`caption ${styles.label}`}>{label}</span>
              <button
                type="button"
                className={`panelButton ${styles.step}`}
                aria-label={`${label} down`}
                onClick={() => sendParam(index, toNative(value - 1))}
              >
                <Remove fontSize="small" />
              </button>
              <MidiLearnable id={midiId} className={styles.drum}>
                <div className={styles.face}>
                  <span>{toSigned(value - 1)}</span>
                  <span>{value}</span>
                  <span>{toSigned(value + 1)}</span>
                </div>
              </MidiLearnable>
              <button
                type="button"
                className={`panelButton ${styles.step}`}
                aria-label={`${label} up`}
                onClick={() => sendParam(index, toNative(value + 1))}
              >
                <Add fontSize="small" />
              </button>
              <MidiLearnable id={`${midiId}Reset`}>
                <button
                  type="button"
                  className={`panelButton ${styles.step}`}
                  aria-label={`Reset ${label}`}
                  disabled={value === 0}
                  onClick={() => sendParam(index, 0)}
                >
                  <RestartAlt fontSize="small" />
                </button>
              </MidiLearnable>
            </Fragment>
          );
        })}
      </div>
    </section>
  );
}
