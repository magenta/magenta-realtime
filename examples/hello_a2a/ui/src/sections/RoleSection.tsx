import {InfoOutlined} from '@mui/icons-material';
import Tooltip from '@mui/material/Tooltip';
import {ROLES} from '../constants';
import {postA2aMessage} from '../ipc';
import type {A2aState} from '../hooks/useA2aState';
import {MidiLearnable} from '../midi/MidiLearnable';
import {roleTargetId} from '../midi/midiTargets';
import styles from './RoleSection.module.css';

/** Which roles the model plays. Auto is none, which leaves it to the model. */
export function RoleSection({state}: {state: A2aState}) {
  const on = state.roles ?? [];
  const auto = on.length === 0;
  const label = (role: string) =>
    state.controlLabels?.[roleTargetId(role)] ?? '';
  const button = (
    key: string,
    label: string,
    pressed: boolean,
    onClick: () => void,
  ) => (
    <MidiLearnable
      key={key}
      id={roleTargetId(key)}
      className={styles.learnableButton}
    >
      <button
        type="button"
        className={`panelButton ${styles.toggle}`}
        aria-pressed={pressed}
        onClick={onClick}
      >
        <span className={styles.socket}>
          <span className={styles.light} />
        </span>
        {label}
      </button>
    </MidiLearnable>
  );
  return (
    <section className={`panelOutset ${styles.section}`}>
      <span className={`caption ${styles.label}`}>
        Active Roles
        <Tooltip
          title='Encourages the model to only play the specified instrument classes. "Auto" lets the model decide.'
          arrow
          placement="top"
        >
          <span className={styles.info}>
            <InfoOutlined fontSize="inherit" />
          </span>
        </Tooltip>
      </span>
      <div className={styles.buttons}>
        {button('auto', label('auto'), auto, () =>
          postA2aMessage({type: 'toggleAutoRole'}),
        )}
        {ROLES.map(role =>
          button(role, label(role), on.includes(role), () =>
            postA2aMessage({type: 'toggleRole', role}),
          ),
        )}
      </div>
    </section>
  );
}
