import {DeleteOutline, Headphones, Stop} from '@mui/icons-material';
import {useRef, useState} from 'react';
import {RoleIcon} from '../components/RoleIcon';
import {ScrollFade} from '../components/ScrollFade';
import {SearchField} from '../components/SearchField';
import {ROLES} from '../constants';
import {postA2aMessage} from '../ipc';
import type {A2aState} from '../hooks/useA2aState';
import {MidiLearnable} from '../midi/MidiLearnable';
import {presetTargetId, roleTargetId} from '../midi/midiTargets';
import {useMidiLearn} from '../midi/useMidiLearn';
import {useRowDrag} from '../hooks/useRowDrag';
import type {Presets} from '../hooks/usePresets';
import styles from './PresetSection.module.css';

export function PresetSection({
  state,
  presets,
}: {
  state: A2aState;
  presets: Presets;
}) {
  const {
    categories,
    category,
    setCategory,
    shown,
    isUserGroup,
    activeId,
    renamingId,
    startRename,
    cancelRename,
    rename,
    remove,
  } = presets;
  const midi = useMidiLearn();
  const [query, setQuery] = useState('');
  const q = query.trim().toLowerCase();

  // A dropped order shows until native sends the list back.
  const [droppedOrder, setDroppedOrder] = useState<string[]>();
  const [orderFor, setOrderFor] = useState(shown);
  if (shown !== orderFor) {
    setOrderFor(shown);
    setDroppedOrder(undefined);
  }
  const ordered = droppedOrder
    ? droppedOrder.flatMap(id => shown.filter(pr => pr.id === id))
    : shown;
  const drag = useRowDrag(
    ordered.map(pr => pr.id),
    isUserGroup && !q && !renamingId && !midi?.learning,
    ids => {
      setDroppedOrder(ids);
      postA2aMessage({type: 'reorderPresets', ids});
    },
  );

  const listed = ordered
    .map((pr, i) => ({pr, i}))
    .filter(({pr}) => pr.title.toLowerCase().includes(q));

  return (
    <section className={styles.section}>
      <div className={styles.tabs}>
        {categories.map(c => (
          <button
            key={c}
            type="button"
            className="textButton tab"
            aria-pressed={c === category}
            onClick={() => setCategory(c)}
          >
            {c}
          </button>
        ))}
        <SearchField
          value={query}
          onChange={setQuery}
          label="Search presets by title"
          className={styles.search}
        />
      </div>
      {/* Keyed so each category opens scrolled to the top. */}
      <ScrollFade
        key={category}
        top
        bottom
        color="var(--a2a-gray-950)"
        size={48}
        className={styles.listFade}
        scrollClassName={`${styles.list} ${drag.draggingId ? styles.sorting : ''}`}
      >
        {isUserGroup && shown.length === 0 && (
          <p className={styles.empty}>No user presets yet.</p>
        )}
        {shown.length > 0 && listed.length === 0 && (
          <p className={styles.empty}>No matching presets.</p>
        )}
        {listed.map(({pr, i}) => {
          const previewing = state.previewingPreset === pr.id;
          const active = activeId === pr.id;
          const number = (
            <span className={styles.number}>
              {String(i + 1).padStart(2, '0')}.
            </span>
          );
          return (
            <div
              key={pr.id}
              className={`${styles.sortable} ${
                drag.draggingId === pr.id ? styles.dragging : ''
              }`}
              style={
                drag.draggingId
                  ? {transform: `translateY(${drag.shift(pr.id, i)}px)`}
                  : undefined
              }
              onPointerDown={e => drag.start(e, pr.id)}
            >
              <MidiLearnable
                id={presetTargetId(pr.id)}
                className={`${styles.row} ${active ? styles.active : ''}`}
              >
                {renamingId === pr.id ? (
                  <div className={styles.select}>
                    {number}
                    <RenameField
                      title={pr.title}
                      onDone={typed => rename(pr.id, typed)}
                      onCancel={cancelRename}
                    />
                  </div>
                ) : (
                  <button
                    type="button"
                    className={styles.select}
                    aria-pressed={active}
                    onClick={() =>
                      postA2aMessage({type: 'selectPreset', id: pr.id})
                    }
                    onDoubleClick={
                      isUserGroup ? () => startRename(pr.id) : undefined
                    }
                  >
                    {number}
                    <span className={styles.title}>{pr.title}</span>
                    <span className={styles.roles}>
                      {ROLES.map(role => (
                        <RoleIcon
                          key={role}
                          role={role}
                          label={
                            state.controlLabels?.[roleTargetId(role)] ?? ''
                          }
                          className={`${styles.roleIcon} ${
                            pr.roles.includes(role) ? '' : styles.roleOff
                          }`}
                        />
                      ))}
                    </span>
                  </button>
                )}
                {isUserGroup ? (
                  <button
                    type="button"
                    className={styles.squareHit}
                    aria-label="Delete preset"
                    onClick={() => remove(pr.id)}
                  >
                    <span className={styles.square}>
                      <DeleteOutline fontSize="small" />
                    </span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className={styles.squareHit}
                    aria-label={previewing ? 'Stop preview' : 'Play preview'}
                    disabled={!pr.hasPreview}
                    onClick={() =>
                      postA2aMessage(
                        previewing
                          ? {type: 'stopPreview'}
                          : {type: 'playPreview', id: pr.id},
                      )
                    }
                  >
                    <span
                      className={`${styles.square} ${
                        previewing ? styles.previewing : ''
                      }`}
                    >
                      {previewing ? (
                        <Stop fontSize="small" />
                      ) : (
                        <Headphones fontSize="small" />
                      )}
                    </span>
                  </button>
                )}
              </MidiLearnable>
            </div>
          );
        })}
      </ScrollFade>
    </section>
  );
}

/** Starts with the title selected; Enter or clicking away keeps it, Esc cancels. */
function RenameField({
  title,
  onDone,
  onCancel,
}: {
  title: string;
  onDone: (typed: string) => void;
  onCancel: () => void;
}) {
  const [typed, setTyped] = useState(title);
  // Enter and Esc unmount the field, which can also fire blur.
  const finished = useRef(false);
  const finish = (keep: boolean) => {
    if (finished.current) return;
    finished.current = true;
    if (keep) onDone(typed);
    else onCancel();
  };
  return (
    <input
      className={styles.title}
      autoFocus
      value={typed}
      onFocus={e => e.currentTarget.select()}
      onChange={e => setTyped(e.target.value)}
      onBlur={() => finish(true)}
      onKeyDown={e => {
        if (e.key === 'Enter') finish(true);
        if (e.key === 'Escape') finish(false);
      }}
    />
  );
}
