import type {ReactNode, SyntheticEvent} from 'react';
import type {MidiMapping} from '../ipc';
import {LEARNABLE_ATTR, useMidiLearn} from './useMidiLearn';
import {isContinuousTarget} from './midiTargets';
import styles from './MidiLearnable.module.css';

/**
 * Wraps a control so learn mode can select it. Outside learn mode it's a
 * plain div. In learn mode it catches pointer and click events before the
 * control does (and CSS makes it the click target, which also covers
 * disabled buttons), so the control never acts.
 */
export function MidiLearnable({
  id,
  className,
  children,
}: {
  id: string;
  className?: string;
  children: ReactNode;
}) {
  const midi = useMidiLearn();
  if (!midi?.learning) return <div className={className}>{children}</div>;
  const select = (e: SyntheticEvent) => {
    if (e.target instanceof Element && e.target.closest('[data-midi-mode]'))
      return;
    e.stopPropagation();
    e.preventDefault();
    midi.select(id);
  };
  const mapping = midi.mappings[id];
  return (
    <div
      className={[styles.learnable, className].filter(Boolean).join(' ')}
      {...{[LEARNABLE_ATTR]: true}}
      data-mapped={mapping ? true : undefined}
      data-selected={midi.selected === id || undefined}
      onPointerDownCapture={select}
      onClickCapture={e => {
        if (e.target instanceof Element && e.target.closest('[data-midi-mode]'))
          return;
        if (e.detail === 0)
          select(e); // Keyboard or assistive activation.
        else {
          e.stopPropagation();
          e.preventDefault();
        }
      }}
    >
      {children}
      {(mapping || (midi.selected === id && midi.detectionEvent)) &&
        (() => {
          const detecting = midi.selected === id && midi.detecting;
          const displayed = detecting ? midi.detectionEvent : mapping;
          if (!displayed) return null;
          const continuous = isContinuousTarget(id);
          const fixed = id === 'macroTweak' || id === 'fineTweak';
          const mode = mapping?.mode ?? 'absolute';
          return (
            <span className={styles.badge} title={describe(displayed)}>
              <span>{describe(displayed)}</span>
              {continuous &&
                (detecting ? (
                  <button
                    type="button"
                    className={styles.modeButton}
                    data-midi-mode
                    title="Detecting MIDI mode. Click to choose relative."
                    aria-label="Detecting MIDI mode. Choose relative."
                    onClick={e => {
                      e.stopPropagation();
                      midi.setMode(id, 'relative');
                    }}
                  >
                    <span className={styles.spinner} aria-hidden="true" />
                  </button>
                ) : fixed ? (
                  <span
                    className={styles.modeLetter}
                    title="Relative MIDI mode"
                  >
                    R
                  </span>
                ) : (
                  mapping && (
                    <button
                      type="button"
                      className={styles.modeButton}
                      data-midi-mode
                      title={`MIDI mode: ${mode}. Click to switch to ${mode === 'relative' ? 'absolute' : 'relative'}.`}
                      aria-label={`MIDI mode: ${mode}. Click to switch.`}
                      onClick={e => {
                        e.stopPropagation();
                        midi.select(id);
                        midi.setMode(
                          id,
                          mode === 'relative' ? 'absolute' : 'relative',
                        );
                      }}
                    >
                      {mode === 'relative' ? 'R' : 'A'}
                    </button>
                  )
                ))}
            </span>
          );
        })()}
    </div>
  );
}

/** "CC 21" or "Note 60", plus the channel when it isn't 1. */
function describe({type, channel, number}: MidiMapping): string {
  const name = `${type === 'cc' ? 'CC' : 'Note'} ${number}`;
  return channel === 0 ? name : `${name} ch ${channel + 1}`;
}
