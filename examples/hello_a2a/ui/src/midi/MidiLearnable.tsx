import type {ReactNode, SyntheticEvent} from 'react';
import type {MidiMapping} from '../ipc';
import {LEARNABLE_ATTR, useMidiLearn} from './useMidiLearn';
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
      onClickCapture={select}
    >
      {children}
      {mapping && <span className={styles.badge}>{describe(mapping)}</span>}
    </div>
  );
}

/** "CC 21" or "Note 60", plus the channel when it isn't 1. */
function describe({type, channel, number}: MidiMapping): string {
  const name = `${type === 'cc' ? 'CC' : 'Note'} ${number}`;
  return channel === 0 ? name : `${name} ch ${channel + 1}`;
}
