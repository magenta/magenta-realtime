import type {CSSProperties, ReactNode} from 'react';
import {useScrollEdges} from '../hooks/useScrollEdges';
import styles from './ScrollFade.module.css';

/**
 * A scrolling element whose content fades into `color` at the edges that are
 * opted in, while there's more to scroll that way. `className` sizes the
 * wrapper; `scrollClassName` is the element that scrolls.
 */
export function ScrollFade({
  top = false,
  bottom = false,
  color,
  size = 24,
  className,
  scrollClassName,
  children,
}: {
  top?: boolean;
  bottom?: boolean;
  color: string;
  /** Fade height in px. */
  size?: number;
  className?: string;
  scrollClassName?: string;
  children: ReactNode;
}) {
  const edges = useScrollEdges<HTMLDivElement>();
  return (
    <div
      className={`${styles.fade} ${className ?? ''}`}
      style={
        {'--fade-color': color, '--fade-size': `${size}px`} as CSSProperties
      }
      data-above={(top && edges.above) || undefined}
      data-below={(bottom && edges.below) || undefined}
    >
      <div ref={edges.ref} className={scrollClassName}>
        {children}
      </div>
    </div>
  );
}
