import {type PointerEvent, useEffect, useRef, useState} from 'react';

const START_PX = 4;
const EDGE_PX = 32;
const MAX_SCROLL_PX = 10;

interface Session {
  id: string;
  from: number;
  to: number;
  startY: number;
  pointerY: number;
  startScroll: number;
  height: number;
  scroller: HTMLElement;
  started: boolean;
}

/**
 * Drag to reorder equal-height rows that sit directly in a scrolling element.
 * The dragged row follows the pointer, scrolling included, and the rows it
 * passes slide out of its way. A drag starts after a few pixels, so clicks
 * still land.
 */
export function useRowDrag(
  ids: string[],
  enabled: boolean,
  onDrop: (ids: string[]) => void,
) {
  const [drag, setDrag] = useState<{
    id: string;
    from: number;
    to: number;
    offset: number;
    height: number;
  }>();
  const session = useRef<Session>();
  const latest = useRef({ids, onDrop});
  latest.current = {ids, onDrop};

  useEffect(() => {
    let frame = 0;
    const update = (s: Session) => {
      const offset =
        s.pointerY - s.startY + s.scroller.scrollTop - s.startScroll;
      const last = latest.current.ids.length - 1;
      s.to = Math.max(
        0,
        Math.min(last, s.from + Math.round(offset / s.height)),
      );
      setDrag({id: s.id, from: s.from, to: s.to, offset, height: s.height});
    };
    const autoScroll = () => {
      const s = session.current;
      if (!s) return;
      const {top, bottom} = s.scroller.getBoundingClientRect();
      let step = 0;
      if (s.pointerY < top + EDGE_PX) step = s.pointerY - (top + EDGE_PX);
      if (s.pointerY > bottom - EDGE_PX) step = s.pointerY - (bottom - EDGE_PX);
      if (step) {
        s.scroller.scrollTop += Math.max(
          -MAX_SCROLL_PX,
          Math.min(MAX_SCROLL_PX, step / 3),
        );
        update(s);
      }
      frame = requestAnimationFrame(autoScroll);
    };
    const move = (e: globalThis.PointerEvent) => {
      const s = session.current;
      if (!s) return;
      s.pointerY = e.clientY;
      if (!s.started) {
        if (Math.abs(s.pointerY - s.startY) < START_PX) return;
        s.started = true;
        window.getSelection()?.removeAllRanges();
        frame = requestAnimationFrame(autoScroll);
      }
      update(s);
    };
    const end = () => {
      const s = session.current;
      session.current = undefined;
      cancelAnimationFrame(frame);
      if (!s?.started) return;
      // The release would otherwise also click the row the drag began on.
      const swallow = (e: MouseEvent) => e.stopPropagation();
      window.addEventListener('click', swallow, {capture: true, once: true});
      setTimeout(() => window.removeEventListener('click', swallow, true));
      setDrag(undefined);
      if (s.to !== s.from) {
        const next = [...latest.current.ids];
        next.splice(s.to, 0, ...next.splice(s.from, 1));
        latest.current.onDrop(next);
      }
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', end);
    window.addEventListener('pointercancel', end);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', end);
      window.removeEventListener('pointercancel', end);
    };
  }, []);

  const start = (e: PointerEvent<HTMLElement>, id: string) => {
    const scroller = e.currentTarget.parentElement;
    if (!enabled || e.button !== 0 || !scroller) return;
    const from = latest.current.ids.indexOf(id);
    session.current = {
      id,
      from,
      to: from,
      startY: e.clientY,
      pointerY: e.clientY,
      startScroll: scroller.scrollTop,
      height: e.currentTarget.offsetHeight,
      scroller,
      started: false,
    };
  };

  /** How far to move the row at `index`: the dragged one follows the pointer. */
  const shift = (id: string, index: number) => {
    if (!drag) return 0;
    if (id === drag.id) return drag.offset;
    if (index > drag.from && index <= drag.to) return -drag.height;
    if (index < drag.from && index >= drag.to) return drag.height;
    return 0;
  };

  return {draggingId: drag?.id, start, shift};
}
