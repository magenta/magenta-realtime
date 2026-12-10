import {
  type PointerEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react';

const SENSITIVITY_PX = 200;

function snap(val: number, step: number) {
  return Math.round(val / step) * step;
}

export interface UseKnobDragOptions {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange?: (value: number) => void;
}

/**
 * Vertical drag over the returned handlers' element changes the value. Holds
 * the dragged value locally so the knob tracks the pointer without waiting
 * for `value` to come back.
 */
export function useKnobDrag({
  value,
  min,
  max,
  step,
  onChange,
}: UseKnobDragOptions) {
  const [localValue, setLocalValue] = useState(value);
  const [dragging, setDragging] = useState(false);
  const dragRef = useRef<{startY: number; startVal: number} | null>(null);

  useEffect(() => {
    if (!dragRef.current) setLocalValue(value);
  }, [value]);

  const onPointerDown = useCallback(
    (e: PointerEvent<Element>) => {
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      dragRef.current = {startY: e.clientY, startVal: localValue};
      setDragging(true);
      document.body.classList.add('dragging-vertical');
    },
    [localValue],
  );

  const onPointerMove = useCallback(
    (e: PointerEvent<Element>) => {
      if (!dragRef.current) return;
      const dy = dragRef.current.startY - e.clientY;
      const raw =
        dragRef.current.startVal + (dy / SENSITIVITY_PX) * (max - min);
      const snapped = snap(Math.max(min, Math.min(max, raw)), step);
      setLocalValue(snapped);
      onChange?.(snapped);
    },
    [min, max, step, onChange],
  );

  // Capture is released on pointerup and pointercancel alike.
  const onLostPointerCapture = useCallback(() => {
    dragRef.current = null;
    setDragging(false);
    document.body.classList.remove('dragging-vertical');
  }, []);

  return {
    value: localValue,
    normalized: (localValue - min) / (max - min),
    dragging,
    handlers: {onPointerDown, onPointerMove, onLostPointerCapture},
  };
}
