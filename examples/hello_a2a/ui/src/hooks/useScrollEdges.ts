import {useEffect, useState} from 'react';

/**
 * Tracks whether a scroll container has hidden content above or below.
 * Pass `ref` to the scrolling element.
 */
export function useScrollEdges<T extends HTMLElement>() {
  const [el, setEl] = useState<T | null>(null);
  const [edges, setEdges] = useState({above: false, below: false});

  useEffect(() => {
    if (!el) return;
    const update = () => {
      const above = el.scrollTop > 0;
      // Fractional scroll positions can leave a sub-pixel remainder at the end.
      const below = el.scrollTop + el.clientHeight < el.scrollHeight - 1;
      setEdges(e =>
        e.above === above && e.below === below ? e : {above, below},
      );
    };
    // Content can grow or shrink without a scroll, so watch every child too.
    const resize = new ResizeObserver(update);
    const observeAll = () => {
      resize.disconnect();
      resize.observe(el);
      for (const child of el.children) resize.observe(child);
    };
    const mutation = new MutationObserver(() => {
      observeAll();
      update();
    });
    observeAll();
    mutation.observe(el, {childList: true});
    el.addEventListener('scroll', update, {passive: true});
    update();
    return () => {
      resize.disconnect();
      mutation.disconnect();
      el.removeEventListener('scroll', update);
    };
  }, [el]);

  return {ref: setEl, ...edges};
}
