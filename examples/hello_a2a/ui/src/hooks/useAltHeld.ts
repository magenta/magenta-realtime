import {useEffect, useState} from 'react';

/** Whether Alt (Option) is held. Cleared when the window loses focus, since
 *  the key-up then goes to another app. */
export function useAltHeld(): boolean {
  const [held, setHeld] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => setHeld(e.altKey);
    const onBlur = () => setHeld(false);
    window.addEventListener('keydown', onKey);
    window.addEventListener('keyup', onKey);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('keyup', onKey);
      window.removeEventListener('blur', onBlur);
    };
  }, []);

  return held;
}
