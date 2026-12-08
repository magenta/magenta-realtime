import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactElement,
} from 'react';
import type {ErrorKind, TransientErrorKind} from '../ipc';
import {onNativeEvent, type A2aState} from '../hooks/useA2aState';
import {ErrorTooltip} from './ErrorTooltip';

/** How long a transient error shows before it hides itself. */
const TRANSIENT_MS = 6000;

type Errors = Partial<Record<ErrorKind, string>>;

const ErrorContext = createContext<Errors>({});
export const ErrorProvider = ErrorContext.Provider;

/**
 * Every error the UI should show, by kind: native's blocking errors from
 * state, plus transient `error` events for `TRANSIENT_MS`.
 */
export function useErrors(state: A2aState): Errors {
  const [transient, setTransient] = useState<
    Partial<Record<TransientErrorKind, string>>
  >({});
  useEffect(() => {
    const timers = new Map<TransientErrorKind, ReturnType<typeof setTimeout>>();
    const unsubscribe = onNativeEvent('error', ({kind, message}) => {
      setTransient(errors => ({...errors, [kind]: message}));
      clearTimeout(timers.get(kind));
      timers.set(
        kind,
        setTimeout(
          () => setTransient(errors => ({...errors, [kind]: undefined})),
          TRANSIENT_MS,
        ),
      );
    });
    return () => {
      unsubscribe();
      timers.forEach(clearTimeout);
    };
  }, []);
  return {...state.errors, ...transient};
}

/**
 * Shows the error for `kind`, if any, on its child. Wrap each control that
 * can fail once; the error's kind decides which control shows it.
 */
export function ErrorAnchor({
  kind,
  children,
}: {
  kind: ErrorKind;
  children: ReactElement;
}) {
  const message = useContext(ErrorContext)[kind];
  const [dismissed, setDismissed] = useState<string>();
  // Forgotten once the error clears, so the same error showing up again opens.
  if (dismissed !== undefined && message === undefined) {
    setDismissed(undefined);
  }
  return (
    <ErrorTooltip
      open={!!message && message !== dismissed}
      message={message}
      onDismiss={() => setDismissed(message)}
    >
      {children}
    </ErrorTooltip>
  );
}
