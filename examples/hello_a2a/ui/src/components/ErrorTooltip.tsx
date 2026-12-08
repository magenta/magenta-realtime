import {Close} from '@mui/icons-material';
import Tooltip from '@mui/material/Tooltip';
import type {ReactElement} from 'react';
import styles from './ErrorTooltip.module.css';

/**
 * A red tooltip naming what went wrong, shown and hidden by the caller (never
 * on hover or focus), with a close button. Opens below its target, or above
 * when there's no room below. Long messages wrap.
 */
export function ErrorTooltip({
  open,
  message,
  onDismiss,
  children,
}: {
  open: boolean;
  message: string | undefined;
  onDismiss: () => void;
  children: ReactElement;
}) {
  return (
    <Tooltip
      open={open}
      placement="bottom"
      arrow
      disableHoverListener
      disableFocusListener
      disableTouchListener
      slotProps={{popper: {className: styles.popper}}}
      title={
        <span className={styles.error} role="alert">
          <span>{message}</span>
          <button
            type="button"
            className={styles.close}
            aria-label="Dismiss"
            onClick={onDismiss}
          >
            <Close fontSize="inherit" />
          </button>
        </span>
      }
    >
      {children}
    </Tooltip>
  );
}
