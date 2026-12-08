import {Close} from '@mui/icons-material';
import Tooltip from '@mui/material/Tooltip';
import type {CSSProperties, ReactElement, ReactNode} from 'react';
import styles from './CalibrationCallout.module.css';

/**
 * The top bar's calibration and offset callouts: shown and hidden by the
 * caller (never on hover or focus), right-aligned under the target, one
 * line, with a close button. Orange unless `background` says otherwise.
 */
export function CalibrationCallout({
  open,
  message,
  background,
  onDismiss,
  children,
}: {
  open: boolean;
  message: ReactNode;
  background?: string;
  onDismiss: () => void;
  children: ReactElement;
}) {
  return (
    <Tooltip
      open={open}
      placement="bottom-end"
      arrow
      disableHoverListener
      disableFocusListener
      disableTouchListener
      slotProps={{
        popper: {
          className: styles.popper,
          style: background
            ? ({'--tooltip-bg': background} as CSSProperties)
            : undefined,
          popperOptions: {
            modifiers: [{name: 'offset', options: {offset: [3, -3]}}],
          },
        },
      }}
      title={
        <span className={styles.callout}>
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
