/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import Tooltip from '@mui/material/Tooltip';
import {InfoOutlined} from '@mui/icons-material';
import styles from './MagentaToggle.module.css';

interface MagentaToggleProps {
  label?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  tooltip?: string;
  labelFontSize?: number;
  /** Puts the label before the switch instead of after it. */
  labelFirst?: boolean;
}

export function MagentaToggle({
  label,
  checked,
  onChange,
  tooltip,
  labelFontSize,
  labelFirst = false,
}: MagentaToggleProps) {
  return (
    <div className={styles.container}>
      <div
        onClick={() => onChange(!checked)}
        className={`magenta-toggle ${styles.toggle}${labelFirst ? ` ${styles.labelFirst}` : ''}`}
      >
        {/* Toggle track */}
        <div className={`${styles.track} ${checked ? styles.checked : ''}`}>
          {/* Thumb */}
          <div className={`${styles.thumb} ${checked ? styles.checked : ''}`} />
        </div>

        {label && (
          <span
            className={`magenta-toggle-label ${styles.label}`}
            style={labelFontSize ? {fontSize: `${labelFontSize}px`} : undefined}
          >
            {label}
          </span>
        )}
      </div>

      {tooltip && (
        <Tooltip title={tooltip} placement="top" arrow>
          <InfoOutlined className={styles.tooltipIcon} />
        </Tooltip>
      )}
    </div>
  );
}
