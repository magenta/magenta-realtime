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
import {useKnobDrag} from '../hooks/useKnobDrag';
import {describeArc, formatValue, polarToCartesian} from './knobUtils';
import styles from './Knob.module.css';

interface KnobProps {
  label: string;
  tooltip?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange?: (value: number) => void;
  size?: number;
  labelFontSize?: number;
  accentColor?: string;
}

// Arc rotated 90° CW: gap is on the right
const ARC_START = 225;
const ARC_SWEEP = 270;

export function Knob({
  label,
  tooltip,
  value: controlledValue,
  min,
  max,
  step,
  onChange,
  size = 80,
  labelFontSize = 12,
  accentColor = '#71fade',
}: KnobProps) {
  const {
    value: localValue,
    normalized,
    handlers,
  } = useKnobDrag({value: controlledValue, min, max, step, onChange});

  const VIEW = 80; // fixed internal coordinate space
  const cx = VIEW / 2;
  const cy = VIEW / 2;
  const trackR = 31.5; // arc diameter 63px
  const knobR = 19.5; // knob circle radius
  const strokeW = 2;
  const knobStrokeW = 2;

  const endAngle = ARC_START + ARC_SWEEP * normalized;
  // Indicator line from center to edge of knob circle
  const lineEnd = polarToCartesian(cx, cy, knobR - 2, endAngle);

  return (
    <div className={styles.knobContainer}>
      {/* Knob SVG */}
      <svg
        width={size}
        height={size}
        viewBox={`0 0 ${VIEW} ${VIEW}`}
        className={styles.knobSvg}
      >
        {/* Track arc (background) */}
        <path
          d={describeArc(cx, cy, trackR, ARC_START, ARC_START + ARC_SWEEP)}
          fill="none"
          stroke="#373737"
          strokeWidth={strokeW}
          strokeLinecap="round"
          className={styles.noPointerEvents}
        />

        {/* Value arc (fill) — accent color */}
        {normalized > 0.005 && (
          <path
            d={describeArc(cx, cy, trackR, ARC_START, endAngle)}
            fill="none"
            stroke={accentColor}
            strokeWidth={strokeW}
            strokeLinecap="round"
            className={styles.noPointerEvents}
          />
        )}

        {/* Knob body — stroked circle, matching the track color */}
        <circle
          cx={cx}
          cy={cy}
          r={knobR}
          fill="none"
          stroke="#373737"
          strokeWidth={knobStrokeW}
          className={styles.noPointerEvents}
        />

        {/* Indicator line from center to edge */}
        <line
          x1={cx}
          y1={cy}
          x2={lineEnd.x}
          y2={lineEnd.y}
          stroke="#FFF"
          strokeWidth={2}
          strokeLinecap="round"
          className={styles.noPointerEvents}
        />

        {/* Circular hit area overlay */}
        <circle
          cx={cx}
          cy={cy}
          r={trackR + 5}
          fill="transparent"
          stroke="transparent"
          strokeWidth={1}
          {...handlers}
          className={styles.hitArea}
        />
      </svg>

      {/* Label + value to the right */}
      <div className={styles.infoColumn}>
        {/* Label row with inline tooltip */}
        <div className={styles.labelRow}>
          <span
            className={styles.label}
            style={
              labelFontSize !== 12
                ? {fontSize: `${labelFontSize}px`}
                : undefined
            }
          >
            {label}
          </span>
          {tooltip && (
            <Tooltip title={tooltip} arrow placement="top">
              <InfoOutlined className={styles.infoIcon} />
            </Tooltip>
          )}
        </div>

        {/* Current value — accent color */}
        <span className={styles.valueText} style={{color: accentColor}}>
          {formatValue(localValue, step)}
        </span>
      </div>
    </div>
  );
}
