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

import {useEffect, useRef} from 'react';
import styles from './AudioMeter.module.css';

interface AudioMeterProps {
  leftLevel: number; // target left level 0.0 to 1.0 (linear amplitude)
  rightLevel: number; // target right level 0.0 to 1.0 (linear amplitude)
  decayRate?: number; // decay rate per animation frame, default 0.95
  width?: string | number;
  height?: string | number;
  color?: string; // color of the meter bars, default is '#FFF'
  minDb?: number; // minimum decibel reference for log scaling, default is -40
  orientation?: 'horizontal' | 'vertical';
}

/** Bar fraction below which a decaying bar drops straight to 0. */
const SNAP_TO_ZERO = 0.01;

// Convert linear amplitude to logarithmic (decibel) scale, mapped to [0, 1]
const toLogScale = (linearVal: number, minDb: number): number => {
  if (linearVal <= 0.0001) return 0;
  const db = 20 * Math.log10(linearVal);
  if (db <= minDb) return 0;
  return (db - minDb) / -minDb;
};

export function AudioMeter({
  leftLevel,
  rightLevel,
  decayRate = 0.95,
  width = '80px',
  height = '14px',
  color = '#FFF',
  minDb = -40, // 40dB dynamic range is excellent for compact visual meters
  orientation = 'horizontal',
}: AudioMeterProps) {
  const isVertical = orientation === 'vertical';
  const leftBarRef = useRef<HTMLDivElement>(null);
  const rightBarRef = useRef<HTMLDivElement>(null);

  // Keep track of current displaying values
  const curLeft = useRef(0);
  const curRight = useRef(0);

  // Keep track of the latest target levels (log-scaled)
  const targetLeft = useRef(0);
  const targetRight = useRef(0);

  useEffect(() => {
    targetLeft.current = toLogScale(leftLevel, minDb);
  }, [leftLevel, minDb]);

  useEffect(() => {
    targetRight.current = toLogScale(rightLevel, minDb);
  }, [rightLevel, minDb]);

  useEffect(() => {
    let animationId: number;

    const updateMeter = () => {
      // Rise quickly to target, decay slowly
      if (targetLeft.current > curLeft.current) {
        curLeft.current = targetLeft.current;
      } else {
        curLeft.current = Math.max(0, curLeft.current * decayRate);
      }

      if (targetRight.current > curRight.current) {
        curRight.current = targetRight.current;
      } else {
        curRight.current = Math.max(0, curRight.current * decayRate);
      }

      // Exponential decay never reaches 0; on tall meters the last pixel or
      // two would linger for seconds.
      if (curLeft.current < SNAP_TO_ZERO) curLeft.current = 0;
      if (curRight.current < SNAP_TO_ZERO) curRight.current = 0;

      // Cap to 1.0 max for visual bounds
      const displayLeft = Math.min(1.0, curLeft.current);
      const displayRight = Math.min(1.0, curRight.current);

      if (leftBarRef.current) {
        if (isVertical)
          leftBarRef.current.style.height = `${displayLeft * 100}%`;
        else leftBarRef.current.style.width = `${displayLeft * 100}%`;
      }
      if (rightBarRef.current) {
        if (isVertical)
          rightBarRef.current.style.height = `${displayRight * 100}%`;
        else rightBarRef.current.style.width = `${displayRight * 100}%`;
      }

      animationId = requestAnimationFrame(updateMeter);
    };

    animationId = requestAnimationFrame(updateMeter);
    return () => cancelAnimationFrame(animationId);
  }, [decayRate, isVertical]);

  return (
    <div
      className={`${styles.container} ${isVertical ? styles.vertical : ''}`}
      style={{width, height}}
    >
      {/* Left Channel */}
      <div className={`${styles.track} ${isVertical ? styles.vertical : ''}`}>
        <div
          ref={leftBarRef}
          className={`${styles.bar} ${isVertical ? styles.vertical : ''}`}
          style={{backgroundColor: color}}
        />
      </div>

      {/* Right Channel */}
      <div className={`${styles.track} ${isVertical ? styles.vertical : ''}`}>
        <div
          ref={rightBarRef}
          className={`${styles.bar} ${isVertical ? styles.vertical : ''}`}
          style={{backgroundColor: color}}
        />
      </div>
    </div>
  );
}
