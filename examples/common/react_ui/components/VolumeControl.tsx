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

import React, {useState, useRef, useEffect} from 'react';
import {IconButton} from '@mui/material';
import {VolumeUp, VolumeDown, VolumeMute, VolumeOff} from '@mui/icons-material';
import styles from './VolumeControl.module.css';

interface VolumeControlProps {
  volume: number; // 0.0 to 1.0
  onVolumeChange: (volume: number) => void;
  sliderPosition?: 'top' | 'bottom';
  buttonSize?: number;
}

// Converts decibels (-60.0 to 0.0+) to linear (0.0 to 1.0)
const dbToLinear = (db: number) => {
  if (db <= -60.0) return 0.0;
  return Math.min(1.0, Math.max(0.0, (db + 60.0) / 60.0));
};

// Converts linear (0.0 to 1.0) to decibels (-60.0 to 0.0)
const linearToDb = (linear: number) => {
  if (linear <= 0.0) return -60.0;
  return linear * 60.0 - 60.0;
};

export function VolumeControl({
  volume,
  onVolumeChange,
  sliderPosition = 'top',
  buttonSize = 40,
}: VolumeControlProps) {
  const [isOpen, setIsOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const linearVol = dbToLinear(volume);

  // Close popup if clicked outside
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setIsOpen(false);
      }
    };
    if (isOpen) {
      document.addEventListener('mousedown', handleClickOutside);
    }
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
    };
  }, [isOpen]);

  // Get correct volume icon based on level
  const getVolumeIcon = () => {
    if (linearVol <= 0.0) {
      return <VolumeOff sx={{fontSize: buttonSize * 0.5}} />;
    }
    if (linearVol < 0.3) {
      return <VolumeMute sx={{fontSize: buttonSize * 0.5}} />;
    }
    if (linearVol < 0.7) {
      return <VolumeDown sx={{fontSize: buttonSize * 0.5}} />;
    }
    return <VolumeUp sx={{fontSize: buttonSize * 0.5}} />;
  };

  const toggleOpen = () => {
    setIsOpen(!isOpen);
  };

  const handleSliderChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const linearVal = parseFloat(e.target.value);
    onVolumeChange(linearToDb(linearVal));
  };

  const positionClass =
    sliderPosition === 'top' ? styles.positionTop : styles.positionBottom;

  return (
    <div ref={containerRef} className={styles.container}>
      {/* Popout Slider Container */}
      <div
        className={`${styles.sliderContainer} ${positionClass} ${isOpen ? styles.open : ''}`}
      >
        {/* Custom Styled Vertical Slider */}
        <div className={styles.sliderWrapper}>
          <input
            type="range"
            min="0"
            max="1"
            step="0.01"
            value={linearVol}
            onChange={handleSliderChange}
            onMouseDown={() => document.body.classList.add('is-dragging')}
            onMouseUp={() => document.body.classList.remove('is-dragging')}
            className={styles.sliderInput}
            style={{
              background: `linear-gradient(to right, #ffffff ${linearVol * 100}%, rgba(255, 255, 255, 0.2) ${linearVol * 100}%)`,
            }}
          />
        </div>
      </div>

      {/* Icon Button */}
      <IconButton
        onClick={toggleOpen}
        sx={{
          width: buttonSize,
          height: buttonSize,
        }}
        title={
          linearVol === 0 ? 'Muted' : `Volume: ${Math.round(linearVol * 100)}%`
        }
      >
        {getVolumeIcon()}
      </IconButton>
    </div>
  );
}
