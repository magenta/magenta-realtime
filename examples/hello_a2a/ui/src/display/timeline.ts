import {useEffect, useState} from 'react';
import {type A2aFrame, WAVEFORM_BINS} from '../ipc';
import {onNativeEvent} from '../hooks/useA2aState';

export const FRAME_SEC = 0.04;
export const BIN_SEC = FRAME_SEC / WAVEFORM_BINS;
/** Seconds of history kept; views can show up to this much. */
export const HISTORY_SEC = 9;
export const CAPACITY = Math.ceil(HISTORY_SEC / BIN_SEC);

/**
 * How far the playhead trails the newest received audio. Frames arrive in
 * 40 ms steps with some jitter; trailing by two frames lets the playhead move
 * at a constant speed instead of stopping to wait for each one.
 */
const PLAYOUT_DELAY_SEC = 2 * FRAME_SEC;
/** Beyond this the playhead jumps rather than glides (startup, long stalls). */
const RESYNC_SEC = 0.25;
/** Fraction of the remaining drift corrected per animation frame. */
const DRIFT_CORRECTION = 0.01;
/** No frame for this long means the stream stopped. */
const STALL_MS = 100;
/**
 * How long the playhead waits once frames resume, so it starts out trailing
 * by the playout delay. Shorter and it steps along waiting for each frame.
 */
const RESUME_HOLD_MS = PLAYOUT_DELAY_SEC * 1000;

/**
 * Received peaks for both signals on one shared timeline. Time is content
 * time — frames received × 40 ms — so displays stall with the model rather
 * than drifting from the audio.
 */
export class Timeline {
  readonly input = [new Float32Array(CAPACITY), new Float32Array(CAPACITY)];
  readonly output = [new Float32Array(CAPACITY), new Float32Array(CAPACITY)];
  binsWritten = 0;

  push(frame: A2aFrame) {
    for (let b = 0; b < WAVEFORM_BINS; b++) {
      const i = (this.binsWritten + b) % CAPACITY;
      this.input[0][i] = frame.waveIn[b] ?? 0;
      this.input[1][i] = frame.waveIn[WAVEFORM_BINS + b] ?? 0;
      this.output[0][i] = frame.waveOut[b] ?? 0;
      this.output[1][i] = frame.waveOut[WAVEFORM_BINS + b] ?? 0;
    }
    this.binsWritten += WAVEFORM_BINS;
  }

  get receivedSec() {
    return this.binsWritten * BIN_SEC;
  }

  clear() {
    this.binsWritten = 0;
  }
}

/**
 * Advances at real-time speed, gently steered toward the received audio.
 * Every view's animation loop calls `advance` with the same timestamp within
 * a browser frame; repeats are ignored, so views can share one playhead.
 *
 * The playout delay only applies while frames stream. When they stop, the
 * playhead sits on the newest audio; trailing it then would mean jumping
 * back and gliding forward again (after a reset, or returning to the app).
 */
export class Playhead {
  sec = 0;
  private lastMs = 0;
  private lastReceivedSec = 0;
  private lastFrameMs = 0;
  private holdUntilMs = 0;

  advance(nowMs: number, receivedSec: number) {
    if (nowMs === this.lastMs) return;
    const dt = this.lastMs ? (nowMs - this.lastMs) / 1000 : 0;
    this.lastMs = nowMs;

    if (receivedSec !== this.lastReceivedSec) {
      if (nowMs - this.lastFrameMs > STALL_MS) {
        this.holdUntilMs = nowMs + RESUME_HOLD_MS;
      }
      this.lastReceivedSec = receivedSec;
      this.lastFrameMs = nowMs;
    }
    if (nowMs - this.lastFrameMs > STALL_MS) {
      this.sec = receivedSec;
      return;
    }
    if (nowMs >= this.holdUntilMs) {
      const target = receivedSec - PLAYOUT_DELAY_SEC;
      this.sec += dt;
      if (Math.abs(target - this.sec) > RESYNC_SEC) {
        this.sec = target;
      } else {
        this.sec += (target - this.sec) * DRIFT_CORRECTION;
      }
    }
    // Never show audio that hasn't arrived.
    this.sec = Math.min(this.sec, receivedSec);
  }
}

export interface DisplayTimeline {
  timeline: Timeline;
  playhead: Playhead;
}

/**
 * The Display's shared timeline, fed by every frame push whichever mode is
 * shown, so modes can mount and unmount without losing history.
 */
export function useDisplayTimeline(): DisplayTimeline {
  const [value] = useState(() => ({
    timeline: new Timeline(),
    playhead: new Playhead(),
  }));
  useEffect(() => {
    const unsubscribe = onNativeEvent('frame', frame =>
      value.timeline.push(frame),
    );
    // The playhead snaps back on its own once it's far from the new head.
    const unsubscribeReset = onNativeEvent('timelineReset', () =>
      value.timeline.clear(),
    );
    return () => {
      unsubscribe();
      unsubscribeReset();
    };
  }, [value]);
  return value;
}
