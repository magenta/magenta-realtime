import {useEffect, useRef} from 'react';
import {
  BIN_SEC,
  CAPACITY,
  type DisplayTimeline,
  type Timeline,
} from './timeline';
import styles from './WaveformView.module.css';

/** Seconds of the timeline shown across the view. */
const WINDOW_SEC = 8;

const RULER_PX = 40;
/** Kept clear at the bottom for the label overlaid on the view. */
const LABEL_PX = 32;
/** The timeline is inset this far from each side of the canvas. */
const INSET_PX = 24;
const RULER_COLOR = 'rgba(255, 255, 255, 0.55)';
/** Fraction of the timeline's width over which the ruler fades in and out at each end. */
const RULER_FADE = 0.05;

/** Left-to-right gradient stops ([offset, color]) spanning the timeline. */
type GradientStops = readonly (readonly [number, string])[];
const GRADIENTS: Record<'input' | 'output', GradientStops> = {
  input: [
    [0, '#14d9c4'],
    [0.755, '#22c55e'],
    [1, '#a3e635'],
  ],
  output: [
    [0, '#e751ea'],
    [0.755, '#4e3ff4'],
    [1, '#9367ef'],
  ],
};

function drawRuler(
  ctx: CanvasRenderingContext2D,
  startSec: number,
  w: number,
  dpr: number,
) {
  const pxPerSec = w / WINDOW_SEC;
  const labelEvery = pxPerSec >= 40 * dpr ? 1 : 2;
  ctx.font = `${11 * dpr}px 'Google Sans', system-ui, sans-serif`;
  ctx.textBaseline = 'top';
  ctx.textAlign = 'center';
  // One tick beyond each edge, so centred labels slide fully off instead of
  // vanishing while half visible.
  for (
    let t = Math.max(0, Math.floor(startSec));
    t <= startSec + WINDOW_SEC + 1;
    t++
  ) {
    const x = Math.round((t - startSec) * pxPerSec);
    ctx.fillRect(x, 10 * dpr, dpr, 6 * dpr);
    if (t % labelEvery === 0) {
      const label = `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`;
      ctx.fillText(label, x + dpr / 2, 20 * dpr);
    }
  }

  // Must run before the lanes are drawn: destination-in also clears
  // everything outside the ruler band.
  const mask = ctx.createLinearGradient(0, 0, w, 0);
  mask.addColorStop(0, 'transparent');
  mask.addColorStop(RULER_FADE, 'black');
  mask.addColorStop(1 - RULER_FADE, 'black');
  mask.addColorStop(1, 'transparent');
  ctx.save();
  ctx.globalCompositeOperation = 'destination-in';
  ctx.fillStyle = mask;
  ctx.fillRect(0, 0, w, RULER_PX * dpr);
  ctx.restore();
}

/** Mirrored peak envelope of one channel across the visible window. */
function drawLane(
  ctx: CanvasRenderingContext2D,
  data: Float32Array,
  timeline: Timeline,
  startSec: number,
  top: number,
  height: number,
  w: number,
  dpr: number,
) {
  const pxPerSec = w / WINDOW_SEC;
  const mid = top + height / 2;
  const half = height / 2;
  const minAmp = dpr / 2;

  // Silence line across the whole lane, so it's never blank before audio
  // arrives or where none was received.
  ctx.fillRect(0, mid - minAmp, w, 2 * minAmp);

  const oldest = Math.max(0, timeline.binsWritten - CAPACITY);
  const first = Math.max(oldest, Math.floor(startSec / BIN_SEC) - 1);
  const last = Math.min(
    timeline.binsWritten - 1,
    Math.ceil((startSec + WINDOW_SEC) / BIN_SEC) + 1,
  );
  if (last < first) return;

  const xAt = (bin: number) => ((bin + 0.5) * BIN_SEC - startSec) * pxPerSec;
  const ampAt = (bin: number) =>
    Math.max(minAmp, Math.min(1, data[bin % CAPACITY]) * half);

  ctx.beginPath();
  ctx.moveTo(xAt(first), mid - ampAt(first));
  for (let bin = first + 1; bin <= last; bin++)
    ctx.lineTo(xAt(bin), mid - ampAt(bin));
  for (let bin = last; bin >= first; bin--)
    ctx.lineTo(xAt(bin), mid + ampAt(bin));
  ctx.closePath();
  ctx.fill();
}

/**
 * One signal's waveform with its time ruler, filling its parent. Reads the
 * Display's shared timeline and playhead, so several views stay in step.
 * Fixed linear scale (0–1, clipped); never normalized.
 */
export function WaveformView({
  display,
  signal,
  channels,
}: {
  display: DisplayTimeline;
  signal: 'input' | 'output';
  channels: 1 | 2;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const channelsRef = useRef(channels);
  channelsRef.current = channels;

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;
    const {timeline, playhead} = display;
    let dpr = 1;
    let fill: string | CanvasGradient = 'white';

    const observer = new ResizeObserver(() => {
      dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(canvas.clientWidth * dpr);
      canvas.height = Math.round(canvas.clientHeight * dpr);
      // Spans exactly the timeline, so it depends on the canvas width.
      const w = canvas.width - 2 * INSET_PX * dpr;
      const gradient = ctx.createLinearGradient(0, 0, w, 0);
      for (const [offset, color] of GRADIENTS[signal]) {
        gradient.addColorStop(offset, color);
      }
      fill = gradient;
    });
    observer.observe(canvas);

    let raf = 0;
    const draw = (nowMs: number) => {
      raf = requestAnimationFrame(draw);
      playhead.advance(nowMs, timeline.receivedSec);
      const startSec = playhead.sec - WINDOW_SEC;
      const h = canvas.height;
      ctx.clearRect(0, 0, canvas.width, h);

      // The timeline spans the canvas minus the inset on each side.
      const x0 = INSET_PX * dpr;
      const w = canvas.width - 2 * x0;
      ctx.save();
      ctx.beginPath();
      ctx.rect(x0, 0, w, h);
      ctx.clip();
      ctx.translate(x0, 0);

      ctx.fillStyle = RULER_COLOR;
      drawRuler(ctx, startSec, w, dpr);

      ctx.fillStyle = fill;
      const top = RULER_PX * dpr;
      const lanes = timeline[signal].slice(0, channelsRef.current);
      const laneH = (h - top - LABEL_PX * dpr) / lanes.length;
      lanes.forEach((data, c) => {
        drawLane(ctx, data, timeline, startSec, top + c * laneH, laneH, w, dpr);
      });
      ctx.restore();
    };
    raf = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
    };
  }, [display, signal]);

  return <canvas ref={canvasRef} className={styles.canvas} />;
}
