import {Fragment, memo, type ReactNode, useId} from 'react';
import {
  describeArc,
  polarToCartesian,
  type useKnobDrag,
} from '@magenta-rt/common';
import styles from './KnobDial.module.css';

type Fade = 'fade' | 'fadeMid' | 'fadeDark';

/** Figma's soft shadows: a blurred, rotated ellipse filled with a fade. */
interface Shadow {
  x: number;
  y: number;
  rx: number;
  ry: number;
  rotate: number;
  blur: number;
  fill: Fade;
  opacity?: number;
  multiply?: boolean;
}

interface InnerShadow {
  dx: number;
  dy: number;
  blur: number;
  color: string;
  opacity: number;
}

/** A disc lit by a linear gradient between two points. */
interface Disc {
  r: number;
  from: [number, number, string];
  to: [number, number, string];
  inner: InnerShadow[];
}

/** Coordinates are Figma px, centered on the body. */
interface Design {
  viewBox: [number, number, number, number];
  /** Degrees the value range spans, centered on top. */
  sweep: number;
  shadows: Shadow[];
  body: Disc;
  capShadows?: Shadow[];
  cap?: Disc;
  ring?:
    | {kind: 'arc'; r: number; width: number; track: string; fill: string}
    | {kind: 'dots'; r: number; count: number};
  /** Indicator line, as distances from the center along its angle. */
  pointer: {from: number; to: number; width: number; color: string};
}

const TILT = -29.3;
const BIG_SHADOW = {x: 10.9, y: 13.5, rx: 46.7, ry: 51.2, rotate: TILT};
const LOW_SHADOW = {x: 3.5, y: 34, rx: 57.3, ry: 51.3, rotate: -123.6};
const CAP_SHADOW = {rx: 31, ry: 29.7, rotate: TILT, blur: 11.75};

const DESIGNS = {
  arc: {
    viewBox: [-26.5, -26.5, 53, 46],
    sweep: 240,
    shadows: [
      {
        x: 4.5,
        y: 8.3,
        rx: 23.6,
        ry: 22.6,
        rotate: TILT,
        blur: 11.75,
        fill: 'fade',
        opacity: 0.6,
      },
    ],
    body: {
      r: 19,
      from: [8.6, 12.2, '#eae8e6'],
      to: [-8.6, -14.1, '#eee'],
      inner: [
        {dx: 1, dy: 2, blur: 1.45, color: '#fff', opacity: 1},
        {dx: 0, dy: -1, blur: 0.75, color: '#a1a1a1', opacity: 0.5},
      ],
    },
    ring: {kind: 'arc', r: 25.5, width: 2, track: '#d6d0c8', fill: '#fb7638'},
    pointer: {from: -1.6, to: 18.65, width: 1, color: '#1a1a1d'},
  },
  /* The dots run due west to due east, and the box is centred on the knob,
     so the end dots sit at the box's vertical middle. */
  dots: {
    viewBox: [-72, -72, 144, 144],
    sweep: 180,
    // Raised and tightened from the Figma values so the shadow fades out
    // inside the box; whatever holds the dial clips below it.
    shadows: [
      {...BIG_SHADOW, y: -2, blur: 14, fill: 'fade', opacity: 0.4},
      {...LOW_SHADOW, y: 18, blur: 11.75, fill: 'fadeMid'},
    ],
    body: {
      r: 50,
      from: [22.5, 32, '#141414'],
      to: [-22.5, -37, '#454545'],
      inner: [
        {dx: 1, dy: 1, blur: 1.1, color: '#f8f6f5', opacity: 1},
        {dx: -1, dy: -1, blur: 0.5, color: '#d0ccc9', opacity: 0.3},
      ],
    },
    capShadows: [
      {...CAP_SHADOW, x: 6.9, y: 19.8, fill: 'fade', multiply: true},
      {...CAP_SHADOW, x: 6.9, y: 19.8, fill: 'fadeDark', multiply: true},
    ],
    cap: {
      r: 25,
      from: [11.2, 15.9, '#252525'],
      to: [-11.3, -18.6, '#323131'],
      inner: [
        {dx: 1, dy: 1, blur: 0.5, color: '#fff', opacity: 0.7},
        {dx: 0, dy: -1, blur: 0.75, color: '#a1a1a1', opacity: 0.5},
      ],
    },
    ring: {kind: 'dots', r: 65, count: 9},
    pointer: {from: 25.45, to: 49.45, width: 2, color: '#f2efee'},
  },
} satisfies Record<string, Design>;

export type KnobDesign = keyof typeof DESIGNS;

const FADE_TRANSFORM = 'translate(0.516 0.6) scale(0.56 0.83)';
const FADES: Record<Fade, [number, string, number][]> = {
  fade: [
    [0, '#343434', 1],
    [1, '#fff', 0],
  ],
  fadeMid: [
    [0, '#343434', 1],
    [0.305, '#7f7f7f', 0.63],
    [1, '#fff', 0],
  ],
  fadeDark: [
    [0, '#1f1e1e', 1],
    [1, '#000', 0],
  ],
};

function arcStart(sweep: number) {
  return 180 + (360 - sweep) / 2;
}

function InnerShadowFilter({
  id,
  shadows,
}: {
  id: string;
  shadows: InnerShadow[];
}) {
  return (
    <filter id={id}>
      {shadows.map((s, i) => (
        <Fragment key={i}>
          <feOffset in="SourceAlpha" dx={s.dx} dy={s.dy} result={`o${i}`} />
          <feGaussianBlur in={`o${i}`} stdDeviation={s.blur} result={`b${i}`} />
          <feComposite
            in="SourceAlpha"
            in2={`b${i}`}
            operator="arithmetic"
            k2={1}
            k3={-1}
            result={`m${i}`}
          />
          <feFlood floodColor={s.color} floodOpacity={s.opacity} />
          <feComposite in2={`m${i}`} operator="in" result={`s${i}`} />
        </Fragment>
      ))}
      <feMerge>
        <feMergeNode in="SourceGraphic" />
        {shadows.map((_, i) => (
          <feMergeNode key={i} in={`s${i}`} />
        ))}
      </feMerge>
    </filter>
  );
}

function DiscDefs({id, disc}: {id: string; disc: Disc}) {
  const [x1, y1, c1] = disc.from;
  const [x2, y2, c2] = disc.to;
  return (
    <>
      <linearGradient
        id={id}
        gradientUnits="userSpaceOnUse"
        x1={x1}
        y1={y1}
        x2={x2}
        y2={y2}
      >
        <stop stopColor={c1} />
        <stop offset={1} stopColor={c2} />
      </linearGradient>
      <InnerShadowFilter id={`${id}-fx`} shadows={disc.inner} />
    </>
  );
}

function Shadows({
  uid,
  shadows,
  key0,
}: {
  uid: string;
  shadows: Shadow[];
  key0: string;
}) {
  return shadows.map((s, i) => {
    const m = Math.max(s.rx, s.ry) + 3 * s.blur;
    const id = `${uid}-${key0}${i}`;
    return (
      <Fragment key={i}>
        <filter
          id={id}
          filterUnits="userSpaceOnUse"
          x={s.x - m}
          y={s.y - m}
          width={2 * m}
          height={2 * m}
        >
          <feGaussianBlur stdDeviation={s.blur} />
        </filter>
        <ellipse
          cx={s.x}
          cy={s.y}
          rx={s.rx}
          ry={s.ry}
          transform={`rotate(${s.rotate} ${s.x} ${s.y})`}
          fill={`url(#${uid}-${s.fill})`}
          opacity={s.opacity}
          filter={`url(#${id})`}
          className={s.multiply ? styles.multiply : undefined}
        />
      </Fragment>
    );
  });
}

/** Everything that doesn't move with the value; never re-renders. */
const StaticLayer = memo(({uid, design}: {uid: string; design: Design}) => {
  const {ring, body, cap, sweep} = design;
  const start = arcStart(sweep);
  return (
    <svg className={styles.static} viewBox={design.viewBox.join(' ')}>
      <defs>
        {Object.entries(FADES).map(([name, stops]) => (
          <radialGradient
            key={name}
            id={`${uid}-${name}`}
            cx={0}
            cy={0}
            r={1}
            gradientTransform={FADE_TRANSFORM}
          >
            {stops.map(([offset, color, opacity]) => (
              <stop
                key={offset}
                offset={offset}
                stopColor={color}
                stopOpacity={opacity}
              />
            ))}
          </radialGradient>
        ))}
        <DiscDefs id={`${uid}-body`} disc={body} />
        {cap && <DiscDefs id={`${uid}-cap`} disc={cap} />}
        {ring?.kind === 'dots' && (
          <linearGradient id={`${uid}-rim`} x1={0.19} y1={0} x2={0.77} y2={1}>
            <stop stopColor="#dadada" />
            <stop offset={0.98} stopColor="#fff" />
          </linearGradient>
        )}
      </defs>
      <Shadows uid={uid} shadows={design.shadows} key0="sh" />
      <circle
        r={body.r}
        fill={`url(#${uid}-body)`}
        filter={`url(#${uid}-body-fx)`}
      />
      {design.capShadows && (
        <Shadows uid={uid} shadows={design.capShadows} key0="csh" />
      )}
      {cap && (
        <circle
          r={cap.r}
          fill={`url(#${uid}-cap)`}
          filter={`url(#${uid}-cap-fx)`}
        />
      )}
      {ring?.kind === 'arc' && (
        <path
          d={describeArc(0, 0, ring.r, start, start + sweep)}
          fill="none"
          stroke={ring.track}
          strokeWidth={ring.width}
          strokeLinecap="round"
        />
      )}
      {ring?.kind === 'dots' &&
        Array.from({length: ring.count}, (_, i) => {
          const p = polarToCartesian(
            0,
            0,
            ring.r,
            start + (sweep * i) / (ring.count - 1),
          );
          return (
            <Fragment key={i}>
              <circle cx={p.x} cy={p.y} r={6} fill="#d2cac5" />
              <circle
                cx={p.x}
                cy={p.y}
                r={6.5}
                fill="none"
                stroke={`url(#${uid}-rim)`}
              />
            </Fragment>
          );
        })}
    </svg>
  );
});

interface KnobDialProps {
  design: KnobDesign;
  /** Position in the range, 0 to 1. */
  normalized: number;
  handlers: ReturnType<typeof useKnobDrag>['handlers'];
  /** Called on double-click, to put the knob back to its default. */
  onReset?: () => void;
  /** Width in px; defaults to the Figma size. */
  size?: number;
  /** Fades the dial but not what's drawn over its center. */
  dimmed?: boolean;
  /** Drawn over the dial's center. Doesn't take clicks, so dragging works
   * through it. */
  children?: ReactNode;
}

/** The drawn, draggable dial alone; callers add any labels. */
export function KnobDial({
  design: name,
  normalized,
  handlers,
  onReset,
  size,
  dimmed = false,
  children,
}: KnobDialProps) {
  const uid = useId().replace(/:/g, '');
  const design: Design = DESIGNS[name];
  const {ring, pointer, sweep, viewBox} = design;
  const start = arcStart(sweep);
  const angle = start + sweep * normalized;
  const litDot =
    ring?.kind === 'dots'
      ? polarToCartesian(
          0,
          0,
          ring.r,
          start +
            (sweep * Math.round(normalized * (ring.count - 1))) /
              (ring.count - 1),
        )
      : null;

  return (
    <div
      className={`${styles.dial} ${dimmed ? styles.dimmed : ''}`}
      style={{width: size ?? viewBox[2]}}
      {...handlers}
      onDoubleClick={onReset}
    >
      <StaticLayer uid={uid} design={design} />
      <svg className={styles.moving} viewBox={design.viewBox.join(' ')}>
        {litDot && (
          <>
            <defs>
              <radialGradient id={`${uid}-lit`}>
                <stop offset={0.17} stopColor="#f38859" />
                <stop offset={0.625} stopColor="#f57037" />
              </radialGradient>
              <filter id={`${uid}-glow`} x={-1.5} y={-1.5} width={4} height={4}>
                <feDropShadow
                  stdDeviation={4}
                  floodColor="#eb6629"
                  floodOpacity={0.1}
                />
                <feDropShadow
                  dy={1}
                  stdDeviation={2}
                  floodColor="#eb6629"
                  floodOpacity={0.5}
                />
              </filter>
            </defs>
            <circle
              cx={litDot.x}
              cy={litDot.y}
              r={6}
              fill={`url(#${uid}-lit)`}
              filter={`url(#${uid}-glow)`}
            />
          </>
        )}
        {ring?.kind === 'arc' && normalized > 0.005 && (
          <path
            d={describeArc(0, 0, ring.r, start, angle)}
            fill="none"
            stroke={ring.fill}
            strokeWidth={ring.width}
            strokeLinecap="round"
          />
        )}
        <line
          y1={-pointer.from}
          y2={-pointer.to}
          stroke={pointer.color}
          strokeWidth={pointer.width}
          transform={`rotate(${angle})`}
        />
      </svg>
      {children && (
        <div
          className={styles.center}
          style={{
            left: `${(-viewBox[0] / viewBox[2]) * 100}%`,
            top: `${(-viewBox[1] / viewBox[3]) * 100}%`,
          }}
        >
          {children}
        </div>
      )}
    </div>
  );
}
