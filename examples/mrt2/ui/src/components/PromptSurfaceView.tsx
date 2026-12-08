import {useState, useRef, useLayoutEffect, useEffect} from 'react';
import {
  PromptSurface,
  calculateWeights,
  ALL_SUGGESTIONS,
  type PromptNode,
  type ListenerNode,
} from '@magenta-rt/common';

const MAX_PROMPTS = 6;
const DEFAULT_SURFACE_POSITIONS = [
  {x: 0.2, y: 0.2},
  {x: 0.8, y: 0.2},
  {x: 0.5, y: 0.8},
  {x: 0.5, y: 0.5},
  {x: 0.5, y: 0.5},
  {x: 0.5, y: 0.5},
];
const DEFAULT_CURSOR = {x: 0.5, y: 0.5};

export interface PromptSurfaceState {
  surfacePositions: Array<{x: number; y: number}>;
  cursorPos: {x: number; y: number};
}

interface PromptSurfaceViewProps {
  prompts: Array<{
    text: string;
    weight: number;
    isAudio?: boolean;
    colorIndex: number;
  }>;
  surfaceState?: PromptSurfaceState;
  onSurfaceStateChange?: (state: PromptSurfaceState) => void;
  onWeightsChange: (weights: number[]) => void;
  onAddPrompt: (text: string, pos: {x: number; y: number}) => void;
  onDeletePrompt: (index: number) => void;
  onPromptTextChange: (index: number, text: string) => void;
  isPlaying: boolean;
  visible: boolean;
  loadingIndices?: Set<number>;
  statusColors?: number[];
}

export function PromptSurfaceView({
  prompts,
  surfaceState,
  onSurfaceStateChange,
  onWeightsChange,
  onAddPrompt,
  onDeletePrompt,
  onPromptTextChange,
  isPlaying,
  visible,
  loadingIndices,
  statusColors,
}: PromptSurfaceViewProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [stageSize, setStageSize] = useState({w: 340, h: 275});
  const [selectedBallId, setSelectedBallId] = useState<number | null>(null);

  const [surfacePositions, setSurfacePositions] = useState<
    Array<{x: number; y: number}>
  >(surfaceState?.surfacePositions ?? DEFAULT_SURFACE_POSITIONS);
  const [cursorPos, setCursorPos] = useState<{x: number; y: number}>(
    surfaceState?.cursorPos ?? DEFAULT_CURSOR,
  );

  // Sync external surface state updates (e.g. from native snapshot)
  useEffect(() => {
    if (surfaceState?.surfacePositions) {
      setSurfacePositions(surfaceState.surfacePositions);
    }
    if (surfaceState?.cursorPos) {
      setCursorPos(surfaceState.cursorPos);
    }
  }, [surfaceState]);

  useLayoutEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const measure = () => {
      const {width, height} = el.getBoundingClientRect();
      if (width > 0 && height > 0) {
        setStageSize({w: Math.round(width), h: Math.round(height)});
      }
    };

    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [visible]);

  const activeNodes: PromptNode[] = prompts.map((p, i) => {
    const pos = surfacePositions[i] ?? {x: 0.5, y: 0.5};
    return {
      id: i,
      x: pos.x * stageSize.w,
      y: (1.0 - pos.y) * stageSize.h,
      label: p.text,
      colorIndex: p.colorIndex,
      isAudio: p.isAudio,
      loading: statusColors?.[i] === 1 || loadingIndices?.has(i),
    };
  });

  const listenerNode: ListenerNode = {
    x: cursorPos.x * stageSize.w,
    y: (1.0 - cursorPos.y) * stageSize.h,
  };

  const computeAndNotifyWeights = (
    nodes: PromptNode[],
    listener: ListenerNode,
  ) => {
    const weights = calculateWeights(listener, nodes);
    onWeightsChange(weights);
  };

  const handlePromptMove = (id: number, x_pixel: number, y_pixel: number) => {
    const x_norm = x_pixel / stageSize.w;
    const y_norm = 1.0 - y_pixel / stageSize.h;
    const nextPositions = [...surfacePositions];
    nextPositions[id] = {x: x_norm, y: y_norm};
    setSurfacePositions(nextPositions);
    onSurfaceStateChange?.({surfacePositions: nextPositions, cursorPos});

    const updatedNodes = activeNodes.map((n, i) =>
      i === id ? {...n, x: x_pixel, y: y_pixel} : n,
    );
    computeAndNotifyWeights(updatedNodes, listenerNode);
  };

  const handleListenerMove = (x_pixel: number, y_pixel: number) => {
    const x_norm = x_pixel / stageSize.w;
    const y_norm = 1.0 - y_pixel / stageSize.h;
    const nextCursor = {x: x_norm, y: y_norm};
    setCursorPos(nextCursor);
    onSurfaceStateChange?.({surfacePositions, cursorPos: nextCursor});

    const updatedListener = {x: x_pixel, y: y_pixel};
    computeAndNotifyWeights(activeNodes, updatedListener);
  };

  const handleNodeAdded = (x_pixel: number, y_pixel: number) => {
    if (prompts.length >= MAX_PROMPTS) return;
    const x_norm = x_pixel / stageSize.w;
    const y_norm = 1.0 - y_pixel / stageSize.h;

    const randomIdx = Math.floor(Math.random() * ALL_SUGGESTIONS.length);
    const suggestedText = ALL_SUGGESTIONS[randomIdx];

    const nextPositions = [...surfacePositions];
    nextPositions[prompts.length] = {x: x_norm, y: y_norm};
    setSurfacePositions(nextPositions);
    onSurfaceStateChange?.({surfacePositions: nextPositions, cursorPos});
    onAddPrompt(suggestedText, {x: x_norm, y: y_norm});
  };

  const handleNodeDeleted = (id: number) => {
    const nextPositions = [...surfacePositions];
    nextPositions.splice(id, 1);
    setSurfacePositions(nextPositions);
    onSurfaceStateChange?.({surfacePositions: nextPositions, cursorPos});
    onDeletePrompt(id);
  };

  return (
    <div
      ref={containerRef}
      style={{
        width: '100%',
        height: '100%',
        background: 'transparent',
        position: 'relative',
        display: visible ? 'block' : 'none',
      }}
    >
      <PromptSurface
        prompts={activeNodes}
        listener={listenerNode}
        selectedBallId={selectedBallId}
        onPromptMove={handlePromptMove}
        onListenerMove={handleListenerMove}
        onBallSelect={setSelectedBallId}
        onPromptAdd={handleNodeAdded}
        onPromptTextChange={onPromptTextChange}
        onPromptDelete={handleNodeDeleted}
        physicsSpeed={0}
        onFirstThrow={() => {}}
        isPlaying={isPlaying}
        audioLevel={0}
        physicsEnabled={false}
        active={visible}
        promptRadius={15}
        listenerRadius={15}
        labelFontSize={11}
        labelMaxWidth="150px"
      />
    </div>
  );
}
