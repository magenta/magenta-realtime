import {type A2aState, useFrame} from '../hooks/useA2aState';

const fmt = (value: number | undefined, digits = 1) =>
  value === undefined ? '—' : value.toFixed(digits);

export function StatsSection({state}: {state: A2aState}) {
  const frame = useFrame();
  const caps = state.capabilities;
  return (
    <fieldset>
      <legend>Stats</legend>
      <dl>
        <dt>Frame / busy (ms)</dt>
        <dd>{`${fmt(frame?.frameMs)} / ${fmt(frame?.busyMs)}`}</dd>
        <dt>Mic backlog / output queue (ms)</dt>
        <dd>{`${fmt(frame?.micBacklogMs)} / ${fmt(frame?.outQueueMs)}`}</dd>
        <dt>Resync events / stale steps</dt>
        <dd>{`${frame?.resyncEvents ?? '—'} / ${frame?.staleSteps ?? '—'}`}</dd>
        <dt>Live input style age (frames)</dt>
        <dd>{frame?.liveStyleAgeFrames ?? '—'}</dd>
        <dt>Model capabilities</dt>
        <dd>
          {[
            `CFG: ${!!caps?.hasCfg}`,
            `DAD alpha: ${!!caps?.hasDadAlpha}`,
            `role: ${!!caps?.roleConditioning}`,
            `token output: ${!!caps?.supportsTokenOutput}`,
            `token loopback active: ${!!caps?.tokenLoopbackActive}`,
          ].join(', ')}
        </dd>
      </dl>
    </fieldset>
  );
}
