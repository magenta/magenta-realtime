import {useEffect, useState} from 'react';
import {postA2aMessage} from '../ipc';
import type {A2aState} from '../hooks/useA2aState';

/** Settings the processor reads at load time; applying them restarts it. */
export function EngineSettingsSection({state}: {state: A2aState}) {
  const settings = state.settings;
  const [virtualCapacity, setVirtualCapacity] = useState(6144);
  const [loopbackGain, setLoopbackGain] = useState(1.25);
  const [loopbackTokens, setLoopbackTokens] = useState(false);

  useEffect(() => {
    if (!settings) return;
    setVirtualCapacity(settings.virtualCapacity);
    setLoopbackGain(settings.loopbackGain);
    setLoopbackTokens(settings.loopbackTokens);
  }, [
    settings?.virtualCapacity,
    settings?.loopbackGain,
    settings?.loopbackTokens,
  ]);

  const disabled = !settings?.modelName || state.isLoading;

  const apply = () =>
    postA2aMessage({
      type: 'setSettings',
      virtualCapacity,
      loopbackGain,
      loopbackTokens,
    });

  return (
    <fieldset>
      <legend>Engine settings</legend>
      <form onSubmit={e => e.preventDefault()}>
        <label>
          Virtual capacity (samples)
          <input
            type="number"
            step={1}
            value={virtualCapacity}
            onChange={e => setVirtualCapacity(Number(e.target.value))}
          />
        </label>
        <label>
          Loopback gain
          <input
            type="number"
            step={0.01}
            value={loopbackGain}
            onChange={e => setLoopbackGain(Number(e.target.value))}
          />
        </label>
        <label>
          <input
            type="checkbox"
            checked={loopbackTokens}
            disabled={!state.capabilities?.supportsTokenOutput}
            onChange={e => setLoopbackTokens(e.target.checked)}
          />
          Loopback tokens (model must output tokens)
        </label>
        <button type="button" disabled={disabled} onClick={apply}>
          Apply (restarts the engine)
        </button>
      </form>
    </fieldset>
  );
}
