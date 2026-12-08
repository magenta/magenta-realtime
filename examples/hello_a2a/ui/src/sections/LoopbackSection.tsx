import {ParamSlider, ParamToggle} from '../components/ParamControls';
import {A2aParamIndex} from '../ipc';
import type {A2aState} from '../hooks/useA2aState';

export function LoopbackSection({state}: {state: A2aState}) {
  const p = state.params;
  const inputGain = state.paramSpecs?.[A2aParamIndex.LoopbackInputGain];
  const modelGain = state.paramSpecs?.[A2aParamIndex.LoopbackModelGain];
  return (
    <fieldset>
      <legend>Loopback</legend>
      <ParamToggle
        label="Loopback (feed model output back as input)"
        index={A2aParamIndex.Loopback}
        value={p[A2aParamIndex.Loopback]}
      />
      {inputGain && (
        <ParamSlider
          label="Loopback input gain"
          index={A2aParamIndex.LoopbackInputGain}
          value={p[A2aParamIndex.LoopbackInputGain]}
          min={inputGain.min}
          max={inputGain.max}
          step={inputGain.step}
        />
      )}
      {modelGain && (
        <ParamSlider
          label="Loopback model gain"
          index={A2aParamIndex.LoopbackModelGain}
          value={p[A2aParamIndex.LoopbackModelGain]}
          min={modelGain.min}
          max={modelGain.max}
          step={modelGain.step}
        />
      )}
    </fieldset>
  );
}
