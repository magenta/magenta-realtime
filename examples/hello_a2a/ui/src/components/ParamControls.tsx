import type {A2aParamIndex} from '../ipc';
import {sendParam} from '../hooks/useA2aState';

/**
 * Params are 32-bit floats natively, so 0.1 arrives as 0.10000000149011612.
 * Round to the precision of the control's step for display.
 */
function roundToStep(value: number, step: number): number {
  const decimals = (String(step).split('.')[1] ?? '').length;
  return Number(value.toFixed(decimals));
}

interface ParamNumberProps {
  label: string;
  index: A2aParamIndex;
  value: number | undefined;
  step?: number;
  disabled?: boolean;
}

export function ParamNumber({
  label,
  index,
  value,
  step = 1,
  disabled,
}: ParamNumberProps) {
  return (
    <label>
      {label}
      <input
        type="number"
        step={step}
        value={value === undefined ? '' : roundToStep(value, step)}
        disabled={disabled}
        onChange={e => sendParam(index, Number(e.target.value))}
      />
    </label>
  );
}

interface ParamSliderProps {
  label: string;
  index: A2aParamIndex;
  value: number | undefined;
  min: number;
  max: number;
  step: number;
  disabled?: boolean;
}

export function ParamSlider({
  label,
  index,
  value,
  min,
  max,
  step,
  disabled,
}: ParamSliderProps) {
  return (
    <label>
      {label}
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value ?? min}
        disabled={disabled}
        onChange={e => sendParam(index, Number(e.target.value))}
      />
      <output>{value?.toFixed(step < 1 ? 2 : 0) ?? '—'}</output>
    </label>
  );
}

interface ParamToggleProps {
  label: string;
  index: A2aParamIndex;
  value: number | undefined;
  disabled?: boolean;
}

export function ParamToggle({label, index, value, disabled}: ParamToggleProps) {
  return (
    <label>
      <input
        type="checkbox"
        checked={!!value}
        disabled={disabled}
        onChange={e => sendParam(index, e.target.checked ? 1 : 0)}
      />
      {label}
    </label>
  );
}

interface ParamSelectProps {
  label: string;
  index: A2aParamIndex;
  value: number | undefined;
  options: {value: number; label: string}[];
  disabled?: boolean;
}

export function ParamSelect({
  label,
  index,
  value,
  options,
  disabled,
}: ParamSelectProps) {
  return (
    <label>
      {label}
      <select
        value={value ?? ''}
        disabled={disabled}
        onChange={e => sendParam(index, Number(e.target.value))}
      >
        {options.map(o => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}
