import {MirrorKnob} from '../components/MirrorKnob';
import {A2aParamIndex, postA2aMessage} from '../ipc';
import {type A2aState} from '../hooks/useA2aState';
import {MidiLearnable} from '../midi/MidiLearnable';

/**
 * The position (0 prompt, 1 input) Coarse and Fine Style amount to: their
 * average, from -1 (prompt) to 1 (input).
 */
const mirrorPosition = (coarse: number, fine: number) =>
  (coarse + fine + 2) / 4;

/**
 * Between the prompt alone and the input alone. Native decides what that
 * steers (see `mirrorGuided`); this only shows it and sends `setMirror`.
 */
export function MirrorSection({state}: {state: A2aState}) {
  const {params, paramSpecs} = state;
  const live = paramSpecs?.[A2aParamIndex.LiveInputStyle];
  const coarse = paramSpecs?.[A2aParamIndex.CoarseStyle];
  const fine = paramSpecs?.[A2aParamIndex.FineStyle];
  if (!live || !coarse || !fine) return null;
  const guided = !!state.mirrorGuided;
  const value = guided
    ? mirrorPosition(
        params[A2aParamIndex.CoarseStyle] ?? coarse.default,
        params[A2aParamIndex.FineStyle] ?? fine.default,
      )
    : (params[A2aParamIndex.LiveInputStyle] ?? live.default);
  const resetTo = guided
    ? mirrorPosition(coarse.default, fine.default)
    : live.default;
  const setMirror = (v: number) =>
    postA2aMessage({type: 'setMirror', value: v});
  return (
    <MidiLearnable id="mirror">
      <MirrorKnob
        value={value}
        min={0}
        max={1}
        step={0.01}
        onChange={setMirror}
        onReset={() => setMirror(resetTo)}
        disabled={!guided && !state.currentPrompt}
        size={100}
      />
    </MidiLearnable>
  );
}
