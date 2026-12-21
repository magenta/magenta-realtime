import type {MidiEvent} from '../ipc';

/** Samples one message identity during learn; only the last absolute sample
 * is applied. Relative samples are replayed after classification. */
export function detectMidiMode(
  samples: MidiEvent[],
): 'absolute' | 'relative' | undefined {
  if (samples.some(e => !isRelativeValue(e.value))) return 'absolute';
  return samples.length >= 3 ? 'relative' : undefined;
}

/** Relative-velocity evidence, including documented accelerated Twister steps.
 * Absolute controllers can send the same values; the A/R badge corrects guesses. */
export const isRelativeValue = (value: number) =>
  Number.isInteger(value) && value >= 47 && value <= 81 && value !== 64;

/** Decode a signed, centered 7-bit relative encoder value, including acceleration. */
export const isRelativeStep = (value: number) =>
  Number.isInteger(value) && value >= 0 && value <= 127 && value !== 64;

/** Recognize only the Twister's documented default system-channel messages. */
export const isTwisterBankNotice = (event: MidiEvent) =>
  event.type === 'cc' &&
  event.channel === 3 &&
  event.number < 8 &&
  (event.value === 0 || event.value === 127) &&
  !!event.sourceName?.toLowerCase().includes('midi fighter twister');
