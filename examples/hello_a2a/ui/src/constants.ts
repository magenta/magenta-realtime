/**
 * Param ranges and defaults come from native as `paramSpecs` (`kParamSpecs`
 * in HelloA2aController.mm; defaults are the Processor's initial values in
 * HelloA2aProcessor.h).
 */

// Audio I/O

/** Input peak range, in dB, the model works best with. Marked on the input meter. */
export const TARGET_INPUT_DB = {min: -18, max: -6};

/** One model frame: 1920 samples at 48 kHz (native `kFrameSamples`). */
export const FRAME_MS = 40;

/**
 * When to suggest a Mono channel mode: one channel stays below `silentPeak`
 * for `frames` frames while the other carries signal.
 */
export const MONO_DETECTION = {
  silentPeak: 0.005,
  frames: 75, // ~3 s at 40 ms per frame
};

// Calibration

/** Tuning for the microphone sweep, sent with `startCalibration`. */
export interface MicCalibrationOptions {
  warmstartMs: number;
  minSharpness: number;
  fullModelPipeline: boolean;
}

/** Starting values; the dev drawer can change them per session. */
export const DEFAULT_MIC_CALIBRATION: MicCalibrationOptions = {
  warmstartMs: 1000,
  minSharpness: 2,
  fullModelPipeline: false,
};

/** Role names as native knows them, in the order the UI shows them. */
export const ROLES = [
  {role: 'drums', label: 'Drums'},
  {role: 'bass', label: 'Bass'},
  {role: 'other', label: 'Other'},
];
