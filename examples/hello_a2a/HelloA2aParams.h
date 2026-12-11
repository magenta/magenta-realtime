#pragma once

/// Parameter addresses for `{type: 'param', index, value}` messages.
/// Mirrored in `ui/src/ipc.ts` as `A2aParamIndex`.
///
/// Params with an MRT2 equivalent use its `MagentaParamAddress` number;
/// A2A-only params start at 49, above the highest MRT2 address (48).
///
/// Volume is A2A-only even though MRT2 has one (5): MRT2's volume is in dB,
/// A2A's is the Processor's linear gain. Sharing 5 would give one address two
/// units; converting would add a dB layer the Processor doesn't need.
typedef NS_ENUM(int, A2aParamIndex) {
    A2aParamTemperature         = 0,
    A2aParamTopK                = 1,
    A2aParamCfgMusicCoCa        = 3,
    A2aParamCfgAudio            = 49,
    A2aParamCfgRole             = 50,
    A2aParamIoOffsetFrames      = 51,
    A2aParamLoopback            = 52,
    A2aParamLoopbackModelGain   = 53,
    A2aParamInputChannelMode    = 54,
    A2aParamLoopbackInputGain   = 55,
    A2aParamDadAlpha            = 56,
    A2aParamTargetRole          = 57,
    A2aParamForceSilence        = 58,
    A2aParamStyleVariant        = 59,
    A2aParamStyleSubVariant     = 60,
    A2aParamStyleSubSubVariant  = 61,
    A2aParamStyleResolution     = 62,
    A2aParamVolume              = 63,
    // 64 was SyncAudioPrompt, replaced by LiveInputStyle.
    A2aParamUseMusicCoCaMapper  = 65,
    A2aParamSilenceCountdownSec = 66,
    A2aParamInputGainDb         = 67,
    A2aParamOutputGainDb        = 68,
    A2aParamAutoIncrementVariant       = 69,
    A2aParamAutoIncrementSubVariant    = 70,
    A2aParamAutoIncrementSubSubVariant = 71,
    A2aParamAutoIncrementIntervalSec   = 72,
    A2aParamLiveInputStyle      = 73,
    A2aParamCoarseStyle         = 74,
    A2aParamFineStyle           = 75,
    A2aParamCoarseFineCutoff    = 76,
    A2aParamMirrorObeysRole     = 78,
    A2aParamMirrorMode          = 79,
    A2aParamStyleLinked         = 80,
};

#ifdef __cplusplus

#include <string_view>

/// Ceiling for the I/O offset everywhere it is set.
inline constexpr float kA2aMaxIoOffsetFrames = 6.0f;

/// The params the UI shows as controls, which the plugin's AU parameters for
/// them share. The UI reads them from `paramSpecs`, with each param's
/// default; `applyParam` clamps to them. Defaults are the Processor's
/// initial values (`_defaultParams`). Doubles, since a float step like 0.1
/// reaches the UI as 0.10000000149.
///
/// The UI labels a MIDI-mappable control and shows its value as here, and the
/// plugin names and shows its AU parameter the same, so the two change
/// together.
struct A2aParamSpec {
    A2aParamIndex index;
    double min, max, step;
    const char* label = "";
    /// Shown after the value.
    const char* unit = "";
    /// The control shows its position as 0–100% rather than its value.
    bool percent = false;
};

inline constexpr A2aParamSpec kA2aParamSpecs[] = {
    {A2aParamTemperature, 0.0, 3.0, 0.01, "Temperature"},
    {A2aParamTopK, 1.0, 1024.0, 1.0, "Top-K"},
    {A2aParamDadAlpha, 0.8, 1.0, 0.001, "Coherence", "", true},
    {A2aParamCfgMusicCoCa, -1.0, 4.0, 0.1, "Style strength", "", true},
    {A2aParamCfgAudio, 0.0, 2.0, 0.1, "Input strength", "", true},
    {A2aParamCfgRole, -1.0, 4.0, 0.1, "Role strength", "", true},
    // Mirror's, whichever params it sets.
    {A2aParamLiveInputStyle, 0.0, 1.0, 0.01, "Mirror"},
    {A2aParamCoarseStyle, -1.0, 1.0, 0.01, "Coarse Style", "", true},
    {A2aParamFineStyle, -1.0, 1.0, 0.01, "Fine Style", "", true},
    {A2aParamCoarseFineCutoff, 0.0, 12.0, 1.0},
    {A2aParamInputGainDb, -24.0, 24.0, 0.5, "Input gain", "dB"},
    {A2aParamOutputGainDb, -24.0, 24.0, 0.5, "Output gain", "dB"},
    // Steps by 1 ms: a frame is 40 ms.
    {A2aParamIoOffsetFrames, 0.0, kA2aMaxIoOffsetFrames, 1.0 / 40.0},
    {A2aParamStyleResolution, 0.0, 12.0, 1.0},
    {A2aParamLoopbackModelGain, 0.0, 1.25, 0.01},
    {A2aParamLoopbackInputGain, 0.0, 1.25, 0.01},
};

/// The spec for `index`, or null for a param that isn't a control.
inline constexpr const A2aParamSpec* A2aParamSpecFor(int index) {
    for (const A2aParamSpec& spec : kA2aParamSpecs) {
        if (spec.index == index) return &spec;
    }
    return nullptr;
}

/// Labels for the MIDI-mappable controls that aren't params, by their MIDI
/// target ID (`ui/src/midi/midiTargets.ts`). The UI reads them from
/// `controlLabels`, and the plugin names its AU parameters after them.
struct A2aControlLabel {
    const char* id;
    const char* label;
};

inline constexpr A2aControlLabel kA2aControlLabels[] = {
    {"play", "Play"},
    {"reset", "Reset"},
    {"role:auto", "Auto"},
    {"role:drums", "Drums"},
    {"role:bass", "Bass"},
    {"role:other", "Other"},
};

/// The label for the control with MIDI target ID `id`, or null.
inline constexpr const char* A2aControlLabelFor(std::string_view id) {
    for (const A2aControlLabel& control : kA2aControlLabels) {
        if (id == control.id) return control.label;
    }
    return nullptr;
}

// Mirror and the Style knobs, as the UI shows them (mirrored in `ui/src/ipc.ts`).
// Coarse and Fine Style run from -1 (the prompt) to 1 (the input).

/// Mirror's position, 0 the prompt to 1 the input, while it sets Coarse and
/// Fine Style: their average.
inline constexpr double A2aMirrorPosition(double coarse, double fine) {
    return (coarse + fine + 2.0) / 4.0;
}

/// The Coarse and Fine Style a Mirror position sets.
inline constexpr double A2aMirrorToStyle(double position) {
    return 2.0 * position - 1.0;
}

/// A Style knob shows Coarse or Fine Style as 1 (the prompt) to 0 (the input).
inline constexpr double A2aStyleToKnob(double style) {
    return (1.0 - style) / 2.0;
}

inline constexpr double A2aKnobToStyle(double knob) {
    return 1.0 - 2.0 * knob;
}

#endif
