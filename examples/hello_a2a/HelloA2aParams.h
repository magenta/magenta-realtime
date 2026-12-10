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
