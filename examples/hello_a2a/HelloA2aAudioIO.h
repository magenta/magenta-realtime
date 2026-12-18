#pragma once
#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#include "HelloA2aProcessor.h"

#ifdef __cplusplus
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace hello_a2a::audio {

struct ChannelPair {
    int left;
    int right;
};

/// Channel selection protocol shared by CoreAudio device I/O and the AUv3 host:
///   0: Stereo 1+2   <0: stereo pair starting at -mode (1-based)
///   >0: mono channel (1-based)
/// Selections past `totalChannels` fall back to channel 1 rather than silence.
inline ChannelPair selectInputChannels(int mode, int totalChannels) {
    if (mode == 0) mode = -1;
    int chL = mode < 0 ? -mode - 1 : mode - 1;
    int chR = mode < 0 ? chL + 1 : chL;
    if (chL >= totalChannels) chL = 0;
    if (chR >= totalChannels) chR = chL;
    return {chL, chR};
}

inline float bufferPeak(const float* samples, uint32_t frames, int stride = 1) {
    float peak = 0.0f;
    for (uint32_t i = 0; i < frames; ++i) {
        peak = std::max(peak, std::fabs(samples[i * stride]));
    }
    return peak;
}

inline void raisePeak(std::atomic<float>& peak, float value) {
    float current = peak.load(std::memory_order_relaxed);
    while (value > current &&
           !peak.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
    }
}

/// Applies master volume and output gain to stereo (or mono) output buffers.
/// With file input, the left channel carries the dry file and skips output gain.
inline void applyOutputGain(HelloA2aProcessor& processor, float* outL, float* outR, uint32_t frames) {
    float volume = processor.volume().load();
    float modelVol = volume * std::pow(10.0f, processor.output_gain_db().load() / 20.0f);
    float leftVol = processor.file_output().load() ? volume : modelVol;
    if (outL && leftVol != 1.0f) {
        for (uint32_t i = 0; i < frames; ++i) outL[i] *= leftVol;
    }
    if (outR && outR != outL && modelVol != 1.0f) {
        for (uint32_t i = 0; i < frames; ++i) outR[i] *= modelVol;
    }
}

}  // namespace hello_a2a::audio
#endif

/// Duplex audio I/O contract for hello_a2a: implemented by CoreAudio device I/O
/// in the standalone app (`HelloA2aAudioIO`) and by the DAW render bridge in
/// the AUv3 plugin (`HelloA2aHostAudioIO`).
@protocol HelloA2aAudioIO <NSObject>

/// Devices (CoreAudio UIDs) to bind before `setupWithError:` builds the
/// graphs, so each chain is built once against the right device. A device
/// that isn't connected falls back to the system default.
@property (nonatomic, copy) NSString* preferredInputUID;
@property (nonatomic, copy) NSString* preferredOutputUID;

/// Builds both audio graphs. Starts them unless the processor is paused.
- (BOOL)setupWithError:(NSError**)error;
@property (nonatomic, readonly) BOOL isSetUp;

/// Starts output, and input unless the processor reads from a file.
- (void)start;
- (void)pause;
/// Removes observers and stops both engines. Call before tearing down the processor.
- (void)stop;

- (BOOL)startOutputWithError:(NSError**)error;
- (BOOL)startInputWithError:(NSError**)error;
@property (nonatomic, readonly) BOOL isOutputRunning;
@property (nonatomic, readonly) BOOL isInputRunning;
@property (nonatomic, readonly) BOOL isInputConfigured;

/// Drops the resampler's fractional remainder on the next active buffer.
- (void)resetInputConverter;

/// Highest absolute sample per selected input channel since the last call.
/// Returns NO when no usable input is running.
- (BOOL)takeInputPeakLeft:(float*)left right:(float*)right;

/// Whether live input needs the user's microphone permission: a CoreAudio
/// device does; a plugin's track doesn't. Calibration checks it first.
@property (nonatomic, readonly) BOOL requiresMicPermission;

// ─── Devices ─────────────────────────────────────────────────────────────────
/// Called on the main queue whenever the device list, system default, or
/// engine configuration changes so the UI can refresh its device state.
@property (nonatomic, copy) void (^devicesChangedHandler)(void);

/// Each entry: {id, name, channels, selected}.
- (NSArray<NSDictionary*>*)inputDevices;
- (NSArray<NSDictionary*>*)outputDevices;
- (void)setInputDevice:(AudioDeviceID)deviceID;
- (void)setOutputDevice:(AudioDeviceID)deviceID;
/// CoreAudio UID of the current device: stable across replugs and reboots,
/// unlike `AudioDeviceID`.
- (NSString*)currentDeviceUID:(BOOL)input;
/// The current device, or the saved one (else the system default) before
/// the engines exist.
- (AudioDeviceID)currentDevice:(BOOL)input;

// ─── Buffer size & latency ───────────────────────────────────────────────────
/// The device's own I/O buffer size (frames); the app never changes it.
- (int)bufferSize;

/// I/O path latency from the CoreAudio device query (an under-report; the
/// calibration measures the remainder).
@property (nonatomic, readonly) double inLatencyMs;
@property (nonatomic, readonly) double outLatencyMs;
- (void)updateHardwareLatency;

@end

/// CoreAudio device I/O for the standalone app: an output engine that plays
/// the processor's rings, an input engine that resamples the mic into them,
/// device selection, and reported I/O latency.
@interface HelloA2aAudioIO : NSObject <HelloA2aAudioIO>

- (instancetype)initWithProcessor:(hello_a2a::HelloA2aProcessor*)processor;

@end
