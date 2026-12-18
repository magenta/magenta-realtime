#pragma once
#import <AudioToolbox/AudioToolbox.h>
#import "HelloA2aAudioIO.h"
#include <atomic>
#include <cstdint>
#include <vector>
#include "HelloA2aProcessor.h"

/// Hello A2A's audio I/O when an Audio Unit host owns the audio. The AU's
/// render block calls `render`, which does what HelloA2aAudioIO's engines do
/// for devices: the host's input goes into the processor's mic rings, and the
/// output rings go back out to the host, resampled to and from 48 kHz.
///
/// The controller drives it through `HelloA2aHostAudioIO`, which conforms to
/// `@protocol HelloA2aAudioIO` and wraps this instance directly.
class HelloA2aHostAudio {
public:
    explicit HelloA2aHostAudio(hello_a2a::HelloA2aProcessor* processor);
    ~HelloA2aHostAudio();
    HelloA2aHostAudio(const HelloA2aHostAudio&) = delete;
    HelloA2aHostAudio& operator=(const HelloA2aHostAudio&) = delete;

    hello_a2a::HelloA2aProcessor* processor() const { return processor_; }

    // ─── Render resources: never concurrent with `render` ────────────────────
    bool allocate(double sample_rate, int input_channels, int output_channels, int max_frames);
    void deallocate();

    // ─── Render thread ───────────────────────────────────────────────────────
    /// Standard (deinterleaved float) buffers at the allocated rate. `input`
    /// is null when nothing is connected. Returns false when it wrote silence.
    bool render(const AudioBufferList* input, AudioBufferList* output, UInt32 frames);
    void set_transport_moving(bool moving) {
        transport_moving.store(moving, std::memory_order_relaxed);
        transport_known.store(true, std::memory_order_relaxed);
    }

    // ─── Shared with the main thread ─────────────────────────────────────────
    // Set by `HelloA2aHostAudioIO`: whether output plays the rings and input
    // feeds them, as CoreAudio engines running would.
    std::atomic<bool> output_running{false};
    std::atomic<bool> input_feeding{false};
    std::atomic<bool> reset_input_converter{false};
    std::atomic<bool> reset_output_converter{false};
    // Set by render: the selected input channels' peaks since last taken,
    // the host's buffer size, and its transport.
    std::atomic<float> input_peak_l{0.0f};
    std::atomic<float> input_peak_r{0.0f};
    std::atomic<int> buffer_frames{0};
    std::atomic<bool> transport_moving{false};
    std::atomic<bool> transport_known{false};
    // Set by allocate. The generation counts format changes.
    std::atomic<double> sample_rate{48000.0};
    std::atomic<int> input_channels{2};
    std::atomic<int> output_channels{2};
    std::atomic<uint32_t> format_generation{0};

private:
    void write_input(const float* in_l, const float* in_r, UInt32 frames, bool calibrating);
    void fill_output(float* out_l, float* out_r, UInt32 frames);
    static OSStatus supply_input(AudioConverterRef converter, UInt32* packets, AudioBufferList* data,
                                 AudioStreamPacketDescription** descriptions, void* user);
    static OSStatus supply_output(AudioConverterRef converter, UInt32* packets, AudioBufferList* data,
                                  AudioStreamPacketDescription** descriptions, void* user);

    hello_a2a::HelloA2aProcessor* processor_;
    UInt32 max_frames_ = 0;
    // Null when the host runs at 48 kHz.
    AudioConverterRef in_converter_ = nullptr;
    AudioConverterRef out_converter_ = nullptr;
    // 48 kHz audio on its way into the mic rings and out of the output rings.
    std::vector<float> in48_l_, in48_r_, out48_l_, out48_r_;
    // Host-rate output for a mono bus, mixed down after.
    std::vector<float> host_l_, host_r_;
    std::vector<uint8_t> in48_list_, out_list_;
    // The current render call's, for the converters' callbacks.
    uint64_t now_ns_ = 0;
    const float* supply_l_ = nullptr;
    const float* supply_r_ = nullptr;
    UInt32 supply_frames_ = 0;
    UInt32 supplied_ = 0;
};

/// `HelloA2aAudioIO` implementation backed by `HelloA2aHostAudio`, exposing
/// the host's track as the single input and output.
@interface HelloA2aHostAudioIO : NSObject <HelloA2aAudioIO>

- (instancetype)initWithHostAudio:(HelloA2aHostAudio*)hostAudio;

@end
