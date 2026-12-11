#import "HelloA2aAudioIO.h"
#include "HelloA2aHostAudio.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <thread>
#include <time.h>  // clock_gettime_nsec_np
#include <unordered_map>

using hello_a2a::HelloA2aProcessor;

namespace {

constexpr double kProcessorRate = 48000.0;

// What `supply_input` returns once the host's buffer is used up, so
// AudioConverterFillComplexBuffer hands back what it converted and keeps its
// state for the next buffer instead of treating the stream as ended.
constexpr OSStatus kInputUsedUp = 'used';

// The longest an offline render waits for the model to produce a buffer.
constexpr auto kOfflineWait = std::chrono::seconds(2);

std::mutex gRegistryMutex;
std::unordered_map<HelloA2aProcessor*, HelloA2aHostAudio*> gRegistry;

AudioStreamBasicDescription stereoFloat(double rate) {
    AudioStreamBasicDescription format = {};
    format.mSampleRate = rate;
    format.mFormatID = kAudioFormatLinearPCM;
    format.mFormatFlags = static_cast<AudioFormatFlags>(kAudioFormatFlagsNativeFloatPacked) | kAudioFormatFlagIsNonInterleaved;
    format.mBytesPerPacket = sizeof(float);
    format.mFramesPerPacket = 1;
    format.mBytesPerFrame = sizeof(float);
    format.mChannelsPerFrame = 2;
    format.mBitsPerChannel = 32;
    return format;
}

void setStereoList(std::vector<uint8_t>& storage, float* left, float* right, UInt32 frames) {
    auto* list = reinterpret_cast<AudioBufferList*>(storage.data());
    list->mNumberBuffers = 2;
    list->mBuffers[0] = {1, static_cast<UInt32>(frames * sizeof(float)), left};
    list->mBuffers[1] = {1, static_cast<UInt32>(frames * sizeof(float)), right};
}

float peakOf(const float* samples, UInt32 frames) {
    float peak = 0.0f;
    for (UInt32 i = 0; i < frames; ++i) peak = std::max(peak, std::fabs(samples[i]));
    return peak;
}

void raiseTo(std::atomic<float>& peak, float value) {
    float current = peak.load(std::memory_order_relaxed);
    while (value > current &&
           !peak.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
    }
}

}  // namespace

// ─── HelloA2aHostAudio ───────────────────────────────────────────────────────

HelloA2aHostAudio::HelloA2aHostAudio(HelloA2aProcessor* processor) : processor_(processor) {
    std::lock_guard<std::mutex> lock(gRegistryMutex);
    gRegistry[processor] = this;
}

HelloA2aHostAudio::~HelloA2aHostAudio() {
    deallocate();
    std::lock_guard<std::mutex> lock(gRegistryMutex);
    auto it = gRegistry.find(processor_);
    if (it != gRegistry.end() && it->second == this) gRegistry.erase(it);
}

HelloA2aHostAudio* HelloA2aHostAudio::forProcessor(HelloA2aProcessor* processor) {
    std::lock_guard<std::mutex> lock(gRegistryMutex);
    auto it = gRegistry.find(processor);
    return it != gRegistry.end() ? it->second : nullptr;
}

bool HelloA2aHostAudio::allocate(double rate, int in_channels, int out_channels, int max_frames) {
    deallocate();
    max_frames_ = static_cast<UInt32>(max_frames);
    host_l_.assign(max_frames_, 0.0f);
    host_r_.assign(max_frames_, 0.0f);
    in48_list_.assign(offsetof(AudioBufferList, mBuffers) + 2 * sizeof(AudioBuffer), 0);
    out_list_.assign(in48_list_.size(), 0);

    // Everything past here is a 48 kHz app (see HelloA2aAudioIO.mm), so other
    // host rates are converted both ways.
    if (std::fabs(rate - kProcessorRate) > 0.5) {
        // A whole host buffer at 48 kHz, plus the converters' slack.
        size_t capacity = static_cast<size_t>(std::ceil(max_frames_ * kProcessorRate / rate)) + 64;
        in48_l_.assign(capacity, 0.0f);
        in48_r_.assign(capacity, 0.0f);
        out48_l_.assign(capacity, 0.0f);
        out48_r_.assign(capacity, 0.0f);
        AudioStreamBasicDescription host = stereoFloat(rate);
        AudioStreamBasicDescription model = stereoFloat(kProcessorRate);
        if (AudioConverterNew(&host, &model, &in_converter_) != noErr ||
            AudioConverterNew(&model, &host, &out_converter_) != noErr) {
            NSLog(@"[hello_a2a_au] Couldn't make the %.0f Hz <-> 48000 Hz converters.", rate);
            deallocate();
            return false;
        }
        // The quality HelloA2aAudioIO's input converter uses.
        UInt32 quality = kAudioConverterQuality_Medium;
        AudioConverterSetProperty(in_converter_, kAudioConverterSampleRateConverterQuality, sizeof(quality), &quality);
        AudioConverterSetProperty(out_converter_, kAudioConverterSampleRateConverterQuality, sizeof(quality), &quality);
        NSLog(@"[hello_a2a_au] Resampling %.0f Hz <-> 48000 Hz.", rate);
    }

    sample_rate.store(rate);
    input_channels.store(in_channels);
    output_channels.store(out_channels);
    format_generation.fetch_add(1);
    return true;
}

void HelloA2aHostAudio::deallocate() {
    if (in_converter_) {
        AudioConverterDispose(in_converter_);
        in_converter_ = nullptr;
    }
    if (out_converter_) {
        AudioConverterDispose(out_converter_);
        out_converter_ = nullptr;
    }
    max_frames_ = 0;
}

bool HelloA2aHostAudio::render(const AudioBufferList* input, AudioBufferList* output, UInt32 frames, bool offline) {
    frames = std::min(frames, max_frames_);
    // Callback execution time, which the calibration needs for both its
    // playback and capture hooks (see CalibrationEngine::render_playback).
    now_ns_ = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    offline_ = offline;
    buffer_frames.store(static_cast<int>(frames), std::memory_order_relaxed);

    if (input && input->mNumberBuffers > 0) {
        // Channel selection as HelloA2aAudioIO's sink block does it: 0 is
        // stereo 1+2, negative the stereo pair from -mode, positive a mono
        // channel (1-based). A selection past the bus falls back to channel 1.
        const int total = static_cast<int>(input->mNumberBuffers);
        int mode = processor_->input_channel_mode().load();
        if (mode == 0) mode = -1;
        int ch_l = mode < 0 ? -mode - 1 : mode - 1;
        int ch_r = mode < 0 ? ch_l + 1 : ch_l;
        if (ch_l >= total) ch_l = 0;
        if (ch_r >= total) ch_r = ch_l;
        const float* in_l = static_cast<const float*>(input->mBuffers[ch_l].mData);
        const float* in_r = static_cast<const float*>(input->mBuffers[ch_r].mData);
        if (in_l && in_r) {
            raiseTo(input_peak_l, peakOf(in_l, frames));
            raiseTo(input_peak_r, peakOf(in_r, frames));
            const bool calibrating = processor_->calibration_engine().is_active();
            if (input_feeding.load(std::memory_order_relaxed) || calibrating) {
                write_input(in_l, in_r, frames, calibrating);
            }
        }
    }

    float* out_l = static_cast<float*>(output->mBuffers[0].mData);
    float* out_r = output->mNumberBuffers > 1 ? static_cast<float*>(output->mBuffers[1].mData) : nullptr;
    if (!output_running.load(std::memory_order_relaxed)) {
        for (UInt32 b = 0; b < output->mNumberBuffers; ++b) {
            std::memset(output->mBuffers[b].mData, 0, frames * sizeof(float));
        }
        return false;
    }

    // A mono bus gets both channels, mixed down below.
    float* dst_l = out_r ? out_l : host_l_.data();
    float* dst_r = out_r ? out_r : host_r_.data();
    if (out_converter_) {
        setStereoList(out_list_, dst_l, dst_r, frames);
        UInt32 produced = frames;
        if (AudioConverterFillComplexBuffer(out_converter_, supply_output, this, &produced,
                                            reinterpret_cast<AudioBufferList*>(out_list_.data()), nullptr) != noErr) {
            produced = 0;
        }
        for (UInt32 i = produced; i < frames; ++i) {
            dst_l[i] = 0.0f;
            dst_r[i] = 0.0f;
        }
    } else {
        fill_output(dst_l, dst_r, frames);
    }
    if (!out_r) {
        for (UInt32 i = 0; i < frames; ++i) out_l[i] = 0.5f * (dst_l[i] + dst_r[i]);
    }
    return true;
}

void HelloA2aHostAudio::write_input(const float* in_l, const float* in_r, UInt32 frames, bool calibrating) {
    if (reset_input_converter.exchange(false, std::memory_order_relaxed) && in_converter_) {
        AudioConverterReset(in_converter_);
    }
    const float* l = in_l;
    const float* r = in_r;
    UInt32 n = frames;
    if (in_converter_) {
        supply_l_ = in_l;
        supply_r_ = in_r;
        supply_frames_ = frames;
        supplied_ = 0;
        n = static_cast<UInt32>(in48_l_.size());
        setStereoList(in48_list_, in48_l_.data(), in48_r_.data(), n);
        OSStatus status = AudioConverterFillComplexBuffer(in_converter_, supply_input, this, &n,
                                                          reinterpret_cast<AudioBufferList*>(in48_list_.data()), nullptr);
        if (status != noErr && status != kInputUsedUp) n = 0;
        l = in48_l_.data();
        r = in48_r_.data();
    }
    if (n == 0) return;
    processor_->ring_mic_L().write(l, n);
    processor_->ring_mic_R().write(r, n);
    if (calibrating) processor_->calibration_engine().capture_input(l, r, n, now_ns_, 0);
}

void HelloA2aHostAudio::fill_output(float* out_l, float* out_r, UInt32 frames) {
    auto& calibration = processor_->calibration_engine();
    if (calibration.is_active() && calibration.render_playback(out_l, out_r, frames, now_ns_)) return;

    if (offline_ && processor_->is_running() && !processor_->paused().load()) {
        // R is written after L, so frames in R are in both.
        auto deadline = std::chrono::steady_clock::now() + kOfflineWait;
        while (processor_->ring_R().available() < frames && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    processor_->ring_L().read(out_l, frames);
    processor_->ring_R().read(out_r, frames);

    // Volume and output gain as HelloA2aAudioIO's source node applies them:
    // with an input file, the left channel is the file and skips the gain.
    float volume = processor_->volume().load();
    float model_volume = volume * std::pow(10.0f, processor_->output_gain_db().load() / 20.0f);
    float left_volume = processor_->file_output().load() ? volume : model_volume;
    if (left_volume != 1.0f) {
        for (UInt32 i = 0; i < frames; ++i) out_l[i] *= left_volume;
    }
    if (model_volume != 1.0f) {
        for (UInt32 i = 0; i < frames; ++i) out_r[i] *= model_volume;
    }
}

OSStatus HelloA2aHostAudio::supply_input(AudioConverterRef, UInt32* packets, AudioBufferList* data,
                                         AudioStreamPacketDescription** descriptions, void* user) {
    auto* self = static_cast<HelloA2aHostAudio*>(user);
    UInt32 n = std::min(*packets, self->supply_frames_ - self->supplied_);
    if (descriptions) *descriptions = nullptr;
    if (n == 0) {
        *packets = 0;
        return kInputUsedUp;
    }
    data->mBuffers[0].mData = const_cast<float*>(self->supply_l_ + self->supplied_);
    data->mBuffers[0].mDataByteSize = static_cast<UInt32>(n * sizeof(float));
    data->mBuffers[1].mData = const_cast<float*>(self->supply_r_ + self->supplied_);
    data->mBuffers[1].mDataByteSize = static_cast<UInt32>(n * sizeof(float));
    self->supplied_ += n;
    *packets = n;
    return noErr;
}

OSStatus HelloA2aHostAudio::supply_output(AudioConverterRef, UInt32* packets, AudioBufferList* data,
                                          AudioStreamPacketDescription** descriptions, void* user) {
    auto* self = static_cast<HelloA2aHostAudio*>(user);
    UInt32 n = std::min(*packets, static_cast<UInt32>(self->out48_l_.size()));
    self->fill_output(self->out48_l_.data(), self->out48_r_.data(), n);
    data->mBuffers[0].mData = self->out48_l_.data();
    data->mBuffers[0].mDataByteSize = static_cast<UInt32>(n * sizeof(float));
    data->mBuffers[1].mData = self->out48_r_.data();
    data->mBuffers[1].mDataByteSize = static_cast<UInt32>(n * sizeof(float));
    if (descriptions) *descriptions = nullptr;
    *packets = n;
    return noErr;
}

// ─── HelloA2aAudioIO ─────────────────────────────────────────────────────────
//
// Stands in for HelloA2aAudioIO.mm in the plugin: the same interface over
// HelloA2aHostAudio, with the host's track as the only input and output.

static const AudioDeviceID kTrackInput = 1;
static const AudioDeviceID kTrackOutput = 2;
static NSString* const kTrackName = @"Track";

@implementation HelloA2aAudioIO {
    HelloA2aHostAudio* _host;
    BOOL _isSetUp;
}

- (instancetype)initWithProcessor:(HelloA2aProcessor*)processor {
    if (self = [super init]) {
        _host = HelloA2aHostAudio::forProcessor(processor);
        NSAssert(_host, @"Make the processor's HelloA2aHostAudio before its controller.");
    }
    return self;
}

- (BOOL)setupWithError:(NSError**)error {
    _isSetUp = YES;
    if (!_host->processor()->paused().load()) [self start];
    return YES;
}

- (BOOL)isSetUp {
    return _isSetUp;
}

- (void)start {
    [self startOutputWithError:nil];
    if (!_host->processor()->has_file_input()) [self startInputWithError:nil];
}

- (void)pause {
    _host->output_running.store(false);
    _host->input_feeding.store(false);
    _host->reset_input_converter.store(true);
    _host->input_peak_l.store(0.0f);
    _host->input_peak_r.store(0.0f);
}

- (void)stop {
    _host->output_running.store(false);
    _host->input_feeding.store(false);
}

- (BOOL)startOutputWithError:(NSError**)error {
    if (!_isSetUp) return NO;
    _host->output_running.store(true);
    return YES;
}

- (BOOL)startInputWithError:(NSError**)error {
    if (!self.isInputConfigured) return NO;
    _host->input_feeding.store(true);
    return YES;
}

- (BOOL)isOutputRunning {
    return _host->output_running.load();
}

- (BOOL)isInputRunning {
    return _host->input_feeding.load();
}

- (BOOL)isInputConfigured {
    return _isSetUp && _host->input_channels.load() > 0;
}

- (void)resetInputConverter {
    _host->reset_input_converter.store(true);
}

- (BOOL)takeInputPeakLeft:(float*)left right:(float*)right {
    if (!self.isInputConfigured) return NO;
    *left = _host->input_peak_l.exchange(0.0f);
    *right = _host->input_peak_r.exchange(0.0f);
    return YES;
}

/// The host hands over the track's audio; the DAW owns any permission.
- (BOOL)requiresMicPermission {
    return NO;
}

// ─── Devices ─────────────────────────────────────────────────────────────────

- (NSArray<NSDictionary*>*)inputDevices {
    return @[@{@"id": @(kTrackInput), @"name": kTrackName, @"channels": @(_host->input_channels.load()), @"selected": @YES}];
}

- (NSArray<NSDictionary*>*)outputDevices {
    return @[@{@"id": @(kTrackOutput), @"name": kTrackName, @"channels": @(_host->output_channels.load()), @"selected": @YES}];
}

/// The host routes the audio, so there's nothing to choose.
- (void)setInputDevice:(AudioDeviceID)deviceID {
}

- (void)setOutputDevice:(AudioDeviceID)deviceID {
}

/// None: the track isn't a CoreAudio device. Saved I/O offsets then share
/// one key, and preset previews play on the system output (nil is its
/// default).
- (NSString*)currentDeviceUID:(BOOL)input {
    return nil;
}

- (AudioDeviceID)currentDevice:(BOOL)input {
    return input ? kTrackInput : kTrackOutput;
}

// ─── Buffer size & latency ───────────────────────────────────────────────────

- (int)bufferSize {
    return _host->buffer_frames.load();
}

/// A plugin can't see the host's own I/O latency, and audio between the track
/// and the plugin has none, so both stay 0.
- (void)updateHardwareLatency {
}

@end
