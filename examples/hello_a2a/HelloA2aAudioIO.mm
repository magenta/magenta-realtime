#import "HelloA2aAudioIO.h"
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <time.h>  // clock_gettime_nsec_np
#include <vector>

// ─── Sample rate handling ───────────────────────────────────────────────────
// Everything downstream of here is a 48 kHz app: the model consumes
// 1920-sample (40 ms) frames, the rings, the metrics divisors, the export and
// the MusicCoCa decimation are all in the 48 kHz domain. Devices are under no
// obligation to run at 48 kHz, and AVAudioEngine's two chains have opposite
// rules about who converts — from AVAudioEngine.h's notes on
// AVAudioEngineConfigurationChangeNotification:
//
//   "in an input node chain, connections must follow the hardware sample rate,
//    while in an output only chain, the output node supports rate conversion"
//
// Output chain: nothing to do. mainMixerNode "accepts input at any sample rate
// and efficiently combines sample rate conversions" and "will correctly upmix
// or downmix to the output channel count", and because we never set the
// mainMixerNode → outputNode connection format ourselves, the engine "will
// always set/update the format to track the format of the outputNode on
// (re)start". So the source node stays pinned at 48 kHz stereo whatever the
// device does.
//
// Input chain: uses a direct input-only AUHAL (EnableIO input=1, output=0)
// instead of a second AVAudioEngine. On macOS, touching AVAudioEngine.inputNode
// when default input and output are separate devices (e.g. Bluetooth headsets)
// creates a hidden CADefaultDeviceAggregate that repeatedly overrides
// CurrentDevice back to the Bluetooth mic. A raw input-only AUHAL stays pinned
// to the chosen device at its native format and resamples to 48 kHz below.
static const double kEngineSampleRate = 48000.0;

namespace {

// Device-rate frames converted per pass. Small enough that even a 6× upsample
// (an 8 kHz device) stays well inside the mic ring's 8192-sample capacity, and
// large enough that a typical hardware buffer is one or two passes.
static const AVAudioFrameCount kInputChunkFrames = 512;
static const UInt32 kMinInputRenderCapacity = 4096;

// A pointer + stride view of one channel of an AudioBufferList, so interleaved
// and deinterleaved device buffers can be read by the same code: deinterleaved
// arrives as one single-channel buffer per channel (stride 1), interleaved as
// one N-channel buffer (stride N).
struct ChannelView {
    const float* data;
    int stride;
};

int ablChannelCount(const AudioBufferList* abl) {
    int n = 0;
    for (UInt32 b = 0; b < abl->mNumberBuffers; ++b) {
        n += (int)abl->mBuffers[b].mNumberChannels;
    }
    return n;
}

ChannelView ablChannel(const AudioBufferList* abl, int ch) {
    int seen = 0;
    for (UInt32 b = 0; b < abl->mNumberBuffers; ++b) {
        int nc = (int)abl->mBuffers[b].mNumberChannels;
        if (ch < seen + nc) {
            return ChannelView{ (const float*)abl->mBuffers[b].mData + (ch - seen), nc };
        }
        seen += nc;
    }
    return ChannelView{ nullptr, 0 };
}

float channelPeak(ChannelView v, AVAudioFrameCount frames) {
    float peak = 0.0f;
    for (AVAudioFrameCount i = 0; i < frames; ++i) {
        peak = std::max(peak, std::fabs(v.data[i * v.stride]));
    }
    return peak;
}

void raiseTo(std::atomic<float>& peak, float value) {
    float current = peak.load(std::memory_order_relaxed);
    while (value > current &&
           !peak.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
    }
}

// Everything the input callback touches on the render thread. Rebuilt only
// while the input AUHAL is stopped, so the render thread never observes it
// half-built. The raw sample pointers, capacity and blocks are cached here so
// the hot path allocates nothing.
struct InputChain {
    AudioUnit unit = nullptr;
    std::vector<uint8_t> renderAblStorage;
    std::vector<float> renderSamples;
    UInt32 renderChannels = 0;
    UInt32 renderCapacity = 0;
    AVAudioSinkNodeReceiverBlock receiverBlock = nil;
    AVAudioPCMBuffer* src = nil;        // selected channel pair, at device rate
    AVAudioPCMBuffer* dst = nil;        // same pair at 48 kHz; nil on the fast path
    AVAudioConverter* converter = nil;  // nil when the device already runs at 48 kHz
    AVAudioConverterInputBlock inputBlock = nil;
    float* srcCh[2] = { nullptr, nullptr };
    float* dstCh[2] = { nullptr, nullptr };
    AVAudioFrameCount srcCapacity = 0;
    bool supplied = false;              // input-block state within one convert call
    std::atomic<float> peakL{0.0f};     // metered on every buffer, playing or stopped
    std::atomic<float> peakR{0.0f};
    std::atomic<bool> feeding{false};   // whether samples are written into the mic rings
    std::atomic<bool> resetConverter{false};
};

static const AudioObjectPropertyAddress kHardwareAddresses[] = {
    { kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain },
    { kAudioHardwarePropertyDefaultInputDevice, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain },
    { kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain },
};

static const AudioObjectPropertyAddress kInputDeviceAddresses[] = {
    { kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain },
    { kAudioDevicePropertyStreamConfiguration, kAudioDevicePropertyScopeInput, kAudioObjectPropertyElementMain },
    { kAudioDevicePropertyDeviceIsAlive, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain },
};

OSStatus inputRenderCallback(void* inRefCon,
                             AudioUnitRenderActionFlags* ioActionFlags,
                             const AudioTimeStamp* inTimeStamp,
                             UInt32 inBusNumber,
                             UInt32 inNumberFrames,
                             AudioBufferList* /*ioData*/) {
    InputChain* chain = static_cast<InputChain*>(inRefCon);
    if (!chain->unit || !chain->receiverBlock || !chain->srcCh[0] ||
        inNumberFrames == 0 || inNumberFrames > chain->renderCapacity || chain->renderChannels == 0) {
        return noErr;
    }
    AudioBufferList* abl = reinterpret_cast<AudioBufferList*>(chain->renderAblStorage.data());
    abl->mNumberBuffers = chain->renderChannels;
    const UInt32 bytes = inNumberFrames * sizeof(float);
    for (UInt32 c = 0; c < chain->renderChannels; ++c) {
        abl->mBuffers[c].mNumberChannels = 1;
        abl->mBuffers[c].mDataByteSize = bytes;
        abl->mBuffers[c].mData = chain->renderSamples.data() + (size_t)c * chain->renderCapacity;
    }
    if (AudioUnitRender(chain->unit, ioActionFlags, inTimeStamp, inBusNumber, inNumberFrames, abl) != noErr) {
        return noErr;
    }
    @autoreleasepool {
        return chain->receiverBlock(inTimeStamp, inNumberFrames, abl);
    }
}

// ─── CoreAudio property helpers ──────────────────────────────────────────────

AudioObjectPropertyScope scopeFor(bool input) {
    return input ? kAudioDevicePropertyScopeInput : kAudioDevicePropertyScopeOutput;
}

UInt32 deviceUInt32(AudioDeviceID dev, AudioObjectPropertySelector sel, bool input) {
    UInt32 value = 0;
    UInt32 sz = sizeof(value);
    AudioObjectPropertyAddress addr = { sel, scopeFor(input), kAudioObjectPropertyElementMain };
    AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &value);
    return value;
}

AudioDeviceID systemDefaultDevice(bool input) {
    AudioDeviceID dev = 0;
    UInt32 sz = sizeof(dev);
    AudioObjectPropertyAddress addr = {
        input ? kAudioHardwarePropertyDefaultInputDevice : kAudioHardwarePropertyDefaultOutputDevice,
        kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, NULL, &sz, &dev);
    return dev;
}

// The device's nominal rate, used to turn its latency sample counts into
// milliseconds. Those counts are in the device's own clock, not the engine's
// 48 kHz, so a 44.1 kHz device would otherwise under-report by ~9%.
double deviceSampleRate(AudioDeviceID dev) {
    Float64 rate = 0.0;
    UInt32 sz = sizeof(rate);
    AudioObjectPropertyAddress addr = { kAudioDevicePropertyNominalSampleRate, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    if (AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &rate) != noErr || rate <= 0.0) {
        return kEngineSampleRate;
    }
    return (double)rate;
}

double deviceLatencyMs(AudioDeviceID dev, bool input) {
    if (dev == 0) return 0.0;
    UInt64 samples = (UInt64)deviceUInt32(dev, kAudioDevicePropertyLatency, input) +
                     deviceUInt32(dev, kAudioDevicePropertySafetyOffset, input) +
                     deviceUInt32(dev, kAudioDevicePropertyBufferFrameSize, input);
    return (double)samples / (deviceSampleRate(dev) / 1000.0);
}

NSString* deviceUID(AudioDeviceID dev) {
    CFStringRef uid = NULL;
    UInt32 sz = sizeof(uid);
    AudioObjectPropertyAddress addr = { kAudioDevicePropertyDeviceUID, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    if (dev == 0 || AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &uid) != noErr || !uid) {
        return nil;
    }
    return (__bridge_transfer NSString*)uid;
}

struct AudioDevice {
    AudioDeviceID id;
    std::string name;
    int numChannels;
};

/// AVAudioEngine's own private aggregate (`CADefaultDeviceAggregate-<pid>-<n>`).
/// CoreAudio lists it to the process that made it, but it only wraps a real
/// device and is made anew each launch. Aggregates made in Audio MIDI Setup
/// aren't private and still show.
bool isPrivateAggregate(AudioDeviceID dev) {
    UInt32 transport = 0;
    UInt32 size = sizeof(transport);
    AudioObjectPropertyAddress transportAddr = { kAudioDevicePropertyTransportType, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    if (AudioObjectGetPropertyData(dev, &transportAddr, 0, NULL, &size, &transport) != noErr ||
        transport != kAudioDeviceTransportTypeAggregate) {
        return false;
    }
    CFDictionaryRef composition = NULL;
    size = sizeof(composition);
    AudioObjectPropertyAddress compAddr = { kAudioAggregateDevicePropertyComposition, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    if (AudioObjectGetPropertyData(dev, &compAddr, 0, NULL, &size, &composition) != noErr || !composition) {
        return false;
    }
    NSDictionary* dict = (__bridge_transfer NSDictionary*)composition;
    return [dict[@kAudioAggregateDeviceIsPrivateKey] boolValue];
}

bool deviceIsAlive(AudioDeviceID dev) {
    if (dev == 0) return false;
    UInt32 alive = 0, sz = sizeof(alive);
    AudioObjectPropertyAddress addr = { kAudioDevicePropertyDeviceIsAlive, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    return AudioObjectGetPropertyData(dev, &addr, 0, NULL, &sz, &alive) == noErr && alive != 0;
}

int deviceChannelCount(AudioDeviceID dev, bool input) {
    AudioObjectPropertyAddress configAddr = { kAudioDevicePropertyStreamConfiguration, scopeFor(input), kAudioObjectPropertyElementMain };
    UInt32 configSz = 0;
    if (dev == 0 || AudioObjectGetPropertyDataSize(dev, &configAddr, 0, NULL, &configSz) != noErr || configSz == 0) {
        return 0;
    }
    std::vector<uint8_t> storage(configSz);
    AudioBufferList* bufList = (AudioBufferList*)storage.data();
    return AudioObjectGetPropertyData(dev, &configAddr, 0, NULL, &configSz, bufList) == noErr ? ablChannelCount(bufList) : 0;
}

std::vector<AudioDevice> listDevices(bool input) {
    std::vector<AudioDevice> result;
    AudioObjectPropertyAddress devAddr = { kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
    UInt32 sz = 0;
    if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &devAddr, 0, NULL, &sz) != noErr) {
        return result;
    }
    std::vector<AudioDeviceID> devs(sz / sizeof(AudioDeviceID));
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &devAddr, 0, NULL, &sz, devs.data()) != noErr) {
        return result;
    }

    for (AudioDeviceID dev : devs) {
        if (isPrivateAggregate(dev)) continue;
        AudioObjectPropertyAddress streamAddr = { kAudioDevicePropertyStreams, scopeFor(input), kAudioObjectPropertyElementMain };
        UInt32 streamSz = 0;
        if (AudioObjectGetPropertyDataSize(dev, &streamAddr, 0, NULL, &streamSz) != noErr || streamSz == 0) {
            continue;
        }

        int numChannels = deviceChannelCount(dev, input);

        CFStringRef nameRef = NULL;
        UInt32 nameSz = sizeof(nameRef);
        AudioObjectPropertyAddress nameAddr = { kAudioDevicePropertyDeviceNameCFString, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
        if (AudioObjectGetPropertyData(dev, &nameAddr, 0, NULL, &nameSz, &nameRef) == noErr && nameRef) {
            NSString* name = (__bridge_transfer NSString*)nameRef;
            result.push_back({dev, name.UTF8String, numChannels});
        }
    }
    return result;
}

AudioDeviceID deviceForUID(NSString* uid, bool input) {
    if (uid.length == 0) return 0;
    for (const auto& dev : listDevices(input)) {
        if ([deviceUID(dev.id) isEqualToString:uid]) return dev.id;
    }
    return 0;
}

} // namespace

@implementation HelloA2aAudioIO {
    hello_a2a::HelloA2aProcessor* _processor;
    AVAudioEngine* _outputEngine;
    AVAudioSourceNode* _sourceNode;
    // The graph's fixed internal format: 48 kHz stereo float32, deinterleaved.
    AVAudioFormat* _engineFormat;
    AudioUnit _inputUnit;
    AudioDeviceID _inputDeviceID;
    double _inputSampleRate;
    int _inputChannels;
    BOOL _inputRunning;
    AudioDeviceID _observedInputDevice;
    AudioObjectPropertyListenerBlock _inputDeviceListenerBlock;
    BOOL _inputRebuildScheduled;
    // Raw pointer rather than an ObjC property: the input callback receives it
    // directly, so the render thread never sends a message to self.
    InputChain* _inputChain;
    AudioObjectPropertyListenerBlock _hardwareListenerBlock;
    BOOL _active;
    BOOL _outputDesiredRunning;
}

- (instancetype)initWithProcessor:(hello_a2a::HelloA2aProcessor*)processor {
    if (self = [super init]) {
        _processor = processor;
        [self updateHardwareLatency];
    }
    return self;
}

- (void)dealloc {
    [self stop];
    if (_inputChain) {
        [self releaseInputBuffers];
        delete _inputChain;
        _inputChain = nullptr;
    }
}

- (BOOL)isSetUp {
    return _outputEngine != nil;
}

// ─── Graph setup ─────────────────────────────────────────────────────────────

- (BOOL)setupWithError:(NSError**)error {
    if (!_processor || _outputEngine) return _outputEngine != nil;

    AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio];
    NSLog(@"[hello_a2a] Microphone authorization status: %ld", (long)status);

    _outputEngine = [[AVAudioEngine alloc] init];
    _engineFormat = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:kEngineSampleRate channels:2];

    // Bind before connecting so the output chain is built once, against the
    // saved device, rather than built on the default and rebuilt.
    [self bindEngine:_outputEngine toDeviceWithUID:_preferredOutputUID input:NO];
    [self updateHardwareLatency];

    hello_a2a::HelloA2aProcessor* proc = _processor;

    _sourceNode = [[AVAudioSourceNode alloc] initWithFormat:_engineFormat
        renderBlock:^OSStatus(BOOL* isSilence, const AudioTimeStamp* timestamp,
                               AVAudioFrameCount frameCount, AudioBufferList* outputData) {
        float* outL = (float*)outputData->mBuffers[0].mData;
        float* outR = (outputData->mNumberBuffers > 1)
                      ? (float*)outputData->mBuffers[1].mData : outL;

        // Calibration sweep playback hook
        if (proc->calibration_engine().is_active()) {
            // The engine cancels the start skew against the input callback, and
            // for that it needs when this callback *ran*, not when the buffer is
            // scheduled to reach the device: the CoreAudio timestamp already has
            // the output transport hop folded in, and that hop is part of the
            // round trip being measured.
            if (proc->calibration_engine().render_playback(outL, outR, frameCount,
                                                           clock_gettime_nsec_np(CLOCK_UPTIME_RAW))) {
                if (isSilence) *isSilence = NO;
                return noErr;
            }
        }

        bool successL = proc->ring_L().read(outL, frameCount);
        bool successR = proc->ring_R().read(outR, frameCount);

        float volume = proc->volume().load();
        float modelVol = volume * std::pow(10.0f, proc->output_gain_db().load() / 20.0f);
        float leftVol = proc->file_output().load() ? volume : modelVol;
        if (leftVol != 1.0f) {
            for (AVAudioFrameCount i = 0; i < frameCount; ++i) {
                outL[i] *= leftVol;
            }
        }
        if (outR != outL && modelVol != 1.0f) {
            for (AVAudioFrameCount i = 0; i < frameCount; ++i) {
                outR[i] *= modelVol;
            }
        }

        if (!successL || !successR) {
            static int underrun_count = 0;
            if (underrun_count++ % 100 == 0) {
                std::cerr << "[hello_a2a] WARNING: Audio output underrun! count=" << underrun_count << std::endl;
            }
        }
        return noErr;
    }];

    [_outputEngine attachNode:_sourceNode];
    if (![self configureOutputChain]) {
        if (error) {
            *error = [NSError errorWithDomain:@"HelloA2a" code:1 userInfo:@{
                NSLocalizedDescriptionKey: @"No usable audio output device."
            }];
        }
        return NO;
    }

    _inputChain = new InputChain();
    InputChain* chain = _inputChain;

    // Built once and retained: the converter calls it on the render thread
    // and we don't want a block copy per callback. It hands the converter
    // the one chunk we just filled, then reports "no data now" so the
    // converter returns everything that chunk could produce and keeps its
    // fractional remainder for the next call.
    chain->inputBlock = ^AVAudioBuffer*(AVAudioPacketCount inNumberOfPackets,
                                        AVAudioConverterInputStatus* outStatus) {
        if (chain->supplied) {
            *outStatus = AVAudioConverterInputStatus_NoDataNow;
            return nil;
        }
        chain->supplied = true;
        *outStatus = AVAudioConverterInputStatus_HaveData;
        return chain->src;
    };

    chain->receiverBlock = ^OSStatus(
        const AudioTimeStamp* timestamp,
        AVAudioFrameCount frameCount,
        const AudioBufferList* inputData) {

        // No usable input configured (no input device, or the chain failed
        // to build): leave the rings alone. The inference loop degrades to
        // unconditioned generation on its own.
        if (!chain->srcCh[0]) return noErr;

        const int total = ablChannelCount(inputData);
        if (total <= 0) return noErr;

        // Channel selection, on the raw device buffer. Protocol:
        //   0: Stereo 1+2 (legacy)  <0: stereo pair from -mode (1-based)
        //   >0: mono channel (1-based)
        // Done before any resampling, so the picker keeps reaching every
        // hardware channel and a runtime channel change never has to
        // rebuild the converter.
        int mode = proc->input_channel_mode().load();
        if (mode == 0) mode = -1;
        int chL, chR;
        if (mode < 0) {
            chL = -mode - 1;
            chR = chL + 1;
        } else {
            chL = mode - 1;
            chR = chL;
        }
        // A selection left over from a wider device would otherwise read
        // past the buffer list; fall back to the first channel rather than
        // going silent.
        if (chL >= total) chL = 0;
        if (chR >= total) chR = chL;

        ChannelView vL = ablChannel(inputData, chL);
        ChannelView vR = ablChannel(inputData, chR);
        if (!vL.data || !vR.data) return noErr;

        raiseTo(chain->peakL, channelPeak(vL, frameCount));
        raiseTo(chain->peakR, channelPeak(vR, frameCount));

        if (!chain->feeding.load(std::memory_order_relaxed) &&
            !proc->calibration_engine().is_active()) {
            return noErr;
        }

        if (chain->resetConverter.exchange(false, std::memory_order_relaxed) && chain->converter) {
            [chain->converter reset];
        }

        float* srcL = chain->srcCh[0];
        float* srcR = chain->srcCh[1];

        // Execution time of this callback, plus how many 48 kHz samples of
        // its buffer the calibration tap has already taken. Together they
        // place recorded_sweep_[0] on the same clock as the sweep's first
        // played sample, even when recording begins part-way through a
        // callback. See render_playback above for why this is the callback
        // time and not the CoreAudio buffer timestamp.
        uint64_t nowNs = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        AVAudioFrameCount capturedOffset = 0;

        for (AVAudioFrameCount done = 0; done < frameCount; ) {
            AVAudioFrameCount n = std::min(chain->srcCapacity, frameCount - done);
            for (AVAudioFrameCount i = 0; i < n; ++i) {
                srcL[i] = vL.data[(done + i) * vL.stride];
                srcR[i] = vR.data[(done + i) * vR.stride];
            }
            done += n;

            if (!chain->converter) {
                // Device already at 48 kHz: straight through.
                proc->ring_mic_L().write(srcL, n);
                proc->ring_mic_R().write(srcR, n);
                if (proc->calibration_engine().is_active()) {
                    proc->calibration_engine().capture_input(srcL, srcR, n, nowNs, capturedOffset);
                }
                capturedOffset += n;
                continue;
            }

            chain->src.frameLength = n;
            chain->supplied = false;
            NSError* convError = nil;
            AVAudioConverterOutputStatus convStatus =
                [chain->converter convertToBuffer:chain->dst
                                            error:&convError
                               withInputFromBlock:chain->inputBlock];
            // InputRanDry is the expected steady state — we deliberately
            // feed one chunk at a time — so it is a success, not an error.
            if (convStatus == AVAudioConverterOutputStatus_HaveData ||
                convStatus == AVAudioConverterOutputStatus_InputRanDry) {
                AVAudioFrameCount produced = chain->dst.frameLength;
                if (produced > 0) {
                    proc->ring_mic_L().write(chain->dstCh[0], produced);
                    proc->ring_mic_R().write(chain->dstCh[1], produced);
                    if (proc->calibration_engine().is_active()) {
                        proc->calibration_engine().capture_input(chain->dstCh[0], chain->dstCh[1], produced, nowNs, capturedOffset);
                    }
                    // Resampling preserves time, so counting converted
                    // samples at 48 kHz measures the same elapsed span as
                    // counting device samples at the device rate.
                    capturedOffset += produced;
                }
            }
        }
        return noErr;
    };

    // A failure here is not fatal: playback and generation still work,
    // just without mic conditioning, and picking another input device
    // rebuilds the chain.
    (void)[self rebuildInputChain];

    [self registerConfigurationChangeObservers];

    if (!proc->paused().load()) {
        if (![self startOutputWithError:error]) return NO;
        if (!proc->has_file_input()) [self startInputWithError:nil];
    }
    return YES;
}

// Rebuild the input chain against `targetDev` using an input-only AUHAL.
// Must only be called with the input unit torn down — the callback reads
// _inputChain on the render thread.
- (BOOL)configureInputChainForDevice:(AudioDeviceID)targetDev {
    if (!_inputChain || targetDev == 0) return NO;

    AudioComponentDescription desc = {
        kAudioUnitType_Output, kAudioUnitSubType_HALOutput, kAudioUnitManufacturer_Apple, 0, 0
    };
    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    AudioUnit au = nullptr;
    OSStatus err = comp ? AudioComponentInstanceNew(comp, &au) : kAudioUnitErr_FailedInitialization;
    if (err != noErr || !au) {
        NSLog(@"[hello_a2a] Failed to create input AUHAL (OSStatus %d).", (int)err);
        return NO;
    }
    _inputUnit = au;

    // Input-only: disable output before setting the device so CoreAudio never
    // creates a duplex CADefaultDeviceAggregate.
    UInt32 enableIn = 1, enableOut = 0;
    if (AudioUnitSetProperty(au, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &enableIn, sizeof(enableIn)) != noErr ||
        AudioUnitSetProperty(au, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &enableOut, sizeof(enableOut)) != noErr ||
        (err = AudioUnitSetProperty(au, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &targetDev, sizeof(targetDev))) != noErr) {
        NSLog(@"[hello_a2a] Failed to bind input device %u (OSStatus %d).", targetDev, (int)err);
        return NO;
    }
    NSLog(@"[hello_a2a] Bound input device %u: ok", targetDev);

    AudioStreamBasicDescription hwFmt = {};
    UInt32 fmtSz = sizeof(hwFmt);
    if (AudioUnitGetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 1, &hwFmt, &fmtSz) != noErr ||
        hwFmt.mChannelsPerFrame == 0 || hwFmt.mSampleRate <= 0.0) {
        NSLog(@"[hello_a2a] No usable audio input (0 channels / 0 Hz). Continuing without microphone conditioning.");
        return NO;
    }

    UInt32 maxFrames = 0, maxSz = sizeof(maxFrames);
    AudioUnitGetProperty(au, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames, &maxSz);
    UInt32 renderCapacity = std::max<UInt32>(
        kMinInputRenderCapacity,
        std::max(maxFrames, deviceUInt32(targetDev, kAudioDevicePropertyBufferFrameSize, true)));
    AudioUnitSetProperty(au, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &renderCapacity, sizeof(renderCapacity));

    // Request non-interleaved float32 at the hardware's native sample rate and
    // channel count so every discrete channel passes through to the callback.
    AudioStreamBasicDescription clientFmt = {};
    clientFmt.mSampleRate = hwFmt.mSampleRate;
    clientFmt.mFormatID = kAudioFormatLinearPCM;
    clientFmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
    clientFmt.mBitsPerChannel = 32;
    clientFmt.mChannelsPerFrame = hwFmt.mChannelsPerFrame;
    clientFmt.mFramesPerPacket = 1;
    clientFmt.mBytesPerFrame = sizeof(float);
    clientFmt.mBytesPerPacket = sizeof(float);
    if ((err = AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &clientFmt, sizeof(clientFmt))) != noErr) {
        NSLog(@"[hello_a2a] Failed to set input client format (OSStatus %d).", (int)err);
        return NO;
    }

    AVAudioChannelLayout* layout = hwFmt.mChannelsPerFrame > 2
        ? [AVAudioChannelLayout layoutWithLayoutTag:(kAudioChannelLayoutTag_DiscreteInOrder | hwFmt.mChannelsPerFrame)]
        : nil;
    AVAudioFormat* connectFormat = layout
        ? [[AVAudioFormat alloc] initWithStreamDescription:&clientFmt channelLayout:layout]
        : [[AVAudioFormat alloc] initWithStreamDescription:&clientFmt];
    NSLog(@"[hello_a2a] Input hardware format: %@", connectFormat);

    AVAudioFormat* srcFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                               sampleRate:connectFormat.sampleRate
                                                                 channels:2
                                                              interleaved:NO];
    _inputChain->src = [[AVAudioPCMBuffer alloc] initWithPCMFormat:srcFormat frameCapacity:kInputChunkFrames];
    if (!_inputChain->src) {
        NSLog(@"[hello_a2a] Failed to allocate the input scratch buffer.");
        return NO;
    }
    _inputChain->srcCapacity = kInputChunkFrames;

    if (std::fabs(connectFormat.sampleRate - kEngineSampleRate) > 0.5) {
        AVAudioFormat* dstFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32
                                                                   sampleRate:kEngineSampleRate
                                                                     channels:2
                                                                  interleaved:NO];
        double ratio = kEngineSampleRate / connectFormat.sampleRate;
        AVAudioFrameCount capacity = (AVAudioFrameCount)std::ceil(kInputChunkFrames * ratio) + 32;
        _inputChain->dst = [[AVAudioPCMBuffer alloc] initWithPCMFormat:dstFormat frameCapacity:capacity];
        _inputChain->converter = [[AVAudioConverter alloc] initFromFormat:_inputChain->src.format toFormat:dstFormat];
        if (!_inputChain->dst || !_inputChain->converter) {
            NSLog(@"[hello_a2a] Failed to build the %.0f Hz -> 48000 Hz input converter.", connectFormat.sampleRate);
            [self releaseInputBuffers];
            return NO;
        }
        // Normal priming needs no look-behind and "generates no latency at the
        // output" — the only prime method a live stream can honour without
        // adding delay to the mic path.
        _inputChain->converter.primeMethod = AVAudioConverterPrimeMethod_Normal;
        _inputChain->converter.sampleRateConverterQuality = AVAudioQualityMedium;
        [_inputChain->converter reset];
        _inputChain->dstCh[0] = _inputChain->dst.floatChannelData[0];
        _inputChain->dstCh[1] = _inputChain->dst.floatChannelData[1];
        NSLog(@"[hello_a2a] Resampling input %.0f Hz -> 48000 Hz.", connectFormat.sampleRate);
    }

    _inputChain->renderChannels = hwFmt.mChannelsPerFrame;
    _inputChain->renderCapacity = renderCapacity;
    _inputChain->renderAblStorage.assign(
        offsetof(AudioBufferList, mBuffers) + (size_t)hwFmt.mChannelsPerFrame * sizeof(AudioBuffer), 0);
    _inputChain->renderSamples.assign((size_t)hwFmt.mChannelsPerFrame * renderCapacity, 0.0f);

    AURenderCallbackStruct cb = { inputRenderCallback, _inputChain };
    if ((err = AudioUnitSetProperty(au, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &cb, sizeof(cb))) != noErr ||
        (err = AudioUnitInitialize(au)) != noErr) {
        NSLog(@"[hello_a2a] Failed to initialize input AUHAL (OSStatus %d).", (int)err);
        [self releaseInputBuffers];
        return NO;
    }

    // Published last: the input callback gates on unit and srcCh[0].
    _inputDeviceID = targetDev;
    _inputSampleRate = hwFmt.mSampleRate;
    _inputChannels = (int)hwFmt.mChannelsPerFrame;
    _inputChain->unit = au;
    _inputChain->srcCh[0] = _inputChain->src.floatChannelData[0];
    _inputChain->srcCh[1] = _inputChain->src.floatChannelData[1];
    return YES;
}

- (void)releaseInputBuffers {
    if (!_inputChain) return;
    _inputChain->srcCh[0] = nullptr;
    _inputChain->srcCh[1] = nullptr;
    _inputChain->dstCh[0] = nullptr;
    _inputChain->dstCh[1] = nullptr;
    _inputChain->srcCapacity = 0;
    _inputChain->renderChannels = 0;
    _inputChain->renderCapacity = 0;
    _inputChain->renderAblStorage.clear();
    _inputChain->renderSamples.clear();
    _inputChain->converter = nil;
    _inputChain->dst = nil;
    _inputChain->src = nil;
}

// The output chain needs no rate handling of its own (see the notes above the
// InputChain definition): the source node stays at 48 kHz and the main mixer
// converts to whatever the device wants.
- (BOOL)configureOutputChain {
    if (!_outputEngine || !_sourceNode || !_engineFormat) return NO;

    AVAudioFormat* hwFormat = [_outputEngine.outputNode outputFormatForBus:0];
    NSLog(@"[hello_a2a] Output hardware format: %@", hwFormat);
    // "Check the output format of output node (i.e. hardware format) for
    // non-zero sample rate and channel count to see if output is enabled" —
    // starting the engine without that check throws instead of erroring.
    if (hwFormat.channelCount == 0 || hwFormat.sampleRate <= 0.0) {
        NSLog(@"[hello_a2a] No usable audio output (0 channels / 0 Hz).");
        return NO;
    }

    @try {
        [_outputEngine disconnectNodeOutput:_sourceNode];
        [_outputEngine connect:_sourceNode to:_outputEngine.mainMixerNode format:_engineFormat];
    } @catch (NSException* exception) {
        NSLog(@"[hello_a2a] Failed to connect the output chain: %@", exception.reason);
        return NO;
    }
    return YES;
}

// ─── Transport ───────────────────────────────────────────────────────────────

- (BOOL)isOutputRunning { return _outputEngine.isRunning; }
- (BOOL)isInputRunning {
    return _inputRunning && _inputChain &&
           _inputChain->feeding.load(std::memory_order_relaxed);
}
- (BOOL)isInputConfigured { return _inputUnit != nullptr && _inputChain && _inputChain->srcCh[0] != nullptr; }

- (BOOL)startOutputWithError:(NSError**)error {
    if (!_outputEngine) return NO;
    if (_outputEngine.isRunning) {
        _outputDesiredRunning = YES;
        return YES;
    }
    [_outputEngine prepare];
    NSError* err = nil;
    if (![_outputEngine startAndReturnError:&err]) {
        NSLog(@"[hello_a2a] Failed to start the output engine: %@", err.localizedDescription);
        if (error) *error = err;
        return NO;
    }
    _outputDesiredRunning = YES;
    return YES;
}

- (BOOL)startInputHardwareWithError:(NSError**)error {
    if (!_inputUnit || !self.isInputConfigured) return NO;
    if (_inputRunning) return YES;
    OSStatus err = AudioOutputUnitStart(_inputUnit);
    if (err != noErr) {
        NSLog(@"[hello_a2a] Failed to start the input unit (OSStatus %d) — continuing without microphone conditioning.", (int)err);
        if (error) {
            *error = [NSError errorWithDomain:NSOSStatusErrorDomain code:err userInfo:@{
                NSLocalizedDescriptionKey: [NSString stringWithFormat:@"AudioOutputUnitStart failed (%d).", (int)err]
            }];
        }
        return NO;
    }
    _inputRunning = YES;
    return YES;
}

- (void)stopInputHardware {
    if (_inputUnit && _inputRunning) {
        AudioOutputUnitStop(_inputUnit);
        _inputRunning = NO;
    }
}

- (BOOL)startInputWithError:(NSError**)error {
    if (![self startInputHardwareWithError:error]) return NO;
    _inputChain->feeding.store(true, std::memory_order_relaxed);
    return YES;
}

- (void)start {
    _active = YES;
    [self startOutputWithError:nil];
    if (_processor && _processor->has_file_input()) {
        if (_inputChain) _inputChain->feeding.store(false, std::memory_order_relaxed);
        [self stopInputHardware];
    } else {
        [self startInputWithError:nil];
    }
}

- (void)pause {
    _active = NO;
    _outputDesiredRunning = NO;
    [_outputEngine pause];
    if (_inputChain) {
        _inputChain->feeding.store(false, std::memory_order_relaxed);
        _inputChain->resetConverter.store(true, std::memory_order_relaxed);
        _inputChain->peakL.store(0.0f, std::memory_order_relaxed);
        _inputChain->peakR.store(0.0f, std::memory_order_relaxed);
    }
    if (_processor && _processor->has_file_input()) {
        [self stopInputHardware];
    } else if (_inputUnit && !_inputRunning) {
        [self startInputHardwareWithError:nil];
    }
}

- (void)removeInputDeviceListener {
    if (_observedInputDevice != 0 && _inputDeviceListenerBlock) {
        for (const auto& addr : kInputDeviceAddresses) {
            AudioObjectRemovePropertyListenerBlock(_observedInputDevice, &addr, dispatch_get_main_queue(), _inputDeviceListenerBlock);
        }
    }
    _observedInputDevice = 0;
}

- (void)observeInputDevice:(AudioDeviceID)dev {
    [self removeInputDeviceListener];
    if (dev == 0 || !deviceUID(dev)) return;
    if (!_inputDeviceListenerBlock) {
        __weak HelloA2aAudioIO* weakSelf = self;
        _inputDeviceListenerBlock = ^(UInt32, const AudioObjectPropertyAddress*) {
            [weakSelf handleInputDeviceChange];
        };
    }
    _observedInputDevice = dev;
    for (const auto& addr : kInputDeviceAddresses) {
        AudioObjectAddPropertyListenerBlock(dev, &addr, dispatch_get_main_queue(), _inputDeviceListenerBlock);
    }
}

- (void)teardownInputUnit {
    [self removeInputDeviceListener];
    [self stopInputHardware];
    if (_inputUnit) {
        AudioUnitUninitialize(_inputUnit);
        AudioComponentInstanceDispose(_inputUnit);
        _inputUnit = nullptr;
    }
    _inputDeviceID = 0;
    _inputSampleRate = 0.0;
    _inputChannels = 0;
    if (_inputChain) _inputChain->unit = nullptr;
    [self releaseInputBuffers];
}

- (void)stop {
    _active = NO;
    _outputDesiredRunning = NO;
    // Before stopping the engines, so a configuration change racing the
    // teardown can't restart them.
    [[NSNotificationCenter defaultCenter] removeObserver:self
                                                    name:AVAudioEngineConfigurationChangeNotification
                                                  object:nil];
    if (_hardwareListenerBlock) {
        for (const auto& addr : kHardwareAddresses) {
            AudioObjectRemovePropertyListenerBlock(kAudioObjectSystemObject, &addr, dispatch_get_main_queue(), _hardwareListenerBlock);
        }
        _hardwareListenerBlock = nil;
    }
    if (_inputChain) {
        _inputChain->feeding.store(false, std::memory_order_relaxed);
    }
    [self teardownInputUnit];
    [_outputEngine stop];
}

- (void)resetInputConverter {
    if (_inputChain) {
        _inputChain->resetConverter.store(true, std::memory_order_relaxed);
    }
}

- (BOOL)takeInputPeakLeft:(float*)left right:(float*)right {
    if (!_inputRunning || !self.isInputConfigured) return NO;
    *left = _inputChain->peakL.exchange(0.0f, std::memory_order_relaxed);
    *right = _inputChain->peakR.exchange(0.0f, std::memory_order_relaxed);
    return YES;
}

- (BOOL)requiresMicPermission {
    return YES;
}

- (BOOL)rebuildInputChain {
    if (!_inputChain) return NO;

    [self teardownInputUnit];

    AudioDeviceID targetDev = deviceForUID(_preferredInputUID, true);
    if (targetDev == 0) {
        if (_preferredInputUID.length > 0) {
            NSLog(@"[hello_a2a] Saved input device %@ not found; using the system default.", _preferredInputUID);
        }
        targetDev = systemDefaultDevice(true);
    }

    BOOL configured = [self configureInputChainForDevice:targetDev];
    if (!configured) {
        [self teardownInputUnit];
    }
    [self observeInputDevice:targetDev];
    [self updateHardwareLatency];

    if (configured && (!_processor || !_processor->has_file_input())) {
        if (![self startInputHardwareWithError:nil]) {
            configured = NO;
        }
    }
    return configured;
}

- (BOOL)rebuildOutputChain {
    if (!_outputEngine || !_sourceNode || !_engineFormat) return NO;

    BOOL shouldRun = _outputEngine.isRunning || _active || _outputDesiredRunning;
    [_outputEngine stop];
    [_outputEngine disconnectNodeOutput:_sourceNode];

    [self bindEngine:_outputEngine toDeviceWithUID:_preferredOutputUID input:NO];

    BOOL configured = [self configureOutputChain];
    [self updateHardwareLatency];

    if (configured && shouldRun) {
        [self startOutputWithError:nil];
    }
    return configured;
}

// A device or system rate change (Audio MIDI Setup, unplugging an interface)
// stops the engine and posts this. The input chain's connection format has to
// follow the new hardware rate; the output chain's does not, but the engine
// still needs restarting.
- (void)registerConfigurationChangeObservers {
    NSNotificationCenter* nc = [NSNotificationCenter defaultCenter];
    [nc addObserver:self selector:@selector(handleOutputConfigurationChange:)
               name:AVAudioEngineConfigurationChangeNotification object:_outputEngine];

    if (!_hardwareListenerBlock) {
        __weak HelloA2aAudioIO* weakSelf = self;
        _hardwareListenerBlock = ^(UInt32 inNumberAddresses, const AudioObjectPropertyAddress* inAddresses) {
            [weakSelf handleHardwarePropertyChange];
        };
        for (const auto& addr : kHardwareAddresses) {
            AudioObjectAddPropertyListenerBlock(kAudioObjectSystemObject, &addr, dispatch_get_main_queue(), _hardwareListenerBlock);
        }
    }
}

- (void)handleInputDeviceChange {
    if (_inputRebuildScheduled) return;
    _inputRebuildScheduled = YES;
    dispatch_async(dispatch_get_main_queue(), ^{
        self->_inputRebuildScheduled = NO;
        if (!self->_outputEngine) return;
        AudioDeviceID dev = self->_observedInputDevice;
        if (self->_inputUnit && self->_inputDeviceID == dev && dev != 0 &&
            deviceIsAlive(dev) &&
            std::fabs(deviceSampleRate(dev) - self->_inputSampleRate) <= 0.5 &&
            deviceChannelCount(dev, true) == self->_inputChannels) {
            [self updateHardwareLatency];
            if (self.devicesChangedHandler) self.devicesChangedHandler();
            return;
        }
        NSLog(@"[hello_a2a] Input configuration changed; rebuilding the input chain.");
        [self rebuildInputChain];
        if (self.devicesChangedHandler) self.devicesChangedHandler();
    });
}

- (void)handleOutputConfigurationChange:(NSNotification*)note {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!self->_outputEngine) return;
        NSLog(@"[hello_a2a] Output configuration changed; restarting output.");
        [self rebuildOutputChain];
        if (self.devicesChangedHandler) self.devicesChangedHandler();
    });
}

- (void)handleHardwarePropertyChange {
    AudioDeviceID targetIn = deviceForUID(_preferredInputUID, true) ?: systemDefaultDevice(true);
    if (self.isSetUp) {
        if (targetIn == 0 && _inputUnit) {
            [self teardownInputUnit];
        } else if (targetIn != 0 && (!_inputUnit || _inputDeviceID != targetIn)) {
            NSLog(@"[hello_a2a] Hardware input device changed to %u; rebuilding the input chain.", targetIn);
            [self rebuildInputChain];
        }
    }
    AudioDeviceID targetOut = deviceForUID(_preferredOutputUID, false) ?: systemDefaultDevice(false);
    if (_outputEngine && targetOut != 0 && [self currentDevice:NO] != targetOut) {
        NSLog(@"[hello_a2a] Hardware output device changed to %u; rebuilding the output chain.", targetOut);
        [self rebuildOutputChain];
    }
    [self updateHardwareLatency];
    if (self.devicesChangedHandler) self.devicesChangedHandler();
}

// ─── Devices ─────────────────────────────────────────────────────────────────

- (AudioDeviceID)currentDevice:(BOOL)input {
    AudioDeviceID dev = 0;
    AudioUnit unit = input ? _inputUnit : (_outputEngine ? _outputEngine.outputNode.audioUnit : nullptr);
    if (unit) {
        UInt32 sz = sizeof(dev);
        if (AudioUnitGetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &dev, &sz) != noErr) {
            dev = 0;
        }
        if (dev != 0 && !deviceUID(dev)) {
            dev = 0;
        }
    }
    if (dev == 0) {
        dev = deviceForUID(input ? _preferredInputUID : _preferredOutputUID, input);
    }
    return dev != 0 ? dev : systemDefaultDevice(input);
}

- (NSArray<NSDictionary*>*)devices:(BOOL)input {
    AudioDeviceID current = [self currentDevice:input];
    NSMutableArray* result = [NSMutableArray array];
    for (const auto& dev : listDevices(input)) {
        [result addObject:@{
            @"id": @(dev.id),
            @"name": [NSString stringWithUTF8String:dev.name.c_str()],
            @"channels": @(dev.numChannels),
            @"selected": @(dev.id == current)
        }];
    }
    return result;
}

- (NSArray<NSDictionary*>*)inputDevices { return [self devices:YES]; }
- (NSArray<NSDictionary*>*)outputDevices { return [self devices:NO]; }

- (NSString*)currentDeviceUID:(BOOL)input {
    return deviceUID([self currentDevice:input]);
}

/// Points an engine's I/O unit at a device before anything is connected.
- (void)bindEngine:(AVAudioEngine*)engine toDeviceWithUID:(NSString*)uid input:(BOOL)input {
    AudioDeviceID dev = deviceForUID(uid, input);
    if (dev == 0) {
        if (uid.length > 0) {
            NSLog(@"[hello_a2a] Saved %@ device %@ not found; using the system default.", input ? @"input" : @"output", uid);
        }
        dev = systemDefaultDevice(input);
        if (dev == 0) return;
    }
    AudioUnit unit = input ? engine.inputNode.audioUnit : engine.outputNode.audioUnit;
    AudioDeviceID current = 0;
    UInt32 sz = sizeof(current);
    if (AudioUnitGetProperty(unit, kAudioOutputUnitProperty_CurrentDevice,
                             kAudioUnitScope_Global, 0, &current, &sz) == noErr &&
        current == dev) {
        return;
    }
    OSStatus err = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice,
                                        kAudioUnitScope_Global, 0, &dev, sizeof(dev));
    NSLog(@"[hello_a2a] Bound %@ device %u: %@", input ? @"input" : @"output", dev, err == noErr ? @"ok" : @(err));
}

- (void)setInputDevice:(AudioDeviceID)deviceID {
    _preferredInputUID = deviceUID(deviceID);
    if (!self.isSetUp) {
        [self updateHardwareLatency];
        return;
    }
    [self rebuildInputChain];
}

- (void)setOutputDevice:(AudioDeviceID)deviceID {
    _preferredOutputUID = deviceUID(deviceID);
    if (!_outputEngine) {
        [self updateHardwareLatency];
        return;
    }
    [self rebuildOutputChain];
}

// ─── Buffer size & latency ───────────────────────────────────────────────────

/// The device's own I/O buffer size; the app never changes it.
- (int)bufferSize {
    UInt32 size = deviceUInt32([self currentDevice:NO], kAudioDevicePropertyBufferFrameSize, false);
    if (size == 0) {
        size = deviceUInt32([self currentDevice:YES], kAudioDevicePropertyBufferFrameSize, true);
    }
    return (int)size;
}

- (void)updateHardwareLatency {
    _inLatencyMs = deviceLatencyMs([self currentDevice:YES], true);
    _outLatencyMs = deviceLatencyMs([self currentDevice:NO], false);
}

@end
