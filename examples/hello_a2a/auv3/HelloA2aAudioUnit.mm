#import "HelloA2aAudioUnit.h"
#import <AVFoundation/AVFoundation.h>
#import "HelloA2aAUController.h"
#import "HelloA2aAUParameters.h"
#include "HelloA2aHostAudio.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>

using hello_a2a::HelloA2aProcessor;

/// Where the plugin's own state goes in its `fullState`.
static NSString* const kProjectStateKey = @"HelloA2a";

/// The app's window size.
static const NSSize kViewSize = {1200, 750};

@interface HelloA2aAudioUnit ()
/// What `fullState` saves: the controller's, copied on each tick.
@property (atomic, copy) NSDictionary* projectState;
@end

@implementation HelloA2aAudioUnit {
    std::shared_ptr<HelloA2aProcessor> _processor;
    std::shared_ptr<HelloA2aHostAudio> _host;
    HelloA2aAUController* _controller;
    NSDictionary* _copiedProjectState;
    AUAudioUnitBus* _inputBus;
    AUAudioUnitBus* _outputBus;
    AUAudioUnitBusArray* _inputBusArray;
    AUAudioUnitBusArray* _outputBusArray;
    HelloA2aAUParameters* _parameters;
    // Set while render resources are allocated: what the input is pulled
    // into, buffers for hosts that pass none for the output, and where the
    // model's output goes while bypassed.
    AVAudioPCMBuffer* _inputBuffer;
    AVAudioPCMBuffer* _outputBuffer;
    AVAudioPCMBuffer* _bypassBuffer;
    AudioBufferList* _inputList;
    AudioBufferList* _bypassList;
    float* const* _inputChannels;
    float* const* _outputChannels;
    UInt32 _outputChannelCount;
    AUAudioFrameCount _maxFrames;
    std::atomic<bool> _bypassed;
    std::atomic<double> _latency;
    // Kept for the render block, which calls it through the raw pointer.
    AUHostTransportStateBlock _transportBlock;
    std::atomic<void*> _transportBlockPointer;
}

- (instancetype)initWithComponentDescription:(AudioComponentDescription)description
                                     options:(AudioComponentInstantiationOptions)options
                                       error:(NSError**)outError {
    self = [super initWithComponentDescription:description options:options error:outError];
    if (!self) return nil;

    _processor = std::make_shared<HelloA2aProcessor>();
    _host = std::make_shared<HelloA2aHostAudio>(_processor.get());
    _bypassed.store(false);
    _latency.store(0.0);
    _transportBlockPointer.store(nullptr, std::memory_order_relaxed);

    AVAudioFormat* format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:48000.0 channels:2];
    _inputBus = [[AUAudioUnitBus alloc] initWithFormat:format error:outError];
    _outputBus = [[AUAudioUnitBus alloc] initWithFormat:format error:outError];
    if (!_inputBus || !_outputBus) return nil;
    _inputBus.maximumChannelCount = 2;
    _outputBus.maximumChannelCount = 2;
    _inputBusArray = [[AUAudioUnitBusArray alloc] initWithAudioUnit:self busType:AUAudioUnitBusTypeInput busses:@[_inputBus]];
    _outputBusArray = [[AUAudioUnitBusArray alloc] initWithAudioUnit:self busType:AUAudioUnitBusTypeOutput busses:@[_outputBus]];
    _parameters = [[HelloA2aAUParameters alloc] initWithProcessor:_processor.get()];
    self.maximumFramesToRender = 4096;

    // The controller is AppKit, and hosts may instantiate on any thread.
    if ([NSThread isMainThread]) {
        [self controller];
    } else {
        __weak HelloA2aAudioUnit* weakSelf = self;
        dispatch_async(dispatch_get_main_queue(), ^{
            [weakSelf controller];
        });
    }
    return self;
}

- (void)dealloc {
    // The controller holds its own share of the processor and host audio, and
    // its teardown is AppKit work, so it finishes on the main queue.
    HelloA2aAUController* controller = _controller;
    if (controller) {
        dispatch_async(dispatch_get_main_queue(), ^{
            [controller shutdown];
        });
    }
}

- (HelloA2aAUController*)controller {
    if (_controller) return _controller;
    _controller = [[HelloA2aAUController alloc] initWithProcessor:_processor hostAudio:_host];
    __weak HelloA2aAudioUnit* weakSelf = self;
    _controller.hostLatencyChanged = ^{
        [weakSelf hostLatencyChanged];
    };
    _controller.tickHandler = ^(NSDictionary<NSString*, NSNumber*>* params) {
        [weakSelf controllerDidTickWithParams:params];
    };
    _controller.uiMessageHandler = ^(NSDictionary* message) {
        [weakSelf uiSentMessage:message];
    };
    _latency.store(_controller.hostLatency);
    _copiedProjectState = _controller.projectState;
    self.projectState = _copiedProjectState;
    [_parameters syncWithController:_controller params:[_controller paramsState]];
    return _controller;
}

- (void)uiSentMessage:(NSDictionary*)message {
    [_parameters showUIMessage:message ofController:_controller];
}

- (void)controllerDidTickWithParams:(NSDictionary<NSString*, NSNumber*>*)params {
    [self cacheTransportBlock];
    [_parameters syncWithController:_controller params:params];
    // The controller makes a new state object for each change.
    NSDictionary* state = _controller.projectState;
    if (state != _copiedProjectState) {
        _copiedProjectState = state;
        self.projectState = state;
    }
}

- (void)hostLatencyChanged {
    [self willChangeValueForKey:@"latency"];
    _latency.store(_controller.hostLatency);
    [self didChangeValueForKey:@"latency"];
}

/// Hosts may set the transport block after allocating, so this is retried on
/// every tick until there is one. Main thread.
- (void)cacheTransportBlock {
    if (_transportBlockPointer.load(std::memory_order_relaxed)) return;
    AUHostTransportStateBlock block = self.transportStateBlock;
    if (!block) return;
    _transportBlock = block;
    _transportBlockPointer.store((__bridge void*)block, std::memory_order_release);
}

// ─── Properties ──────────────────────────────────────────────────────────────

- (AUAudioUnitBusArray*)inputBusses {
    return _inputBusArray;
}

- (AUAudioUnitBusArray*)outputBusses {
    return _outputBusArray;
}

- (AUParameterTree*)parameterTree {
    return _parameters.tree;
}

/// Mono or stereo in; stereo out, or mono out for mono in.
- (NSArray<NSNumber*>*)channelCapabilities {
    return @[@1, @1, @1, @2, @2, @2];
}

- (BOOL)shouldChangeToFormat:(AVAudioFormat*)format forBus:(AUAudioUnitBus*)bus {
    return format.isStandard && format.channelCount >= 1 && format.channelCount <= 2 &&
           [super shouldChangeToFormat:format forBus:bus];
}

- (NSTimeInterval)latency {
    return _latency.load();
}

- (void)setShouldBypassEffect:(BOOL)shouldBypassEffect {
    [super setShouldBypassEffect:shouldBypassEffect];
    _bypassed.store(shouldBypassEffect);
}

// ─── State ───────────────────────────────────────────────────────────────────

- (NSDictionary<NSString*, id>*)fullState {
    NSMutableDictionary* state = [[super fullState] mutableCopy] ?: [NSMutableDictionary dictionary];
    NSDictionary* project = self.projectState;
    if (project) state[kProjectStateKey] = project;
    return state;
}

- (void)setFullState:(NSDictionary<NSString*, id>*)fullState {
    NSDictionary* project = fullState[kProjectStateKey];
    if ([project isKindOfClass:[NSDictionary class]]) {
        // The project state holds every param, and restoring a button's value
        // would press it, so the parameter values the base class saved are
        // left out. The tree shows the restored values once they're applied.
        NSMutableDictionary* rest = [fullState mutableCopy];
        [rest removeObjectForKey:@kAUPresetDataKey];
        [super setFullState:rest];
        self.projectState = project;
        __weak HelloA2aAudioUnit* weakSelf = self;
        void (^restore)(void) = ^{
            [weakSelf.controller restoreProjectState:project];
        };
        if ([NSThread isMainThread]) {
            restore();
        } else {
            dispatch_async(dispatch_get_main_queue(), restore);
        }
        return;
    }
    [super setFullState:fullState];
}

// ─── Render ──────────────────────────────────────────────────────────────────

- (BOOL)allocateRenderResourcesAndReturnError:(NSError**)outError {
    if (![super allocateRenderResourcesAndReturnError:outError]) return NO;
    AVAudioFormat* input = _inputBus.format;
    AVAudioFormat* output = _outputBus.format;
    _maxFrames = self.maximumFramesToRender;
    _inputBuffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:input frameCapacity:_maxFrames];
    _outputBuffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:output frameCapacity:_maxFrames];
    _bypassBuffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:output frameCapacity:_maxFrames];
    if (input.sampleRate != output.sampleRate || !_inputBuffer || !_outputBuffer || !_bypassBuffer ||
        !_host->allocate(output.sampleRate, (int)input.channelCount, (int)output.channelCount, (int)_maxFrames)) {
        if (outError) *outError = [NSError errorWithDomain:NSOSStatusErrorDomain code:kAudioUnitErr_FormatNotSupported userInfo:nil];
        [self deallocateRenderResources];
        return NO;
    }
    _inputList = _inputBuffer.mutableAudioBufferList;
    _bypassList = _bypassBuffer.mutableAudioBufferList;
    _inputChannels = _inputBuffer.floatChannelData;
    _outputChannels = _outputBuffer.floatChannelData;
    _outputChannelCount = output.channelCount;
    _bypassed.store(self.shouldBypassEffect);
    __weak HelloA2aAudioUnit* weakSelf = self;
    dispatch_async(dispatch_get_main_queue(), ^{
        [weakSelf cacheTransportBlock];
    });
    return YES;
}

- (void)deallocateRenderResources {
    _host->deallocate();
    _inputList = nullptr;
    _bypassList = nullptr;
    _inputChannels = nullptr;
    _outputChannels = nullptr;
    _outputChannelCount = 0;
    _inputBuffer = nil;
    _outputBuffer = nil;
    _bypassBuffer = nil;
    [super deallocateRenderResources];
}

- (AUInternalRenderBlock)internalRenderBlock {
    // Unretained: hosts stop rendering before they release the unit.
    __unsafe_unretained HelloA2aAudioUnit* unit = self;
    HelloA2aHostAudio* host = _host.get();
    HelloA2aAUParameterQueue* parameters = _parameters.queue;
    return ^AUAudioUnitStatus(AudioUnitRenderActionFlags* actionFlags, const AudioTimeStamp* timestamp,
                              AUAudioFrameCount frameCount, NSInteger outputBusNumber, AudioBufferList* outputData,
                              const AURenderEvent* realtimeEventListHead,
                              AURenderPullInputBlock __unsafe_unretained pullInputBlock) {
        AudioBufferList* inputList = unit->_inputList;
        if (!inputList) return kAudioUnitErr_Uninitialized;
        if (frameCount > unit->_maxFrames) return kAudioUnitErr_TooManyFramesToProcess;
        parameters->push_events(realtimeEventListHead);

        const AudioBufferList* input = nullptr;
        if (pullInputBlock) {
            for (UInt32 b = 0; b < inputList->mNumberBuffers; ++b) {
                inputList->mBuffers[b].mData = unit->_inputChannels[b];
                inputList->mBuffers[b].mDataByteSize = frameCount * sizeof(float);
            }
            AudioUnitRenderActionFlags pullFlags = 0;
            if (pullInputBlock(&pullFlags, timestamp, frameCount, 0, inputList) == noErr) input = inputList;
        }

        // Hosts may pass no output buffers for the unit to fill its own.
        for (UInt32 b = 0; b < outputData->mNumberBuffers; ++b) {
            if (!outputData->mBuffers[b].mData && b < unit->_outputChannelCount) {
                outputData->mBuffers[b].mData = unit->_outputChannels[b];
            }
            outputData->mBuffers[b].mDataByteSize = frameCount * sizeof(float);
        }

        if (void* pointer = unit->_transportBlockPointer.load(std::memory_order_acquire)) {
            __unsafe_unretained AUHostTransportStateBlock transportBlock = (__bridge AUHostTransportStateBlock)pointer;
            AUHostTransportStateFlags flags = 0;
            if (transportBlock(&flags, nullptr, nullptr, nullptr)) {
                host->set_transport_moving((flags & AUHostTransportStateMoving) != 0);
            }
        }

        bool bypassed = unit->_bypassed.load(std::memory_order_relaxed);
        if (bypassed) {
            // The track's audio passes through, but the model keeps listening
            // (into a scratch buffer) so it picks up in context afterwards.
            AudioBufferList* scratch = unit->_bypassList;
            for (UInt32 b = 0; b < scratch->mNumberBuffers; ++b) {
                scratch->mBuffers[b].mDataByteSize = frameCount * sizeof(float);
            }
            host->render(input, scratch, frameCount);
            for (UInt32 b = 0; b < outputData->mNumberBuffers; ++b) {
                float* out = static_cast<float*>(outputData->mBuffers[b].mData);
                const void* in = input ? input->mBuffers[std::min(b, input->mNumberBuffers - 1)].mData : nullptr;
                if (!in) {
                    std::memset(out, 0, frameCount * sizeof(float));
                } else if (in != out) {
                    std::memcpy(out, in, frameCount * sizeof(float));
                }
            }
            if (!input) *actionFlags |= kAudioUnitRenderAction_OutputIsSilence;
            return noErr;
        }

        if (!host->render(input, outputData, frameCount)) {
            *actionFlags |= kAudioUnitRenderAction_OutputIsSilence;
        }
        return noErr;
    };
}

@end

// ─── View controller ─────────────────────────────────────────────────────────

/// Takes ⌘⇧D for the developer drawer, which the app has in its View menu.
@interface HelloA2aAUView : NSView
@property (nonatomic, copy) void (^toggleDevDrawer)(void);
@end

@implementation HelloA2aAUView

- (BOOL)performKeyEquivalent:(NSEvent*)event {
    NSEventModifierFlags modifiers = event.modifierFlags & (NSEventModifierFlagCommand | NSEventModifierFlagShift |
                                                           NSEventModifierFlagOption | NSEventModifierFlagControl);
    if (modifiers == (NSEventModifierFlagCommand | NSEventModifierFlagShift) &&
        [event.charactersIgnoringModifiers.lowercaseString isEqualToString:@"d"] && self.toggleDevDrawer) {
        self.toggleDevDrawer();
        return YES;
    }
    return [super performKeyEquivalent:event];
}

@end

@implementation HelloA2aAUViewController {
    HelloA2aAudioUnit* _audioUnit;
}

- (AUAudioUnit*)createAudioUnitWithComponentDescription:(AudioComponentDescription)description error:(NSError**)error {
    _audioUnit = [[HelloA2aAudioUnit alloc] initWithComponentDescription:description options:0 error:error];
    __weak HelloA2aAUViewController* weakSelf = self;
    dispatch_async(dispatch_get_main_queue(), ^{
        [weakSelf showController];
    });
    return _audioUnit;
}

- (void)loadView {
    HelloA2aAUView* view = [[HelloA2aAUView alloc] initWithFrame:NSMakeRect(0, 0, kViewSize.width, kViewSize.height)];
    __weak HelloA2aAUViewController* weakSelf = self;
    view.toggleDevDrawer = ^{
        [weakSelf toggleDevDrawer];
    };
    self.view = view;
    self.preferredContentSize = kViewSize;
    [self showController];
}

/// Once there's both a view and an audio unit, whichever comes first.
- (void)showController {
    if (!self.isViewLoaded || !_audioUnit) return;
    HelloA2aAUController* controller = _audioUnit.controller;
    if (controller.parentViewController == self) return;
    [self addChildViewController:controller];
    controller.view.frame = self.view.bounds;
    controller.view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [self.view addSubview:controller.view];
}

- (void)toggleDevDrawer {
    [_audioUnit.controller toggleDevDrawer:nil];
}

@end
