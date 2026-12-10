// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Magenta RT AUv3 Audio Unit — decoder transformer generator (no audio input).
// Uses sequence-layers exported .mlxfn for autoregressive generation.

#import "MagentaRT_AudioUnit.h"
#import "MagentaRTAppController.h"
#import "MagentaSettings.h"
#import <AVFoundation/AVFoundation.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import "MagentaModelManager.h"
#import "MagentaModelDownloader.h"
#include "magenta_paths.h"
#include "audio_level_processor.h"

using magentart::core::EngineMetrics;

@interface MagentaRTAudioUnit ()
#if MAGENTART_DEBUG_LOG
@property (nonatomic, copy) void (^debugLogHandler)(NSString *);
#endif
@property (nonatomic, strong) NSMutableArray* logHistory;
@end

@implementation MagentaRTAudioUnit {
    RealtimeRunner _engine;
    AUParameterTree* _parameterTree;
    AUAudioUnitBus* _outputBus;
    AUAudioUnitBusArray* _outputBusArray;
    BOOL _modelLoaded;
    AudioConverterRef _resampler;
    float* _resampleBufferL;
    float* _resampleBufferR;
    float* _resampleBufferInterleaved;
    BOOL _isOffline;                 // current state, read by render block
    // Transport and musical context block caching. The host may set these after
    // internalRenderBlock is called, so we can't capture them there. The
    // metrics timer (main thread) caches them once they appear. We keep a
    // strong reference so the blocks stay alive even if the host later
    // sets the property to nil (e.g. during/after offline export).
    AUHostTransportStateBlock _retainedTransportBlock;
    void* _transportBlockPtr;        // raw pointer for render thread (no ARC)
    AUHostMusicalContextBlock _retainedMusicalContextBlock;
    void* _musicalContextBlockPtr;   // raw pointer for render thread (no ARC)
    NSMutableArray* _pendingLogs;
    std::atomic<bool> _midiNotes[128];
    magentart::common::AudioLevelProcessor _levelProcessor;
}

// Fallback init — the extension system may call plain init before the factory method.
// Redirect to the designated initializer with our registered component description.
- (instancetype)init {
    AudioComponentDescription desc = {
        .componentType = kAudioUnitType_MusicDevice,
        .componentSubType = 'MGRT',
        .componentManufacturer = 'Goog',
        .componentFlags = 0,
        .componentFlagsMask = 0
    };
    return [self initWithComponentDescription:desc options:0 error:nil];
}

- (instancetype)initWithComponentDescription:(AudioComponentDescription)componentDescription
                                     options:(AudioComponentInstantiationOptions)options
                                       error:(NSError**)outError {
    self = [super initWithComponentDescription:componentDescription
                                       options:options
                                         error:outError];
    if (!self) return nil;

    _modelLoaded = NO;

    for (int i = 0; i < 128; i++) {
        _midiNotes[i].store(false, std::memory_order_relaxed);
    }

    auto makeParam = ^(NSString* ident, NSString* name, AUParameterAddress addr, float min, float max, float def) {
        AUParameter* p = [AUParameterTree
            createParameterWithIdentifier:ident name:name address:addr min:min max:max
            unit:kAudioUnitParameterUnit_Generic unitName:nil
            flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
            valueStrings:nil dependentParameters:nil];
        p.value = def;
        return p;
    };

    AUParameter* tempParam = makeParam(@"temperature", @"Temperature", MagentaParamTemperature, 0.0, 3.0, 1.3);
    AUParameter* topkParam = makeParam(@"topk", @"Top-K", MagentaParamTopK, 1, 1024, 40);
    AUParameter* cfgMusicCoCaParam = makeParam(@"cfgmusiccoca", @"Prompt Adherence", MagentaParamCfgMusicCoCa, -1.0, 7.0, 3.0);
    AUParameter* cfgNotesParam = makeParam(@"cfgnotes", @"Note Adherence", MagentaParamCfgNotes, -1.0, 7.0, 1.0);
    AUParameter* volParam = makeParam(@"volume", @"Volume", MagentaParamVolume, -60.0, 12.0, 0.0);

    AUParameter* muteParam = [AUParameterTree
        createParameterWithIdentifier:@"mute" name:@"Mute" address:MagentaParamMute min:0.0 max:1.0
        unit:kAudioUnitParameterUnit_Boolean unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:nil dependentParameters:nil];
    muteParam.value = 0.0;

    AUParameter* unmaskWidthParam = makeParam(@"unmaskwidth", @"Unmask width", MagentaParamUnmaskWidth, 0, 127, 0);

    NSUserDefaults* defaults = [NSUserDefaults standardUserDefaults];
    float savedBufSize = [defaults objectForKey:@"MagentaRT_AU_BufferSize"] ? [defaults floatForKey:@"MagentaRT_AU_BufferSize"] : 0.0f;

    AUParameter* bufSizeParam = [AUParameterTree
        createParameterWithIdentifier:@"buffersize" name:@"Buffer Size" address:MagentaParamBufferSize min:0.0 max:2.0
        unit:kAudioUnitParameterUnit_Indexed unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:@[@"2048", @"4096", @"8192"] dependentParameters:nil];
    bufSizeParam.value = savedBufSize;

    // Initialize C++ engine's buffer size to match
    size_t initialCap = 8192;
    if (savedBufSize < 0.5f) initialCap = 2048;
    else if (savedBufSize < 1.5f) initialCap = 4096;
    _engine.set_buffer_size(initialCap);

    _engine.set_latency_comp(true);

    AUParameter* latencyCompParam = [AUParameterTree
        createParameterWithIdentifier:@"latencycomp" name:@"Latency Comp" address:MagentaParamLatencyComp min:0.0 max:1.0
        unit:kAudioUnitParameterUnit_Boolean unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:nil dependentParameters:nil];
    latencyCompParam.value = 1.0; // Default on

    // Blend weight parameters (addresses 10-15)
    NSMutableArray* weightParams = [NSMutableArray array];
    for (int i = 0; i < 6; i++) {
        NSString* ident = [NSString stringWithFormat:@"weight_%d", i];
        NSString* name = [NSString stringWithFormat:@"Weight %d", i];
        [weightParams addObject:makeParam(ident, name, 10 + i, 0.0, 1.0, 0.0)];
    }

    // Reset state (edge-detected boolean, address 31)
    AUParameter* resetParam = [AUParameterTree
        createParameterWithIdentifier:@"resetstate" name:@"Reset State" address:MagentaParamResetState min:0.0 max:1.0
        unit:kAudioUnitParameterUnit_Boolean unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:nil dependentParameters:nil];
    resetParam.value = 0.0;

    // Bypass (address 32)
    AUParameter* bypassParam = [AUParameterTree
        createParameterWithIdentifier:@"bypass" name:@"Bypass" address:MagentaParamBypass min:0.0 max:1.0
        unit:kAudioUnitParameterUnit_Boolean unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:nil dependentParameters:nil];
    bypassParam.value = 0.0;

    // Drumless (address 39)
    AUParameter* drumlessParam = [AUParameterTree
        createParameterWithIdentifier:@"drumless" name:@"Filter Drums" address:MagentaParamDrumless min:0.0 max:1.0
        unit:kAudioUnitParameterUnit_Boolean unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:nil dependentParameters:nil];
    drumlessParam.value = 0.0;

    AUParameter* midiGateParam = [AUParameterTree
        createParameterWithIdentifier:@"midigate" name:@"MIDI Gate" address:MagentaParamMidiGate min:0.0 max:1.0
        unit:kAudioUnitParameterUnit_Boolean unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:nil dependentParameters:nil];
    midiGateParam.value = 0.0;

    AUParameter* onsetModeParam = [AUParameterTree
        createParameterWithIdentifier:@"onsetmode" name:@"Onset Mode" address:MagentaParamOnsetMode min:0.0 max:1.0
        unit:kAudioUnitParameterUnit_Indexed unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:@[@"Mask", @"Unmask"] dependentParameters:nil];
    onsetModeParam.value = 0.0;

    // Seed Rotation (address 47)
    AUParameter* seedRotationParam = [AUParameterTree
        createParameterWithIdentifier:@"seedrotation" name:@"Seed Rotation" address:MagentaParamSeedRotation min:0.0 max:1000.0
        unit:kAudioUnitParameterUnit_Indexed unitName:nil
        flags:kAudioUnitParameterFlag_IsWritable | kAudioUnitParameterFlag_IsReadable
        valueStrings:nil dependentParameters:nil];
    seedRotationParam.value = 0.0;

    AUParameter* cfgDrumsParam = makeParam(@"cfgdrums", @"Drums Adherence", MagentaParamCfgDrums, -1.0, 7.0, 1.0);

    NSMutableArray* allParams = [NSMutableArray arrayWithArray:@[
        tempParam, topkParam, cfgMusicCoCaParam, cfgNotesParam, volParam, muteParam, unmaskWidthParam, bufSizeParam, latencyCompParam,
        cfgDrumsParam
    ]];
    [allParams addObjectsFromArray:weightParams];
    [allParams addObjectsFromArray:@[resetParam, bypassParam, seedRotationParam]];
    [allParams addObject:drumlessParam];
    [allParams addObject:midiGateParam];
    [allParams addObject:onsetModeParam];

    _parameterTree = [AUParameterTree createTreeWithChildren:allParams];

    __unsafe_unretained MagentaRTAudioUnit* weakSelf = self;
    _parameterTree.implementorValueObserver = ^(AUParameter* param, AUValue value) {
        if (param.address == MagentaParamTemperature) weakSelf->_engine.set_temperature(value);
        else if (param.address == MagentaParamTopK) weakSelf->_engine.set_top_k((int)value);
        else if (param.address == MagentaParamCfgMusicCoCa) weakSelf->_engine.set_cfg_musiccoca(value);
        else if (param.address == MagentaParamCfgNotes) weakSelf->_engine.set_cfg_notes(value);
        else if (param.address == MagentaParamVolume) weakSelf->_engine.set_volume_db(value);
        else if (param.address == MagentaParamMute) weakSelf->_engine.set_mute(value > 0.5f);
        else if (param.address == MagentaParamUnmaskWidth) weakSelf->_engine.set_unmask_width((int)value);
        else if (param.address == MagentaParamBufferSize) {
            size_t cap = 8192;
            if (value < 0.5f) cap = 2048;
            else if (value < 1.5f) cap = 4096;
            weakSelf->_engine.set_buffer_size(cap);
            [[NSUserDefaults standardUserDefaults] setFloat:value forKey:@"MagentaRT_AU_BufferSize"];
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf willChangeValueForKey:@"latency"];
                [weakSelf didChangeValueForKey:@"latency"];
            });
        }
        else if (param.address == MagentaParamLatencyComp) {
            weakSelf->_engine.set_latency_comp(value > 0.5f);
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf willChangeValueForKey:@"latency"];
                [weakSelf didChangeValueForKey:@"latency"];
            });
        }
        else if (param.address >= 10 && param.address <= 15) weakSelf->_engine.set_blend_weight((int)param.address - 10, value);
        else if (param.address == MagentaParamResetState) {
            if (value > 0.5f) weakSelf->_engine.trigger_reset();
        }
        else if (param.address == MagentaParamBypass) weakSelf->_engine.set_bypass(value > 0.5f);
        else if (param.address == MagentaParamDrumless) weakSelf->_engine.set_drumless(value > 0.5f);
        else if (param.address == MagentaParamMidiGate) weakSelf->_engine.set_midi_gate_enabled(value > 0.5f);
        else if (param.address == MagentaParamOnsetMode) weakSelf->_engine.set_onset_mode(value > 0.5f);
        else if (param.address == MagentaParamCfgDrums) weakSelf->_engine.set_cfg_drums(value);
        else if (param.address == MagentaParamSeedRotation) weakSelf->_engine.set_seed_rotation((int)value);
    };
    _parameterTree.implementorValueProvider = ^AUValue(AUParameter* param) {
        if (param.address == MagentaParamTemperature) return weakSelf->_engine.get_temperature();
        else if (param.address == MagentaParamTopK) return (AUValue)weakSelf->_engine.get_top_k();
        else if (param.address == MagentaParamCfgMusicCoCa) return weakSelf->_engine.get_cfg_musiccoca();
        else if (param.address == MagentaParamCfgNotes) return weakSelf->_engine.get_cfg_notes();
        else if (param.address == MagentaParamVolume) return weakSelf->_engine.get_volume_db();
        else if (param.address == MagentaParamMute) return weakSelf->_engine.get_mute() ? 1.0f : 0.0f;
        else if (param.address == MagentaParamUnmaskWidth) return (AUValue)weakSelf->_engine.get_unmask_width();
        else if (param.address == MagentaParamBufferSize) {
            size_t cap = weakSelf->_engine.get_buffer_size();
            if (cap <= 2048) return 0.0f;
            if (cap <= 4096) return 1.0f;
            return 2.0f;
        }
        else if (param.address == MagentaParamLatencyComp) return weakSelf->_engine.get_latency_comp() ? 1.0f : 0.0f;
        else if (param.address >= 10 && param.address <= 15) return weakSelf->_engine.get_blend_weight((int)param.address - 10);
        else if (param.address == MagentaParamResetState) return 0.0f; // reset is momentary
        else if (param.address == MagentaParamBypass) return weakSelf->_engine.get_bypass() ? 1.0f : 0.0f;
        else if (param.address == MagentaParamDrumless) return weakSelf->_engine.get_drumless() ? 1.0f : 0.0f;
        else if (param.address == MagentaParamMidiGate) return weakSelf->_engine.get_midi_gate_enabled() ? 1.0f : 0.0f;
        else if (param.address == MagentaParamOnsetMode) return weakSelf->_engine.get_onset_mode() ? 1.0f : 0.0f;
        else if (param.address == MagentaParamCfgDrums) return weakSelf->_engine.get_cfg_drums();
        else if (param.address == MagentaParamSeedRotation) return (AUValue)weakSelf->_engine.get_seed_rotation();
        return 0.0;
    };

    // Output bus: stereo 48000 Hz float
    AVAudioFormat* format = [[AVAudioFormat alloc]
        initStandardFormatWithSampleRate:48000.0 channels:2];
    NSError* busError = nil;
    _outputBus = [[AUAudioUnitBus alloc] initWithFormat:format error:&busError];
    if (busError) {
        if (outError) *outError = busError;
        return nil;
    }
    _outputBusArray = [[AUAudioUnitBusArray alloc] initWithAudioUnit:self
                                                              busType:AUAudioUnitBusTypeOutput
                                                               busses:@[_outputBus]];

    // Load tokenizer and models externally from custom path or ~/Documents/Magenta/resources/ to keep bundle size tiny
    NSString *customResources = [[NSUserDefaults standardUserDefaults] stringForKey:@"MagentaRT_CustomResourcesPath"];
    std::string resourcesPath = customResources ? std::string(customResources.UTF8String) : magentart::paths::get_resources_dir();
    _modelLoaded = _engine.init_assets(resourcesPath.c_str());
    if (_modelLoaded) {
      self.musicCocaModelName = @"musiccoca";
      _engine.load_musiccoca_model(resourcesPath.c_str(), "musiccoca");
    } else {
        NSLog(@"MagentaRT_AU: Failed to load static assets externally from: %s", resourcesPath.c_str());
    }

    self.maximumFramesToRender = 4096;

    return self;
}

- (RealtimeRunner*)engine {
    return &_engine;
}

- (void)pollOfflineState {
    _isOffline = self.isRenderingOffline;

    // Cache the transport block once it becomes available.  The host may
    // set it after internalRenderBlock is called, and may remove it during
    // offline export.  We retain it permanently so the render block can
    // always query transport state.
    if (!_transportBlockPtr) {
        AUHostTransportStateBlock tb = self.transportStateBlock;
        if (tb) {
            _retainedTransportBlock = tb;              // keeps it alive
            _transportBlockPtr = (__bridge void*)tb;   // for render thread
        }
    }

    // Cache the musical context block for the same reasons.
    if (!_musicalContextBlockPtr) {
        AUHostMusicalContextBlock mcb = self.musicalContextBlock;
        if (mcb) {
            _retainedMusicalContextBlock = mcb;
            _musicalContextBlockPtr = (__bridge void*)mcb;
        }
    }
}

- (void)setNoteOn:(uint8_t)note on:(BOOL)on {
    if (note < 128) {
        _midiNotes[note].store(on, std::memory_order_relaxed);
        if (_sharedState) {
            if (on) _sharedState->noteOn(note);
            else _sharedState->noteOff(note);
        }
    }
}

- (NSArray<NSNumber*>*)activeNotes {
    NSMutableArray* notes = [NSMutableArray array];
    for (int i = 0; i < 128; i++) {
        if (_midiNotes[i].load(std::memory_order_relaxed)) {
            [notes addObject:@(i)];
        }
    }
    return notes;
}

- (void)readAudioLevels:(float*)outLeft right:(float*)outRight {
    _levelProcessor.read_and_reset_peaks(*outLeft, *outRight);
}


- (NSTimeInterval)latency {
    return _engine.get_latency_samples() / 48000.0;
}

// Called by the host when switching between online/offline rendering.
// Updates _isOffline immediately so the render block uses blocking reads
// from the very first offline render call.
- (void)setRenderingOffline:(BOOL)renderingOffline {
    [super setRenderingOffline:renderingOffline];
    _isOffline = renderingOffline;
}

- (BOOL)shouldBypassEffect {
    return _engine.get_host_bypass();
}

- (void)setShouldBypassEffect:(BOOL)shouldBypassEffect {
    [super setShouldBypassEffect:shouldBypassEffect];
    _engine.set_host_bypass(shouldBypassEffect);
}

- (void)dealloc {
    _engine.stop();
    _engine.unload();
}

// --- Bus Arrays ---------------------------------------------------------------

- (AUAudioUnitBusArray*)outputBusses {
    return _outputBusArray;
}

// --- Parameter Tree -----------------------------------------------------------

- (AUParameterTree*)parameterTree {
    return _parameterTree;
}

// --- State Serialization ------------------------------------------------------

- (void)applyCustomState:(NSDictionary<NSString *, id> *)state {
    if (state[@"MGRT_Prompts"]) self.prompts = state[@"MGRT_Prompts"];
    if (state[@"MGRT_ModelName"]) self.modelName = state[@"MGRT_ModelName"];
    self.musicCocaModelName = @"musiccoca";
    NSString *customResources = [[NSUserDefaults standardUserDefaults] stringForKey:@"MagentaRT_CustomResourcesPath"];
    std::string loadPathStr = customResources ? std::string(customResources.UTF8String) : magentart::paths::get_resources_dir();
    _engine.load_musiccoca_model(loadPathStr.c_str(), "musiccoca");
    if (state[@"MGRT_PromptSurface"]) self.promptSurfaceState = state[@"MGRT_PromptSurface"];
    if (state[@"MGRT_StatePrefix"]) self.statePrefix = state[@"MGRT_StatePrefix"];

    if (state[@"MGRT_AudioEmbeddings"]) {
        NSDictionary* audioEmbeddings = state[@"MGRT_AudioEmbeddings"];
        for (NSString* key in audioEmbeddings) {
            int index = key.intValue;
            NSData* data = audioEmbeddings[key];
            if (data.length == 768 * sizeof(float)) {
                self->_engine.set_audio_embedding(index, (const float*)data.bytes);
            }
        }
    }

    if (state[@"MGRT_ModelBookmark"]) {
        self.modelBookmark = state[@"MGRT_ModelBookmark"];

        // Resolve security scoped bookmark
        BOOL isStale = NO;
        NSError* error = nil;
        NSURL* url = [NSURL URLByResolvingBookmarkData:self.modelBookmark
                                               options:NSURLBookmarkResolutionWithoutUI | NSURLBookmarkResolutionWithSecurityScope
                                         relativeToURL:nil
                                   bookmarkDataIsStale:&isStale
                                                 error:&error];
        if (url && [url startAccessingSecurityScopedResource]) {
            NSString* path = url.path;
            BOOL isDir = NO;
            [[NSFileManager defaultManager] fileExistsAtPath:path isDirectory:&isDir];

            NSString* mlxfnPath = nil;
            if ([path hasSuffix:@".mlxfn"]) {
                mlxfnPath = path;
            } else if (isDir) {
                NSArray *contents = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:path error:nil];
                for (NSString *file in contents) {
                    if ([file hasSuffix:@".mlxfn"]) {
                        mlxfnPath = [path stringByAppendingPathComponent:file];
                        break;
                    }
                }
            }

            if (mlxfnPath) {
                // Skip reload if the engine already has a model loaded —
                // setFullState: can be called during parameter automation
                // (undo management) and must not tear down a running model.
                if (self->_engine.is_loaded()) {
                    [url stopAccessingSecurityScopedResource];
                } else {
                // Perform async load so we don't block AU initialization
                dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
                    BOOL success = self->_engine.load_model(mlxfnPath.UTF8String);
                    if (success) {
                        if (self.prompts) {
                            std::vector<std::string> std_texts;
                            std::vector<float> std_weights;
                            for (NSDictionary* p in self.prompts) {
                                NSString* text = p[@"text"];
                                NSNumber* weight = p[@"weight"];
                                BOOL isValid = [text isKindOfClass:[NSString class]] && [weight isKindOfClass:[NSNumber class]];
                                std_texts.push_back(isValid ? text.UTF8String : "");
                                std_weights.push_back(isValid ? weight.floatValue : 0.0f);
                            }
                            self->_engine.set_text_prompts(std_texts, std_weights);
                            self->_engine.set_blend_weights(std_weights.data(), (int)std_weights.size());
                            // Sync to AU parameter tree
                            dispatch_async(dispatch_get_main_queue(), ^{
                                for (int i = 0; i < (int)std_weights.size() && i < 6; i++) {
                                    AUParameter* wp = [self->_parameterTree parameterWithAddress:10 + i];
                                    if (wp) [wp setValue:std_weights[i] originator:nil];
                                }
                            });
                        }
                        NSLog(@"MagentaRT_AU: Successfully auto-loaded model from bookmark.");

                        // Load SpectroStream encoder: model dir → external spectrostream → bundle
                        NSString* parentDir = [mlxfnPath stringByDeletingLastPathComponent];
                        NSString* encoderName = @(magentart::paths::SPECTROSTREAM_ENCODER_NAME);
                        NSString* spectrostreamPath = [parentDir stringByAppendingPathComponent:[encoderName stringByAppendingPathExtension:@"mlxfn"]];
                        if ([[NSFileManager defaultManager] fileExistsAtPath:spectrostreamPath]) {
                            NSLog(@"MagentaRT_AU: Auto-loading spectrostream encoder from model dir: %@", spectrostreamPath.lastPathComponent);
                            self->_engine.load_prefill_model(spectrostreamPath.UTF8String, nullptr);
                        } else {
                            std::string extPath = magentart::paths::get_spectrostream_encoder_path();
                            NSString* extNSPath = [NSString stringWithUTF8String:extPath.c_str()];
                            if ([[NSFileManager defaultManager] fileExistsAtPath:extNSPath]) {
                                NSLog(@"MagentaRT_AU: Auto-loading spectrostream encoder from external path: %@", extNSPath);
                                self->_engine.load_prefill_model(extNSPath.UTF8String, nullptr);
                            } else {
                                NSString* fallbackPath = [[NSBundle bundleForClass:[self class]] pathForResource:encoderName ofType:@"mlxfn"];
                                if (fallbackPath) {
                                    NSLog(@"MagentaRT_AU: Auto-loading spectrostream encoder from bundle: %@", fallbackPath.lastPathComponent);
                                    self->_engine.load_prefill_model(fallbackPath.UTF8String, nullptr);
                                }
                            }
                        }
                        dispatch_async(dispatch_get_main_queue(), ^{
                            if (self.modelLoadedCallback) {
                                self.modelLoadedCallback(mlxfnPath.lastPathComponent);
                            }
                        });
                    } else {
                        NSLog(@"MagentaRT_AU: Failed to auto-load model from bookmark.");
                    }
                    [url stopAccessingSecurityScopedResource];
                });
                } // else (not already loaded)
            } else {
                [url stopAccessingSecurityScopedResource];
            }
        } else {
            NSLog(@"MagentaRT_AU: Failed to resolve bookmark: %@", error);
        }
    }
}

- (NSDictionary<NSString *,id> *)fullState {
    NSMutableDictionary *state = [[super fullState] mutableCopy];
    if (!state) state = [NSMutableDictionary dictionary];

    if (self.prompts) state[@"MGRT_Prompts"] = self.prompts;
    if (self.modelName) state[@"MGRT_ModelName"] = self.modelName;
    if (self.musicCocaModelName) state[@"MGRT_MusicCoCaModelName"] = self.musicCocaModelName;
    if (self.modelBookmark) state[@"MGRT_ModelBookmark"] = self.modelBookmark;
    if (self.promptSurfaceState) state[@"MGRT_PromptSurface"] = self.promptSurfaceState;
    if (self.statePrefix) state[@"MGRT_StatePrefix"] = self.statePrefix;

    NSMutableDictionary* audioEmbeddings = [NSMutableDictionary dictionary];
    for (int i = 0; i < 6; ++i) {
        float buffer[768];
        if (self->_engine.get_audio_embedding(i, buffer)) {
            NSData* data = [NSData dataWithBytes:buffer length:768 * sizeof(float)];
            audioEmbeddings[[NSString stringWithFormat:@"%d", i]] = data;
        }
    }
    if (audioEmbeddings.count > 0) state[@"MGRT_AudioEmbeddings"] = audioEmbeddings;

    return state;
}

- (void)setFullState:(NSDictionary<NSString *,id> *)state {
    [super setFullState:state];
    [self applyCustomState:state];
}

- (NSDictionary<NSString *,id> *)fullStateForDocument {
    NSMutableDictionary *state = [[super fullStateForDocument] mutableCopy];
    if (!state) state = [NSMutableDictionary dictionary];

    if (self.prompts) state[@"MGRT_Prompts"] = self.prompts;
    if (self.modelName) state[@"MGRT_ModelName"] = self.modelName;
    if (self.modelBookmark) state[@"MGRT_ModelBookmark"] = self.modelBookmark;
    if (self.promptSurfaceState) state[@"MGRT_PromptSurface"] = self.promptSurfaceState;

    NSMutableDictionary* audioEmbeddings = [NSMutableDictionary dictionary];
    for (int i = 0; i < 6; ++i) {
        float buffer[768];
        if (self->_engine.get_audio_embedding(i, buffer)) {
            NSData* data = [NSData dataWithBytes:buffer length:768 * sizeof(float)];
            audioEmbeddings[[NSString stringWithFormat:@"%d", i]] = data;
        }
    }
    if (audioEmbeddings.count > 0) state[@"MGRT_AudioEmbeddings"] = audioEmbeddings;

    return state;
}

- (void)setFullStateForDocument:(NSDictionary<NSString *,id> *)state {
    [super setFullStateForDocument:state];
    [self applyCustomState:state];
}


// --- Lifecycle ----------------------------------------------------------------

- (BOOL)allocateRenderResourcesAndReturnError:(NSError**)outError {
    if (![super allocateRenderResourcesAndReturnError:outError]) return NO;

    [self pollOfflineState]; // Cache transport block early!
    NSString* logMsg = @"allocateRenderResourcesAndReturnError called";
    if (!self.logHistory) {
        self.logHistory = [NSMutableArray array];
    }
    [self.logHistory addObject:logMsg];
    if (self.logHistory.count > 1000) {
        [self.logHistory removeObjectAtIndex:0];
    }

#if MAGENTART_DEBUG_LOG
    if (self.debugLogHandler) {
        self.debugLogHandler(logMsg);
    }
#endif

    if (!_modelLoaded) {
        NSLog(@"MagentaRT_AU: Assets not fully loaded, but continuing allocation to allow UI interaction.");
    }


    double outSampleRate = self.outputBusses[0].format.sampleRate;
    if (std::abs(outSampleRate - 48000.0) > 1.0) {
        AudioStreamBasicDescription outDesc = *self.outputBusses[0].format.streamDescription;
        AudioStreamBasicDescription inDesc;
        inDesc.mSampleRate = 48000.0;
        inDesc.mFormatID = kAudioFormatLinearPCM;
        inDesc.mFormatFlags = static_cast<UInt32>(kAudioFormatFlagIsFloat) | static_cast<UInt32>(kAudioFormatFlagsNativeEndian);
        inDesc.mBytesPerPacket = 8;
        inDesc.mFramesPerPacket = 1;
        inDesc.mBytesPerFrame = 8;
        inDesc.mChannelsPerFrame = 2;
        inDesc.mBitsPerChannel = 32;

        OSStatus err = AudioConverterNew(&inDesc, &outDesc, &_resampler);
        if (err != noErr) {
            NSLog(@"MagentaRT_AU: AudioConverterNew failed with error %d", (int)err);
            if (outError) *outError = [NSError errorWithDomain:NSOSStatusErrorDomain code:err userInfo:nil];
            return NO;
        }

        // maximumFramesToRender could be max from host like 4096.
        // 8192 is safe up to ~96kHz -> 44.1kHz downsampling blocks
        _resampleBufferL = (float*)calloc(8192, sizeof(float));
        _resampleBufferR = (float*)calloc(8192, sizeof(float));
        _resampleBufferInterleaved = (float*)calloc(16384, sizeof(float));
    }

    _engine.start();
    return YES;
}

- (void)deallocateRenderResources {
    _engine.stop();
    if (_resampler) {
        AudioConverterDispose(_resampler);
        _resampler = NULL;
    }
    if (_resampleBufferL) {
        free(_resampleBufferL);
        _resampleBufferL = NULL;
    }
    if (_resampleBufferR) {
        free(_resampleBufferR);
        _resampleBufferR = NULL;
    }
    [super deallocateRenderResources];
}

// --- Render -------------------------------------------------------------------

struct ResamplerContext {
    RealtimeRunner* engine;
    float* tempL;
    float* tempR;
    float* tempInterleaved;
    UInt32 maxFrames;
    bool blocking;
};

static OSStatus ConverterDataProc(AudioConverterRef inAudioConverter,
                                  UInt32 *ioNumberDataPackets,
                                  AudioBufferList *ioData,
                                  AudioStreamPacketDescription **outDataPacketDescription,
                                  void *inUserData) {
    ResamplerContext* ctx = (ResamplerContext*)inUserData;

    UInt32 framesToRead = *ioNumberDataPackets;
    if (framesToRead > ctx->maxFrames) {
        framesToRead = ctx->maxFrames;
    }

    if (framesToRead == 0) {
        return noErr;
    }

    ctx->engine->read_audio_stereo(ctx->tempL, ctx->tempR, framesToRead,
                                    ctx->blocking);

    // Interleave data
    float* interleaved = ctx->tempInterleaved;
    for (UInt32 i = 0; i < framesToRead; ++i) {
        interleaved[i * 2] = ctx->tempL[i];
        interleaved[i * 2 + 1] = ctx->tempR[i];
    }

    ioData->mBuffers[0].mData = interleaved;
    ioData->mBuffers[0].mDataByteSize = framesToRead * 2 * sizeof(float);
    ioData->mBuffers[0].mNumberChannels = 2;

    *ioNumberDataPackets = framesToRead;

    if (outDataPacketDescription) {
        *outDataPacketDescription = NULL;
    }

    return noErr;
}

- (AUInternalRenderBlock)internalRenderBlock {
    // Capture raw pointers — safe: their lifetimes span allocate → deallocate.
    __unsafe_unretained MagentaRTAudioUnit* unsafeSelf = self;
    RealtimeRunner* engine = &_engine;

    // Snapshot offline state for blocking reads.
    _isOffline = self.isRenderingOffline;

    __block BOOL wasPlaying = YES;
    __block BOOL wasResetHigh = NO;
    __block BOOL wasBeatZero = NO;
    __block BOOL wasDawPlaying = NO;

    return ^AUAudioUnitStatus(AudioUnitRenderActionFlags* actionFlags,
                               const AudioTimeStamp* timestamp,
                               AUAudioFrameCount frameCount,
                               NSInteger outputBusNumber,
                               AudioBufferList* outputData,
                               const AURenderEvent* realtimeEventListHead,
                               AURenderPullInputBlock __unsafe_unretained pullInputBlock) {

        // Read pointers dynamically to avoid capturing NULL if called before allocate.
        AudioConverterRef resampler = unsafeSelf->_resampler;
        float* tempL = unsafeSelf->_resampleBufferL;
        float* tempR = unsafeSelf->_resampleBufferR;
        float* tempInterleaved = unsafeSelf->_resampleBufferInterleaved;
        // Process parameter and MIDI events
        for (const AURenderEvent* event = realtimeEventListHead;
             event != nullptr; event = event->head.next) {
            if (event->head.eventType == AURenderEventParameter) {
                const AUParameterEvent& paramEvent = event->parameter;
                if (paramEvent.parameterAddress == 0) engine->set_temperature(paramEvent.value);
                else if (paramEvent.parameterAddress == 1) engine->set_top_k((int)paramEvent.value);
                else if (paramEvent.parameterAddress == 3) engine->set_cfg_musiccoca(paramEvent.value);
                else if (paramEvent.parameterAddress == 4) engine->set_cfg_notes(paramEvent.value);
                else if (paramEvent.parameterAddress == 5) engine->set_volume_db(paramEvent.value);
                else if (paramEvent.parameterAddress == 6) engine->set_mute(paramEvent.value > 0.5f);
                else if (paramEvent.parameterAddress == 7) engine->set_unmask_width((int)paramEvent.value);
                else if (paramEvent.parameterAddress == 8) {
                    size_t cap = 8192;
                    if (paramEvent.value < 0.5f) cap = 2048;
                    else if (paramEvent.value < 1.5f) cap = 4096;
                    engine->set_buffer_size(cap);
                }
                else if (paramEvent.parameterAddress == 9) {
                    engine->set_latency_comp(paramEvent.value > 0.5f);
                }
                else if (paramEvent.parameterAddress >= 10 && paramEvent.parameterAddress <= 15) engine->set_blend_weight((int)paramEvent.parameterAddress - 10, paramEvent.value);
                else if (paramEvent.parameterAddress == 31) {
                    bool isHigh = paramEvent.value > 0.5f;
                    if (isHigh && !wasResetHigh) engine->trigger_reset();
                    wasResetHigh = isHigh;
                }
                else if (paramEvent.parameterAddress == 32) {
                    engine->set_bypass(paramEvent.value > 0.5f);
                }
                else if (paramEvent.parameterAddress == 39) {
                    engine->set_drumless(paramEvent.value > 0.5f);
                }
                else if (paramEvent.parameterAddress == 45) engine->set_midi_gate_enabled(paramEvent.value > 0.5f);
                else if (paramEvent.parameterAddress == 46) engine->set_onset_mode(paramEvent.value > 0.5f);
                else if (paramEvent.parameterAddress == 48) engine->set_cfg_drums(paramEvent.value);
            } else if (event->head.eventType == AURenderEventMIDI) {
                const AUMIDIEvent& midiEvent = event->MIDI;
                uint8_t status = midiEvent.data[0] & 0xF0;
                uint8_t note = midiEvent.data[1];
                uint8_t velocity = midiEvent.data[2];
                if (status == 0x90 && velocity > 0) { // Note On
                    engine->set_note_on(note);
                    if (note < 128) unsafeSelf->_midiNotes[note].store(true, std::memory_order_relaxed);
                    if (unsafeSelf->_sharedState) unsafeSelf->_sharedState->noteOn(note);
                } else if (status == 0x80 || (status == 0x90 && velocity == 0)) { // Note Off
                    engine->set_note_off(note);
                    if (note < 128) unsafeSelf->_midiNotes[note].store(false, std::memory_order_relaxed);
                    if (unsafeSelf->_sharedState) unsafeSelf->_sharedState->noteOff(note);
                }

            }
        }

        // Read offline flag from the ivar (plain C memory, no ObjC messaging).
        // Updated every ~200ms by pollOfflineState on the main thread.
        bool isOffline = unsafeSelf->_isOffline;
        engine->set_offline(isOffline);

        // Read the transport block from the cached raw pointer (set once
        // by pollOfflineState on the main thread, never freed).
        __unsafe_unretained AUHostTransportStateBlock transportBlock =
            (__bridge AUHostTransportStateBlock)(unsafeSelf->_transportBlockPtr);

        BOOL isDawPlaying = NO;
        BOOL isPlaying = unsafeSelf->_uiPlaying; // Start with UI play state
        if (transportBlock) {
            AUHostTransportStateFlags flags = 0;
            double currentSamplePosition = 0;
            double cycleStartBeatPosition = 0;
            double cycleEndBeatPosition = 0;
            if (transportBlock(&flags, &currentSamplePosition, &cycleStartBeatPosition, &cycleEndBeatPosition)) {
                isDawPlaying = (flags & AUHostTransportStateMoving) != 0;
                isPlaying = isPlaying || isDawPlaying;
                engine->set_transport_flags((int)flags);
            } else {
                engine->set_transport_flags(-3);
            }
        } else {
            engine->set_transport_flags(-2);
        }

        // If DAW was playing and has now stopped, stop the Audio Unit's playback as well.
        if (wasDawPlaying && !isDawPlaying) {
            unsafeSelf->_uiPlaying = NO;
            isPlaying = NO;
        }
        wasDawPlaying = isDawPlaying;

        // Edge detection from stopped to playing
        if (isPlaying && !wasPlaying) {
            engine->reset_for_playback();
            if (resampler) {
                AudioConverterReset(resampler);
            }
        }
        wasPlaying = isPlaying;

        // Auto-reset when currentBeatPosition is exactly 0. This edge-detects the
        // transition to beat 0.0 so that resets are only triggered once (e.g., when the
        // timeline loops back to start, but not repeatedly if user pauses at the start).
        __unsafe_unretained AUHostMusicalContextBlock musicalContextBlock =
            (__bridge AUHostMusicalContextBlock)(unsafeSelf->_musicalContextBlockPtr);

        if (musicalContextBlock) {
            double currentBeatPosition = 0;
            if (musicalContextBlock(NULL, NULL, NULL, &currentBeatPosition, NULL, NULL)) {
                if (currentBeatPosition == 0.0 && !wasBeatZero) {
                    // Transport-rewind reset (DAW timeline jumped back to
                    // beat 0). Suppressible: a freshly-prefilled context
                    // arms a one-shot skip so re-cuing the DAW after
                    // clicking Audio Prefill / Silent Prefill doesn't wipe
                    // the prefill. User-initiated resets (resetModel,
                    // param 31) take a different path and are never
                    // suppressed.
                    engine->trigger_transport_reset();
                }
                wasBeatZero = (currentBeatPosition == 0.0);
            }
        }

        float* outL = (float*)outputData->mBuffers[0].mData;
        float* outR = outputData->mNumberBuffers > 1 ? (float*)outputData->mBuffers[1].mData : outL;
        // When bypass is active, the engine writes zeros.  Signal
        // OutputIsSilence so the host can stop calling us — this may
        // restore Ableton's pre-export behavior of not rendering while
        // the transport is stopped.
        bool isBypassed = engine->get_bypass();

        if (isPlaying && !isBypassed) {
            if (resampler) {
                ResamplerContext ctx;
                ctx.engine = engine;
                ctx.tempL = tempL;
                ctx.tempR = tempR;
                ctx.tempInterleaved = tempInterleaved;
                ctx.maxFrames = 8192;
                ctx.blocking = isOffline;

                UInt32 outFrames = frameCount;
                OSStatus err = AudioConverterFillComplexBuffer(resampler, ConverterDataProc, &ctx, &outFrames, outputData, NULL);
                if (err != noErr) {
                    NSLog(@"MagentaRT_AU: AudioConverterFillComplexBuffer failed with error %d", (int)err);
                }
            } else {
                engine->read_audio_stereo(outL, outR, frameCount, isOffline);
            }
            unsafeSelf->_levelProcessor.process_block(outL, outR, frameCount);
            if (unsafeSelf->_sharedState) {
                unsafeSelf->_sharedState->levelProcessor.process_block(outL, outR, frameCount);
            }
        } else {
            std::memset(outL, 0, frameCount * sizeof(float));
            if (outputData->mNumberBuffers > 1) {
                std::memset(outR, 0, frameCount * sizeof(float));
            }
            *actionFlags |= kAudioUnitRenderAction_OutputIsSilence;
        }

        return noErr;
    };
}

@end

// --- View Controller (extension principal class) ------------------------------

@interface MagentaRTViewController ()
@end

@implementation MagentaRTViewController {
    MagentaRTAudioUnit* _audioUnit;
    MagentaRTAppController* _appController;
    StandaloneSharedState _sharedState;
}

- (AUAudioUnit*)createAudioUnitWithComponentDescription:(AudioComponentDescription)desc
                                                  error:(NSError**)error {
    _audioUnit = [[MagentaRTAudioUnit alloc] initWithComponentDescription:desc
                                                                  options:0
                                                                    error:error];
    if (_audioUnit) {
        _audioUnit.sharedState = &_sharedState;
        __weak typeof(self) weakSelf = self;
        _audioUnit.modelLoadedCallback = ^(NSString* modelName) {
            __strong typeof(weakSelf) strongSelf = weakSelf;
            if (!strongSelf || !strongSelf->_appController) return;
            [strongSelf->_appController notifyModelLoaded:modelName];
        };
    }
    if (_appController && _audioUnit) {
        _appController.engine = [_audioUnit engine];
    }
    return _audioUnit;
}

- (void)loadView {
    NSView* container = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 1075, 470)];
    container.wantsLayer = YES;
    container.layer.backgroundColor = [NSColor colorWithRed:0.102 green:0.102 blue:0.114 alpha:1.0].CGColor;
    self.view = container;
    self.preferredContentSize = NSMakeSize(1075, 470);

    _appController = [[MagentaRTAppController alloc] init];
    _appController.hostMode = @"auv3";
    _appController.sharedState = &_sharedState;
    if (_audioUnit) {
        _audioUnit.sharedState = &_sharedState;
        _appController.engine = [_audioUnit engine];
    }

    __weak typeof(self) weakSelf = self;
    _appController.togglePlayHandler = ^(NSNumber* value) {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit) return;
        if (value != nil) {
            strongSelf->_audioUnit.uiPlaying = value.boolValue;
        } else {
            strongSelf->_audioUnit.uiPlaying = !strongSelf->_audioUnit.uiPlaying;
        }
        [strongSelf->_appController sendPlayState:strongSelf->_audioUnit.uiPlaying];
    };

    _appController.pollOfflineStateBlock = ^{
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (strongSelf && strongSelf->_audioUnit) {
            [strongSelf->_audioUnit pollOfflineState];
        }
    };

    _appController.readInitialAUParamsBlock = ^NSDictionary* {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit) return nil;
        AUParameterTree* tree = strongSelf->_audioUnit.parameterTree;
        if (!tree) return nil;
        NSMutableDictionary* params = [NSMutableDictionary dictionary];
        int addresses[] = {0,1,3,4,5,6,7,8,9,10,11,12,13,14,15,32,39,45,46,47,48};
        for (int addr : addresses) {
            AUParameter* p = [tree parameterWithAddress:addr];
            if (p) {
                NSString* key = [MagentaSettings paramKeyForAddress:addr];
                if (key) {
                    NSNumber* val = [MagentaSettings paramIsBool:addr] ? @(p.value > 0.5f) : @(p.value);
                    params[key] = val;
                }
            }
        }
        return params;
    };

    _appController.paramChangedHandler = ^(int address, float value) {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit) return;
        AUParameter* p = [strongSelf->_audioUnit.parameterTree parameterWithAddress:address];
        if (p && fabs(p.value - value) > 0.0001f) {
            [p setValue:value originator:nil];
        }
    };

    _appController.syncWeightsHandler = ^(const std::vector<float>& weights) {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit) return;
        AUParameterTree* tree = strongSelf->_audioUnit.parameterTree;
        if (!tree) return;
        for (int i = 0; i < (int)weights.size() && i < 6; i++) {
            AUParameter* wp = [tree parameterWithAddress:10 + i];
            if (wp) [wp setValue:weights[i] originator:nil];
        }
    };

    _appController.promptsChangedHandler = ^(NSArray* p) {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit) return;
        strongSelf->_audioUnit.prompts = p;
    };

    _appController.promptSurfaceChangedHandler = ^(NSDictionary* surface) {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit) return;
        strongSelf->_audioUnit.promptSurfaceState = surface;
    };

    _appController.sampleRateCheckBlock = ^BOOL{
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit) return NO;
        if (strongSelf->_audioUnit.outputBusses.count > 0) {
            return strongSelf->_audioUnit.outputBusses[0].format.sampleRate != 48000.0;
        }
        return NO;
    };

    _appController.modelLoadedHandler = ^(NSString* mlxfnPath) {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit) return;
        strongSelf->_audioUnit.modelName = mlxfnPath.lastPathComponent;
        NSURL* fileURL = [NSURL fileURLWithPath:mlxfnPath];
        NSError* error = nil;
        NSData* bookmark = [fileURL bookmarkDataWithOptions:NSURLBookmarkCreationWithSecurityScope
                             includingResourceValuesForKeys:nil
                                              relativeToURL:nil
                                                      error:&error];
        if (bookmark) {
            strongSelf->_audioUnit.modelBookmark = bookmark;
        } else {
            NSLog(@"MagentaRT_AU: Failed to create model bookmark: %@", error);
        }
    };

    _appController.pollHostParamsBlock = ^(NSMutableDictionary* stateUpdate) {
        __strong typeof(weakSelf) strongSelf = weakSelf;
        if (!strongSelf || !strongSelf->_audioUnit || !strongSelf->_appController) return;
        AUParameterTree* tree = strongSelf->_audioUnit.parameterTree;
        if (!tree) return;

        NSMutableDictionary* weightChanges = [NSMutableDictionary dictionary];
        for (int i = 0; i < 6; i++) {
            AUParameter* param = [tree parameterWithAddress:10 + i];
            if (param) {
                NSString* key = [NSString stringWithFormat:@"weight_%d", i];
                NSNumber* val = @(param.value);
                NSNumber* lastVal = strongSelf->_appController.lastParams[key];
                if (!lastVal || ![lastVal isEqualToNumber:val]) {
                    weightChanges[key] = val;
                    strongSelf->_appController.lastParams[key] = val;
                }
            }
        }

        if (weightChanges.count > 0 && !strongSelf->_appController.weightChangeFromUI) {
            stateUpdate[@"weightAutomation"] = weightChanges;
        }
        strongSelf->_appController.weightChangeFromUI = NO;
    };

    if (_audioUnit) {
        _audioUnit.modelLoadedCallback = ^(NSString* modelName) {
            __strong typeof(weakSelf) strongSelf = weakSelf;
            if (!strongSelf || !strongSelf->_appController) return;
            [strongSelf->_appController notifyModelLoaded:modelName];
        };
    }

    if (_audioUnit) {
        if (_audioUnit.prompts) {
            _appController.prompts = _audioUnit.prompts;
        }
        if (_audioUnit.promptSurfaceState) {
            _appController.promptSurfaceState = _audioUnit.promptSurfaceState;
        }
    }

    [self addChildViewController:_appController];
    _appController.view.frame = container.bounds;
    _appController.view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [container addSubview:_appController.view];
}

- (void)viewWillAppear {
    [super viewWillAppear];
    if (_audioUnit) {
        _audioUnit.sharedState = &_sharedState;
    }
    if (_appController && _audioUnit) {
        _appController.engine = [_audioUnit engine];
        if (_audioUnit.prompts) {
            _appController.prompts = _audioUnit.prompts;
        }
        if (_audioUnit.promptSurfaceState) {
            _appController.promptSurfaceState = _audioUnit.promptSurfaceState;
        }
        if (_audioUnit.modelName && !_appController.currentModelName) {
            [_appController notifyModelLoaded:_audioUnit.modelName];
        }
    }
}

@end
