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

#import "MagentaRTAppController.h"
#import "../../common/objc/MagentaSettings.h"
#import "../../common/objc/MagentaAudioFile.h"
#include "../../common/cpp/magenta_paths.h"
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <AudioToolbox/AudioToolbox.h>

using magentart::core::EngineMetrics;

static NSString* bankFilePath(int bankIndex) {
    NSString* appSupport = NSSearchPathForDirectoriesInDomains(
        NSApplicationSupportDirectory, NSUserDomainMask, YES).firstObject;
    NSString* dir = [appSupport stringByAppendingPathComponent:@"MagentaRT"];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
    return [dir stringByAppendingPathComponent:
        [NSString stringWithFormat:@"bank_%d.safetensors", bankIndex + 1]];
}

@implementation MagentaRTAppController {
    NSString* _pcaFileName;
    NSArray* _prompts;
    MIDIClientRef _midiClient;
    BOOL _ownsMidiClient;
}

- (instancetype)initWithNibName:(NSNibName)nibNameOrNil bundle:(NSBundle *)nibBundleOrNil {
    if (self = [super initWithNibName:nibNameOrNil bundle:nibBundleOrNil]) {
        [self setupMagentaRTDefaults];
    }
    return self;
}

- (instancetype)initWithCoder:(NSCoder *)coder {
    if (self = [super initWithCoder:coder]) {
        [self setupMagentaRTDefaults];
    }
    return self;
}

- (instancetype)init {
    if (self = [super initWithNibName:nil bundle:nil]) {
        [self setupMagentaRTDefaults];
    }
    return self;
}

- (void)setupMagentaRTDefaults {
    self.initialViewSize = NSMakeSize(1075, 470);
    self.defaultPrompt = @"";
    self.appKeyPrefix = @"MagentaRT";
    self.uiDirectoryName = @"ui";
    self.devServerPort = 62420;
}

// ─── Persistence & Model Helpers ─────────────────────────────────────────────

- (void)restorePrompts:(NSArray*)prompts {
    _prompts = [prompts copy];
    if (self.engine && _prompts) {
        std::vector<std::string> std_texts;
        std::vector<float> std_weights;
        for (NSDictionary* promptDict in _prompts) {
            NSString* text = promptDict[@"text"];
            NSNumber* weight = promptDict[@"weight"];
            BOOL isValid = [text isKindOfClass:[NSString class]] && [weight isKindOfClass:[NSNumber class]];
            std_texts.push_back(isValid ? text.UTF8String : "");
            std_weights.push_back(isValid ? weight.floatValue : 0.0f);
        }
        self.engine->set_text_prompts(std_texts, std_weights);
        self.engine->set_blend_weights(std_weights.data(), (int)std_weights.size());
        if (self.syncWeightsHandler) self.syncWeightsHandler(std_weights);
    }
}

- (void)notifyPCALoaded:(int)componentCount centroidCount:(int)centroidCount fileName:(NSString*)fileName {
    _pcaFileName = fileName;
    dispatch_async(dispatch_get_main_queue(), ^{
        [self sendStateUpdate:@{
            @"pcaLoaded": @YES,
            @"pcaComponentCount": @(componentCount),
            @"pcaCentroidCount": @(centroidCount),
            @"pcaFileName": fileName ?: @""
        }];
    });
}

- (void)handleLoadPCAFile {
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    [panel setCanChooseFiles:YES];
    [panel setCanChooseDirectories:NO];
    panel.allowedContentTypes = @[[UTType typeWithFilenameExtension:@"safetensors"]];
    panel.message = @"Select a PCA coordinates file (.safetensors)";

    void (^completionBlock)(NSModalResponse) = ^(NSModalResponse result) {
        if (result != NSModalResponseOK) return;
        NSURL* url = [panel URL];
        if (!url) return;

        dispatch_async(dispatch_get_main_queue(), ^{
            RealtimeRunner* engine = self.engine;
            if (!engine) return;

            NSString* path = url.path;
            BOOL success = engine->load_pca_file(path.UTF8String);
            if (success) {
                [self notifyPCALoaded:engine->pca_component_count()
                        centroidCount:engine->pca_centroid_count()
                             fileName:path.lastPathComponent];
                [[NSUserDefaults standardUserDefaults] setObject:path forKey:@"MagentaRT_PCAFilePath"];
            }
        });
    };

    if (self.view.window) {
        [panel beginSheetModalForWindow:self.view.window completionHandler:completionBlock];
    } else {
        [panel beginWithCompletionHandler:completionBlock];
    }
}

// ─── Subclass Customization Hooks ────────────────────────────────────────────

- (void)populateInitialState:(NSMutableDictionary*)state {
    if (self.persistPromptsToUserDefaults && !_prompts) {
        _prompts = [[NSUserDefaults standardUserDefaults] objectForKey:@"MagentaRT_Prompts"];
    }
    if (_prompts) {
        state[@"textPrompts"] = _prompts;
        [self restorePrompts:_prompts];
    }

    NSFileManager* fm = [NSFileManager defaultManager];
    state[@"bankStatus"] = @[
        @([fm fileExistsAtPath:bankFilePath(0)]),
        @([fm fileExistsAtPath:bankFilePath(1)]),
        @([fm fileExistsAtPath:bankFilePath(2)]),
    ];

    NSDictionary* surface = self.promptSurfaceState ?: [[NSUserDefaults standardUserDefaults] objectForKey:@"MagentaRT_PromptSurface"];
    if (surface) state[@"prompt_surface"] = surface;

    if (self.engine && self.engine->is_pca_loaded()) {
        state[@"pcaLoaded"] = @YES;
        state[@"pcaComponentCount"] = @(self.engine->pca_component_count());
        state[@"pcaCentroidCount"] = @(self.engine->pca_centroid_count());
        state[@"pcaFileName"] = _pcaFileName ?: @"corpus.safetensors";
    }

    NSString* searchPath = [[NSUserDefaults standardUserDefaults] stringForKey:@"MagentaRT_ModelFolderPath"];
    if (!searchPath) {
        searchPath = [NSString stringWithUTF8String:magentart::paths::get_models_dir().c_str()];
    }
    state[@"downloadPath"] = searchPath;

    NSInteger savedEndpoint = [[NSUserDefaults standardUserDefaults] integerForKey:@"MagentaRT_SelectedMidiEndpoint"];
    if (![[NSUserDefaults standardUserDefaults] objectForKey:@"MagentaRT_SelectedMidiEndpoint"]) {
        savedEndpoint = 0;
    }
    [self selectMidiInput:(uint32_t)savedEndpoint];
    state[@"computerKeyboardMidi"] = @([[NSUserDefaults standardUserDefaults] boolForKey:@"MagentaRT_ComputerKeyboardMidi"]);
    [self handleMIDIStructureChanged];
}

- (void)collectMetricsState:(NSMutableDictionary*)stateUpdate {
    if (self.pollOfflineStateBlock) {
        self.pollOfflineStateBlock();
    }

    RealtimeRunner* engine = self.engine;
    StandaloneSharedState* shared = self.sharedState;
    if (!engine || !shared) return;

    // Send MIDI active notes
    NSMutableArray* notes = [NSMutableArray array];
    for (int i = 0; i < 128; i++) {
        if (shared->midiNotes[i].load(std::memory_order_relaxed)) {
            [notes addObject:@(i)];
        }
    }
    stateUpdate[@"activeNotes"] = notes;

    // Send stereo audio levels
    float pL = 0.0f;
    float pR = 0.0f;
    shared->levelProcessor.read_and_reset_peaks(pL, pR);
    stateUpdate[@"audioLevels"] = @{
        @"left": @(pL),
        @"right": @(pR)
    };

    // Check for error text from the engine (e.g. text encoder failures)
    NSMutableArray* mutablePrompts = [_prompts mutableCopy];
    if (!mutablePrompts) {
        mutablePrompts = [NSMutableArray array];
        for (int i = 0; i < 6; ++i) [mutablePrompts addObject:@{@"text": @"", @"weight": @0.0}];
    }
    bool changed = false;
    for (int i = 0; i < 6; ++i) {
        std::string text = engine->get_cached_text(i);
        if (text.substr(0, 4) == "Err:") {
            NSMutableDictionary* p = [mutablePrompts[i] mutableCopy];
            NSString* errStr = [NSString stringWithUTF8String:text.c_str()];
            if (![p[@"text"] isEqualToString:errStr]) {
                p[@"text"] = errStr;
                mutablePrompts[i] = p;
                changed = true;
            }
        }
    }
    if (changed) {
        _prompts = mutablePrompts;
        stateUpdate[@"textPrompts"] = mutablePrompts;
    }

    // Forward engine logs to the UI
    std::vector<std::string> logs = engine->get_logs();
    if (!logs.empty()) {
        NSMutableArray* logArray = [NSMutableArray array];
        for (const auto& log : logs) {
            [logArray addObject:[NSString stringWithUTF8String:log.c_str()]];
        }
        stateUpdate[@"logs"] = logArray;
    }

    EngineMetrics m = engine->get_metrics();
    int quantStatus = engine->get_quantizer_status();
    NSMutableDictionary* metricsDict = [@{
        @"frameMs": @(m.transformer_ms),
        @"bufferAvail": @(m.buffer_available),
        @"bufferCap": @(m.buffer_capacity),
        @"textEncoderStatusColors": @[
            @(engine->get_prompt_status(0)),
            @(engine->get_prompt_status(1)),
            @(engine->get_prompt_status(2)),
            @(engine->get_prompt_status(3)),
            @(engine->get_prompt_status(4)),
            @(engine->get_prompt_status(5))
        ],
        @"quantizerStatusColor": @(quantStatus),
        @"transportFlags": @(m.transport_flags),
        @"droppedFrames": @(m.dropped_frames)
    } mutableCopy];
    if (self.sampleRateCheckBlock) {
        metricsDict[@"sampleRateIncorrect"] = @(self.sampleRateCheckBlock());
    }
    stateUpdate[@"metrics"] = metricsDict;

    if (self.pollHostParamsBlock) {
        self.pollHostParamsBlock(stateUpdate);
    }
}

- (void)didLoadModelSuccessfully:(NSString*)mlxfnPath {
    if (!_prompts && self.persistPromptsToUserDefaults) {
        _prompts = [[NSUserDefaults standardUserDefaults] objectForKey:@"MagentaRT_Prompts"];
    }
    if (_prompts && _prompts.count > 0) {
        [self restorePrompts:_prompts];
        [self sendStateUpdate:@{@"textPrompts": _prompts}];
    }
    if (self.engine && self.engine->is_pca_loaded()) {
        [self notifyPCALoaded:self.engine->pca_component_count()
                centroidCount:self.engine->pca_centroid_count()
                     fileName:_pcaFileName ?: @"corpus.safetensors"];
    }
    if (self.modelLoadedHandler) {
        self.modelLoadedHandler(mlxfnPath);
    }
}

- (BOOL)handleScriptMessage:(NSString*)type body:(NSDictionary*)body {
    if ([type isEqualToString:@"promptSurfaceState"]) {
        NSDictionary* promptSurfaceDict = body[@"value"];
        if ([promptSurfaceDict isKindOfClass:[NSDictionary class]]) {
            self.promptSurfaceState = promptSurfaceDict;
            if (self.persistPromptsToUserDefaults) {
                [[NSUserDefaults standardUserDefaults] setObject:promptSurfaceDict forKey:@"MagentaRT_PromptSurface"];
            }
            if (self.promptSurfaceChangedHandler) {
                self.promptSurfaceChangedHandler(promptSurfaceDict);
            }
        }
        return YES;
    }
    else if ([type isEqualToString:@"loadPCAFile"]) {
        [self handleLoadPCAFile];
        return YES;
    }
    else if ([type isEqualToString:@"setMusicCoCaModel"]) {
        NSString* subfolder = body[@"value"];
        if ([subfolder isKindOfClass:[NSString class]] && self.engine) {
            NSString* loadPath = [NSString stringWithUTF8String:magentart::paths::get_resources_dir().c_str()];
            if (![[NSFileManager defaultManager] fileExistsAtPath:[loadPath stringByAppendingPathComponent:subfolder]]) {
                loadPath = [NSBundle mainBundle].resourcePath;
            }
            self.engine->load_musiccoca_model(loadPath.UTF8String, subfolder.UTF8String);
            [self sendStateUpdate:@{@"musicCocaModelName": subfolder}];
        }
        return YES;
    }
    else if ([type isEqualToString:@"saveBank"]) {
        NSNumber* indexVal = body[@"index"];
        if (indexVal && self.engine) {
            int idx = indexVal.intValue;
            NSString* path = bankFilePath(idx);
            BOOL success = self.engine->save_state(path.UTF8String);
            NSLog(@"MagentaRT: %@ bank %d to %@", success ? @"Saved" : @"Failed to save", idx + 1, path);
            NSFileManager* fm = [NSFileManager defaultManager];
            [self sendStateUpdate:@{@"bankStatus": @[
                @([fm fileExistsAtPath:bankFilePath(0)]),
                @([fm fileExistsAtPath:bankFilePath(1)]),
                @([fm fileExistsAtPath:bankFilePath(2)]),
            ]}];
        }
        return YES;
    }
    else if ([type isEqualToString:@"loadBank"]) {
        NSNumber* indexVal = body[@"index"];
        if (indexVal && self.engine) {
            int idx = indexVal.intValue;
            NSString* path = bankFilePath(idx);
            if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
                BOOL success = self.engine->load_state(path.UTF8String);
                NSLog(@"MagentaRT: %@ bank %d from %@", success ? @"Loaded" : @"Failed to load", idx + 1, path);
            }
        }
        return YES;
    }
    else if ([type isEqualToString:@"checkBanks"]) {
        NSFileManager* fm = [NSFileManager defaultManager];
        [self sendStateUpdate:@{@"bankStatus": @[
            @([fm fileExistsAtPath:bankFilePath(0)]),
            @([fm fileExistsAtPath:bankFilePath(1)]),
            @([fm fileExistsAtPath:bankFilePath(2)]),
        ]}];
        return YES;
    }
    else if ([type isEqualToString:@"clearAudioPrompt"]) {
        NSNumber* indexValue = body[@"index"];
        if (indexValue && self.engine) {
            int index = indexValue.intValue;
            self.engine->set_audio_prompt(index, "");
            NSMutableArray* mutablePrompts = [_prompts mutableCopy];
            if (mutablePrompts && index < (int)mutablePrompts.count) {
                NSMutableDictionary* p = [mutablePrompts[index] mutableCopy];
                p[@"text"] = @"";
                p[@"isAudio"] = @NO;
                mutablePrompts[index] = p;
                _prompts = mutablePrompts;
                [self sendStateUpdate:@{@"textPrompts": mutablePrompts}];
            }
        }
        return YES;
    }
    else if ([type isEqualToString:@"resetModel"]) {
        if (self.engine) {
            self.engine->reset();
        }
        return YES;
    }
    else if ([type isEqualToString:@"resetToFactory"]) {
        if (self.engine) {
            self.engine->reset_to_factory();
            NSLog(@"MagentaRT: Reset to factory state");
        }
        return YES;
    }
    else if ([type isEqualToString:@"silentPrefill"]) {
        [self handleSilentPrefill];
        return YES;
    }
    else if ([type isEqualToString:@"audioPrefill"]) {
        [self handleAudioPrefill];
        return YES;
    }
    else if ([type isEqualToString:@"selectMidiSource"]) {
        NSNumber* endpointVal = body[@"endpoint"];
        if (endpointVal) {
            [self selectMidiInput:endpointVal.unsignedIntValue];
        }
        return YES;
    }
    else if ([type isEqualToString:@"kbdNote"]) {
        NSNumber* noteVal = body[@"note"];
        NSNumber* onVal = body[@"on"];
        if (!noteVal || !onVal || !self.engine) return YES;
        uint8_t note = (uint8_t)MIN(127, MAX(0, noteVal.intValue));
        BOOL on = onVal.boolValue;
        if (on) {
            self.engine->set_note_on(note);
            if (self.sharedState) self.sharedState->noteOn(note);
        } else {
            self.engine->set_note_off(note);
            if (self.sharedState) self.sharedState->noteOff(note);
        }
        return YES;
    }
    else if ([type isEqualToString:@"togglePlay"]) {
        if (self.togglePlayHandler) {
            self.togglePlayHandler(body[@"value"]);
            return YES;
        }
        return NO;
    }
    return NO;
}

- (void)handleSilentPrefill {
    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
        if (self.engine) {
            NSLog(@"MagentaRT: Starting silent prefill (22s)...");
            bool success = self.engine->prefill_silence(/*duration_frames=*/550);
            dispatch_async(dispatch_get_main_queue(), ^{
                if (success) {
                    NSLog(@"MagentaRT: Silent prefill successful");
                    [self sendStateUpdate:@{@"prefillReady": @YES}];
                } else {
                    NSLog(@"MagentaRT: Silent prefill failed");
                }
            });
        }
    });
}

- (void)handleAudioPrefill {
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    [panel setCanChooseFiles:YES];
    [panel setCanChooseDirectories:NO];
    [panel setAllowedContentTypes:@[[UTType typeWithIdentifier:@"public.audio"]]];
    [panel setMessage:@"Select an audio file to prefill the model state (up to 28s)"];

    void (^completionBlock)(NSModalResponse) = ^(NSModalResponse result) {
        if (result != NSModalResponseOK) return;
        NSURL* url = [panel URL];
        if (!url) return;

        dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
            if (!self.engine) return;

            const UInt32 maxFrames = 1344000; // 28s at 48kHz
            std::vector<float> samples;
            UInt32 framesRead = MagentaReadAudioFile(url, 48000.0, 2, maxFrames, samples);
            if (framesRead > 0) {
                bool success = self.engine->prefill_state(samples.data(), framesRead);
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (success) {
                        [self sendStateUpdate:@{@"prefillReady": @YES}];
                    }
                });
            }
        });
    };

    if (self.view.window) {
        [panel beginSheetModalForWindow:self.view.window completionHandler:completionBlock];
    } else {
        [panel beginWithCompletionHandler:completionBlock];
    }
}

// ─── MIDI management ──────────────────────────────────────────────────────────

- (NSArray<NSDictionary*>*)getMIDISourcesList {
    NSMutableArray* sources = [NSMutableArray array];
    ItemCount sourceCount = MIDIGetNumberOfSources();
    for (ItemCount i = 0; i < sourceCount; ++i) {
        MIDIEndpointRef src = MIDIGetSource(i);
        CFStringRef cfName = NULL;
        MIDIObjectGetStringProperty(src, kMIDIPropertyDisplayName, &cfName);
        NSString* name = cfName ? (__bridge_transfer NSString*)cfName : @"Unknown MIDI Source";
        BOOL connected = [self.connectedSources containsObject:@((uint32_t)src)];
        [sources addObject:@{
            @"name": name,
            @"endpoint": @((uint32_t)src),
            @"connected": @(connected)
        }];
    }
    return sources;
}

- (void)handleMIDIStructureChanged {
    NSArray* sources = [self getMIDISourcesList];

    BOOL connectedSourceStillExists = NO;
    for (NSNumber* srcNum in [self.connectedSources allObjects]) {
        uint32_t endpoint = [srcNum unsignedIntValue];
        for (NSDictionary* srcInfo in sources) {
            if ([srcInfo[@"endpoint"] unsignedIntValue] == endpoint) {
                connectedSourceStillExists = YES;
                break;
            }
        }
    }

    if (self.connectedSources.count > 0 && !connectedSourceStillExists) {
        [self selectMidiInput:0];
        return;
    }

    [self sendStateUpdate:@{@"midiSources": sources}];
}

- (void)setComputerKeyboardMidiEnabled:(BOOL)enabled {
    [[NSUserDefaults standardUserDefaults] setBool:enabled forKey:@"MagentaRT_ComputerKeyboardMidi"];
    [self sendStateUpdate:@{@"computerKeyboardMidi": @(enabled)}];
}

- (void)setupMIDIIfNeeded {
    if (self.midiInputPort) return;

    __weak typeof(self) weakSelf = self;
    OSStatus status = MIDIClientCreateWithBlock(
        CFSTR("MRT2"),
        &_midiClient,
        ^(const MIDINotification* notification) {
            if (notification->messageID == kMIDIMsgSetupChanged) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    [weakSelf handleMIDIStructureChanged];
                });
            }
        }
    );
    if (status != noErr) {
        NSLog(@"MagentaRT: MIDIClientCreate failed: %d", (int)status);
        return;
    }
    _ownsMidiClient = YES;

    MIDIPortRef inPort = 0;
    status = MIDIInputPortCreateWithProtocol(
        _midiClient,
        CFSTR("MRT2 In"),
        kMIDIProtocol_1_0,
        &inPort,
        ^(const MIDIEventList* evtList, void* srcConnRefCon) {
            const MIDIEventPacket* pkt = &evtList->packet[0];
            for (UInt32 i = 0; i < evtList->numPackets; ++i) {
                for (UInt32 w = 0; w < pkt->wordCount; ++w) {
                    uint32_t word = pkt->words[w];
                    uint8_t msgType = (word >> 28) & 0xF;
                    if (msgType == 0x2) {
                        uint8_t statusByte = (word >> 16) & 0xFF;
                        uint8_t statusNibble = statusByte & 0xF0;
                        uint8_t note = (word >> 8) & 0x7F;
                        uint8_t velocity = word & 0x7F;

                        __strong typeof(weakSelf) strongSelf = weakSelf;
                        if (strongSelf) {
                            if (statusNibble == 0x90 && velocity > 0) {
                                if (strongSelf.engine) strongSelf.engine->set_note_on(note);
                                if (strongSelf.sharedState) strongSelf.sharedState->noteOn(note);
                            } else if (statusNibble == 0x80 || (statusNibble == 0x90 && velocity == 0)) {
                                if (strongSelf.engine) strongSelf.engine->set_note_off(note);
                                if (strongSelf.sharedState) strongSelf.sharedState->noteOff(note);
                            }
                        }
                    }
                }
                pkt = MIDIEventPacketNext(pkt);
            }
        }
    );
    if (status != noErr) {
        NSLog(@"MagentaRT: MIDIInputPortCreate failed: %d", (int)status);
        return;
    }
    self.midiInputPort = inPort;
}

- (void)selectMidiInput:(uint32_t)selectedEndpoint {
    if (!self.connectedSources) {
        self.connectedSources = [NSMutableSet set];
    }

    [self setupMIDIIfNeeded];

    if (self.midiInputPort) {
        for (NSNumber* srcNum in [self.connectedSources allObjects]) {
            MIDIEndpointRef endpoint = (MIDIEndpointRef)[srcNum unsignedIntValue];
            MIDIPortDisconnectSource(self.midiInputPort, endpoint);
        }
    }
    [self.connectedSources removeAllObjects];

    if (selectedEndpoint == 0) {
        // "Computer Keyboard" selected
        [self setComputerKeyboardMidiEnabled:YES];
    } else {
        // Physical MIDI input selected
        [self setComputerKeyboardMidiEnabled:NO];
        BOOL success = NO;
        if (selectedEndpoint != 0xFFFFFFFF && self.midiInputPort) {
            MIDIEndpointRef endpoint = (MIDIEndpointRef)selectedEndpoint;
            if (MIDIPortConnectSource(self.midiInputPort, endpoint, NULL) == noErr) {
                [self.connectedSources addObject:@(selectedEndpoint)];
                success = YES;
            }
        }
        if (!success) {
            [self setComputerKeyboardMidiEnabled:YES];
            selectedEndpoint = 0;
        }
    }

    [[NSUserDefaults standardUserDefaults] setInteger:selectedEndpoint forKey:@"MagentaRT_SelectedMidiEndpoint"];
    [self handleMIDIStructureChanged];
}

- (NSArray*)prompts {
    return _prompts;
}

- (void)setPrompts:(NSArray*)prompts {
    [self restorePrompts:prompts];
}

// ─── Prompt Customization Hooks ──────────────────────────────────────────────

- (void)didUpdatePrompts:(NSArray*)prompts {
    self.weightChangeFromUI = YES;
    _prompts = [prompts copy];
    if (self.persistPromptsToUserDefaults) {
        [[NSUserDefaults standardUserDefaults] setObject:prompts forKey:@"MagentaRT_Prompts"];
    }
    if (self.promptsChangedHandler) {
        self.promptsChangedHandler(prompts);
    }
    if (prompts && self.syncWeightsHandler) {
        std::vector<float> std_weights;
        for (NSDictionary* p in prompts) {
            NSNumber* weight = p[@"weight"];
            std_weights.push_back([weight isKindOfClass:[NSNumber class]] ? weight.floatValue : 0.0f);
        }
        self.syncWeightsHandler(std_weights);
    }
}

- (void)dealloc {
    if (_ownsMidiClient) {
        if (self.midiInputPort) {
            MIDIPortDispose(self.midiInputPort);
            self.midiInputPort = 0;
        }
        if (_midiClient) {
            MIDIClientDispose(_midiClient);
            _midiClient = 0;
        }
    }
}

@end
