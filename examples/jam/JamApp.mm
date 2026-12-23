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

// Jam — standalone app entry point.
// Reuses RealtimeRunner, AVAudioEngine, CoreMIDI from Magenta RT standalone.
// Adds shared state for MIDI note visualization and audio waveform display.

#import <Cocoa/Cocoa.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMIDI/CoreMIDI.h>
#import <CoreAudio/CoreAudio.h>
#import "JamAppController.h"
#import "../common/objc/MagentaSettings.h"
#include <magentart/realtime_runner.h>
#include "../common/cpp/magenta_paths.h"

using magentart::core::RealtimeRunner;

/// ─── AppDelegate ─────────────────────────────────────────────────────────────

@interface AppDelegate : NSObject <NSApplicationDelegate>
@end

@implementation AppDelegate {
    RealtimeRunner _engine;
    JamSharedState _sharedState;
    AVAudioEngine* _audioEngine;
    AVAudioSourceNode* _sourceNode;
    MIDIClientRef _midiClient;
    MIDIPortRef _midiInputPort;
    MIDIEndpointRef _midiVirtualDest;
    NSWindow* _window;
    JamAppController* _controller;
    BOOL _isPlaying;
    NSMenuItem* _playStopMenuItem;
    std::atomic<float> _gateLevel;
    std::atomic<float> _gateDecaySeconds;
    std::atomic<bool> _soloMode;
    std::atomic<float> _cfgNotesSliderValue;
    std::atomic<float> _cfgNotesCurrentLevel;
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    // Initialize ML assets from ~/Documents/Magenta/magenta-rt-v3/resources (centralized path) or saved custom folder.
    // Model files should be placed in ~/Documents/Magenta/magenta-rt-v3/models/.
    NSString *customResources = [[NSUserDefaults standardUserDefaults] stringForKey:@"MagentaRT_CustomResourcesPath"];
    std::string resources = customResources ? customResources.UTF8String : magentart::paths::get_resources_dir();
    if (!_engine.init_assets(resources.c_str())) {
        NSLog(@"Jam: Failed to load static assets from %s", resources.c_str());
    }

    _gateLevel.store(1.0f);
    _gateDecaySeconds.store(2.0f);

    BOOL savedSoloMode = NO;
    if ([[NSUserDefaults standardUserDefaults] objectForKey:@"Jam_SoloMode"]) {
        savedSoloMode = [[NSUserDefaults standardUserDefaults] boolForKey:@"Jam_SoloMode"];
    }
    _soloMode.store(savedSoloMode);
    _cfgNotesCurrentLevel.store(50.0f);

    float savedCfgNotes = [[NSUserDefaults standardUserDefaults] floatForKey:@"Jam_Param_cfgnotes"];
    _cfgNotesSliderValue.store(savedCfgNotes > 0.0f ? savedCfgNotes : kMagentaDefaultCfgNotes);

    _controller = [[JamAppController alloc] init];
    _controller.engine = &_engine;
    _controller.sharedState = &_sharedState;
    _controller.soloMode = &_soloMode;
    _controller.cfgNotesSliderValue = &_cfgNotesSliderValue;
    _controller.gateDecaySeconds = &_gateDecaySeconds;

    // Restore saved parameters immediately so the engine has them from start
    [_controller restoreSavedParams];

    _isPlaying = NO;
    _engine.set_bypass(true);

    [self setupAudioEngine];
    [self setupMIDI];
    [self setupMenuBar];

    _controller.midiInputPort = _midiInputPort;
    _controller.connectedSources = [NSMutableSet set];

    NSRect frame = NSMakeRect(0, 0, 850, 605);
    _window = [[NSWindow alloc] initWithContentRect:frame
                                           styleMask:NSWindowStyleMaskTitled |
                                                     NSWindowStyleMaskClosable |
                                                     NSWindowStyleMaskMiniaturizable
                                             backing:NSBackingStoreBuffered
                                               defer:NO];
    _window.title = @"MRT2 - Jam";
    _window.minSize = NSMakeSize(850, 605);
    _window.maxSize = NSMakeSize(850, 605);
    _window.contentViewController = _controller;
    [_window center];
    [_window makeKeyAndOrderFront:nil];

    [self autoLoadModel];
}

// ─── AVAudioEngine ───────────────────────────────────────────────────────────

- (void)setupAudioEngine {
    _audioEngine = [[AVAudioEngine alloc] init];
    AVAudioFormat* format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:48000.0 channels:2];

    RealtimeRunner* engine = &_engine;
    JamSharedState* shared = &_sharedState;
    auto* gateLevel = &_gateLevel;
    auto* gateDecaySec = &_gateDecaySeconds;
    auto* soloMode = &_soloMode;
    auto* cfgNotesSliderVal = &_cfgNotesSliderValue;
    auto* cfgNotesLevel = &_cfgNotesCurrentLevel;

    // Request 64 frame buffer size on default output device
    AudioDeviceID deviceID = 0;
    UInt32 propSize = sizeof(deviceID);
    AudioObjectPropertyAddress addr = {
        kAudioHardwarePropertyDefaultOutputDevice,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, NULL, &propSize, &deviceID) == noErr && deviceID != 0) {
        UInt32 bufferFrames = 64;
        AudioObjectPropertyAddress bufAddr = {
            kAudioDevicePropertyBufferFrameSize,
            kAudioObjectPropertyScopeOutput,
            kAudioObjectPropertyElementMain
        };
        OSStatus status = AudioObjectSetPropertyData(deviceID, &bufAddr, 0, NULL, sizeof(bufferFrames), &bufferFrames);
        if (status != noErr) {
            NSLog(@"Jam: Failed to set buffer size to 64, error %d", (int)status);
        } else {
            NSLog(@"Jam: Requested buffer size of 64 frames");
        }
    }

    _sourceNode = [[AVAudioSourceNode alloc]
        initWithFormat:format
        renderBlock:^OSStatus(BOOL* isSilence, const AudioTimeStamp* timestamp,
                              AVAudioFrameCount frameCount, AudioBufferList* outputData) {
        float* outL = (float*)outputData->mBuffers[0].mData;
        float* outR = (outputData->mNumberBuffers > 1)
                      ? (float*)outputData->mBuffers[1].mData : outL;

        if (!engine->is_loaded()) {
            memset(outL, 0, frameCount * sizeof(float));
            if (outputData->mNumberBuffers > 1) memset(outR, 0, frameCount * sizeof(float));
            *isSilence = YES;
            return noErr;
        }

        engine->read_audio_stereo(outL, outR, frameCount, false);

        // Check if any MIDI note is currently held
        bool anyNoteHeld = false;
        for (int n = 0; n < 128 && !anyNoteHeld; ++n) {
            anyNoteHeld = shared->midiNotes[n].load(std::memory_order_relaxed);
        }

        bool isSolo = soloMode->load(std::memory_order_relaxed);

        if (isSolo) {
            const float sliderVal = cfgNotesSliderVal->load(std::memory_order_relaxed);
            const float decaySec = gateDecaySec->load(std::memory_order_relaxed);

            // Volume gate: open instantly when any note is held, decay to 0 when released
            float gate = gateLevel->load(std::memory_order_relaxed);
            const float decayPerSample = (decaySec > 0.0f) ? (1.0f / (48000.0f * decaySec)) : 1.0f;

            for (AVAudioFrameCount i = 0; i < frameCount; ++i) {
                if (anyNoteHeld) {
                    gate = 1.0f;
                } else {
                    gate -= decayPerSample;
                    if (gate < 0.0f) gate = 0.0f;
                }
                outL[i] *= gate;
                outR[i] *= gate;
            }
            gateLevel->store(gate, std::memory_order_relaxed);

            // CFG Notes ramp: snap to slider value when note held, ramp to 50.0f over decaySec when released
            float cfgNotes = cfgNotesLevel->load(std::memory_order_relaxed);
            const float targetVal = 50.0f;
            const float rampPerFrame = (decaySec > 0.0f) ? ((targetVal - sliderVal) / (48000.0f * decaySec)) : targetVal;

            if (anyNoteHeld) {
                cfgNotes = sliderVal;
            } else if (cfgNotes < targetVal) {
                cfgNotes += rampPerFrame * (float)frameCount;
                if (cfgNotes > targetVal) cfgNotes = targetVal;
            }
            cfgNotesLevel->store(cfgNotes, std::memory_order_relaxed);
            engine->set_cfg_notes(cfgNotes);

            // DEBUG: throttled log (~1Hz)
            static int _dbgCounter = 0;
            if (++_dbgCounter >= (int)(48000.0f / frameCount)) {
                _dbgCounter = 0;
                NSLog(@"[Solo ramp] noteHeld=%d slider=%.2f cfgNotes=%.2f gate=%.3f",
                      anyNoteHeld, sliderVal, cfgNotes, gate);
            }
        } else {
            // Accompany mode: reset gate/cfg notes level to slider value, bypass gate
            cfgNotesLevel->store(cfgNotesSliderVal->load(std::memory_order_relaxed), std::memory_order_relaxed);
            gateLevel->store(1.0f, std::memory_order_relaxed);
            engine->set_cfg_notes(cfgNotesSliderVal->load(std::memory_order_relaxed));
        }

        shared->pushAudioSamples(outL, outR, frameCount);
        return noErr;
    }];

    [_audioEngine attachNode:_sourceNode];
    [_audioEngine connect:_sourceNode to:_audioEngine.mainMixerNode format:format];

    [[NSNotificationCenter defaultCenter] addObserver:self
        selector:@selector(audioConfigurationChanged:)
        name:AVAudioEngineConfigurationChangeNotification object:_audioEngine];
    [self startAudioEngine];
}

- (BOOL)startAudioEngine {
    if (_audioEngine.running) return YES;
    NSError* error = nil;
    if (![_audioEngine startAndReturnError:&error]) {
        NSLog(@"Jam: AVAudioEngine failed to start: %@", error);
        return NO;
    }
    return YES;
}

- (void)audioConfigurationChanged:(NSNotification*)notification {
    // AVAudioEngine can stop on a route change. Keep the 48 kHz source
    // connected to the mixer and leave the runner's Play/Pause state alone.
    dispatch_async(dispatch_get_main_queue(), ^{
        if (notification.object != self->_audioEngine) return;
        if ([self startAudioEngine]) return;

        // The new device may still be coming online. Retry once.
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC),
                       dispatch_get_main_queue(), ^{
            if (notification.object == self->_audioEngine) [self startAudioEngine];
        });
    });
}

// ─── CoreMIDI ────────────────────────────────────────────────────────────────

- (void)setupMIDI {
    RealtimeRunner* engine = &_engine;
    JamSharedState* shared = &_sharedState;

    __weak JamAppController* weakController = _controller;
    OSStatus status = MIDIClientCreateWithBlock(
        CFSTR("MRT2 - Jam"),
        &_midiClient,
        ^(const MIDINotification* notification) {
            if (notification->messageID == kMIDIMsgSetupChanged) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    [weakController handleMIDIStructureChanged];
                });
            }
        }
    );
    if (status != noErr) { NSLog(@"Jam: MIDIClientCreate failed: %d", (int)status); return; }

    status = MIDIInputPortCreateWithProtocol(
        _midiClient, CFSTR("MRT2 - Jam In"), kMIDIProtocol_1_0, &_midiInputPort,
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
                        if (statusNibble == 0x90 && velocity > 0) {
                            engine->set_note_on(note);
                            shared->noteOn(note);
                        } else if (statusNibble == 0x80 || (statusNibble == 0x90 && velocity == 0)) {
                            engine->set_note_off(note);
                            shared->noteOff(note);
                        }
                    }
                }
                pkt = MIDIEventPacketNext(pkt);
            }
        }
    );
    if (status != noErr) { NSLog(@"Jam: MIDIInputPortCreate failed: %d", (int)status); return; }

    status = MIDIDestinationCreateWithProtocol(
        _midiClient, CFSTR("MRT2 - Jam Input"), kMIDIProtocol_1_0, &_midiVirtualDest,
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
                        if (statusNibble == 0x90 && velocity > 0) {
                            engine->set_note_on(note);
                            shared->noteOn(note);
                        } else if (statusNibble == 0x80 || (statusNibble == 0x90 && velocity == 0)) {
                            engine->set_note_off(note);
                            shared->noteOff(note);
                        }
                    }
                }
                pkt = MIDIEventPacketNext(pkt);
            }
        }
    );
    if (status != noErr) {
        NSLog(@"Jam: MIDIDestinationCreate failed: %d", (int)status);
    }
}

// ─── Menu bar ────────────────────────────────────────────────────────────────

- (void)setupMenuBar {
    NSMenu* menuBar = [[NSMenu alloc] init];

    NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
    NSMenu* appMenu = [[NSMenu alloc] init];
    [appMenu addItemWithTitle:@"About MRT2 - Jam" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Settings..." action:@selector(menuShowSettings:) keyEquivalent:@","];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Quit MRT2 - Jam" action:@selector(terminate:) keyEquivalent:@"q"];
    appMenuItem.submenu = appMenu;
    [menuBar addItem:appMenuItem];

    NSMenuItem* fileMenuItem = [[NSMenuItem alloc] init];
    NSMenu* fileMenu = [[NSMenu alloc] initWithTitle:@"File"];
    [fileMenu addItemWithTitle:@"Load Model..." action:@selector(menuLoadModel:) keyEquivalent:@"o"];
    fileMenuItem.submenu = fileMenu;
    [menuBar addItem:fileMenuItem];

    NSMenuItem* editMenuItem = [[NSMenuItem alloc] init];
    NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    editMenuItem.submenu = editMenu;
    [menuBar addItem:editMenuItem];

    NSMenuItem* transportMenuItem = [[NSMenuItem alloc] init];
    NSMenu* transportMenu = [[NSMenu alloc] initWithTitle:@"Transport"];
    _playStopMenuItem = [transportMenu addItemWithTitle:@"Play"
                                                  action:@selector(menuTogglePlayStop:)
                                           keyEquivalent:@" "];
    _isPlaying = NO;
    transportMenuItem.submenu = transportMenu;
    [menuBar addItem:transportMenuItem];

    [NSApp setMainMenu:menuBar];
}

- (void)menuTogglePlayStop:(id)sender {
    if (_isPlaying) {
        _engine.set_bypass(true);
        _isPlaying = NO;
        _playStopMenuItem.title = @"Play";
    } else {
        _engine.set_bypass(false);
        _engine.trigger_reset();
        _isPlaying = YES;
        _playStopMenuItem.title = @"Pause";
    }
    [_controller sendPlayState:_isPlaying];
}

- (void)menuShowSettings:(id)sender {
    if (_controller) {
        [_controller showReactSettings];
    }
}

- (void)menuLoadModel:(id)sender {
    [_controller handleLoadModel];
}

// ─── Auto-load model ─────────────────────────────────────────────────────────

- (void)autoLoadModel {
    NSString* modelPath = [_controller startupModelPath];
    if (!modelPath) return;

    NSLog(@"Jam: Auto-loading model from %@", modelPath);
    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
        BOOL success = self->_engine.load_model(modelPath.UTF8String);
        if (success) {
            NSLog(@"Jam: Model loaded successfully.");

            NSString* parentDir = [modelPath stringByDeletingLastPathComponent];
            NSString* corpusPath = [parentDir stringByAppendingPathComponent:@"corpus.safetensors"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:corpusPath]) {
                self->_engine.load_pca_file(corpusPath.UTF8String);
            }

            [self->_controller restoreSavedParams];

            dispatch_async(dispatch_get_main_queue(), ^{
                [self->_controller notifyModelLoaded:modelPath.lastPathComponent];
            });
        } else {
            NSLog(@"Jam: Failed to auto-load model from %@", modelPath);
            dispatch_async(dispatch_get_main_queue(), ^{
                [self->_controller sendStateUpdate:@{@"modelName": @"No model loaded"}];
            });
        }
    });
}

// ─── Lifecycle ───────────────────────────────────────────────────────────────

- (void)applicationWillTerminate:(NSNotification*)notification {
    [[NSNotificationCenter defaultCenter] removeObserver:self
        name:AVAudioEngineConfigurationChangeNotification object:_audioEngine];
    [_audioEngine stop];
    _audioEngine = nil;
    _engine.stop();
    _engine.unload();
    if (_midiVirtualDest) MIDIEndpointDispose(_midiVirtualDest);
    if (_midiInputPort) MIDIPortDispose(_midiInputPort);
    if (_midiClient) MIDIClientDispose(_midiClient);
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender { return YES; }
- (BOOL)applicationSupportsSecureRestorableState:(NSApplication *)app { return YES; }

@end

// ─── main ────────────────────────────────────────────────────────────────────

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        AppDelegate* delegate = [[AppDelegate alloc] init];
        app.delegate = delegate;
        [app run];
    }
    return 0;
}
