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

// Magenta RT Standalone App — main entry point, AppDelegate, AVAudioEngine, CoreMIDI.
//
// Owns the RealtimeRunner and outputs audio via AVAudioSourceNode.
// MIDI input via CoreMIDI: virtual destination + connectable physical sources.
// Settings window for Audio I/O and MIDI source selection.
//
// Note: this file and MagentaRTAppController.mm intentionally duplicate some
// WebView IPC and parameter-mirroring glue with examples/auv3/MagentaRT_AudioUnit.mm
// rather than sharing a helper. See the block comment at the top of
// MagentaRTAppController.mm for why, and for which file to treat as the
// canonical reference if the two ever drift.

#import <Cocoa/Cocoa.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMIDI/CoreMIDI.h>
#import <CoreAudio/CoreAudio.h>
#import "MagentaRTAppController.h"
#include <magentart/realtime_runner.h>
#include "../../common/cpp/magenta_paths.h"

using magentart::core::RealtimeRunner;

// ─── AppDelegate ─────────────────────────────────────────────────────────────

@interface AppDelegate : NSObject <NSApplicationDelegate>
@end

@implementation AppDelegate {
    RealtimeRunner _engine;
    StandaloneSharedState _sharedState;
    AVAudioEngine* _audioEngine;
    AVAudioSourceNode* _sourceNode;
    MIDIClientRef _midiClient;
    MIDIPortRef _midiInputPort;
    MIDIEndpointRef _midiVirtualDest;
    NSWindow* _window;
    MagentaRTAppController* _controller;
    BOOL _isPlaying;
    NSMenuItem* _playStopMenuItem;
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    // Initialize ML assets from ~/Documents/Magenta/resources (centralized path) or saved custom folder.
    // Model files should be placed in ~/Documents/Magenta/models/.
    NSString *customResources = [[NSUserDefaults standardUserDefaults] stringForKey:@"MagentaRT_CustomResourcesPath"];
    std::string resources = customResources ? customResources.UTF8String : magentart::paths::get_resources_dir();
    if (!_engine.init_assets(resources.c_str())) {
        NSLog(@"MagentaRT Standalone: Failed to load static assets from %s", resources.c_str());
    }

    // Create the view controller and give it the engine
    _controller = [[MagentaRTAppController alloc] init];
    _controller.persistPromptsToUserDefaults = YES;
    _controller.engine = &_engine;
    _controller.sharedState = &_sharedState;

    // Restore saved parameters and prompts immediately so the engine has them from start
    [_controller restoreSavedParams];
    NSArray* savedPrompts = [[NSUserDefaults standardUserDefaults] arrayForKey:@"MagentaRT_Prompts"];
    [_controller restorePrompts:savedPrompts];

    // Set up audio output
    [self setupAudioEngine];

    // Set up MIDI input
    [self setupMIDI];

    // Build the menu bar
    [self setupMenuBar];

    // Give the view controller access to MIDI port for in-app source selection
    _controller.midiInputPort = _midiInputPort;
    _controller.connectedSources = [NSMutableSet set];

    // Create the main window
    NSRect frame = NSMakeRect(0, 0, 1075, 470);
    _window = [[NSWindow alloc] initWithContentRect:frame
                                          styleMask:NSWindowStyleMaskTitled |
                                                    NSWindowStyleMaskClosable |
                                                    NSWindowStyleMaskMiniaturizable
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    _window.title = @"MRT2";
    _window.minSize = NSMakeSize(1075, 470);
    _window.maxSize = NSMakeSize(1075, 470);
    _window.contentViewController = _controller;
    [_window center];
    [_window makeKeyAndOrderFront:nil];

    // Restore saved MIDI endpoint
    NSInteger savedEndpoint = [[NSUserDefaults standardUserDefaults] integerForKey:@"MagentaRT_SelectedMidiEndpoint"];
    if ([[NSUserDefaults standardUserDefaults] objectForKey:@"MagentaRT_SelectedMidiEndpoint"] && savedEndpoint != 0) {
        [_controller selectMidiInput:(uint32_t)savedEndpoint];
    }

    // Auto-load last model from preferences
    [self autoLoadModel];
}

// ─── AVAudioEngine + AVAudioSourceNode ──────────────────────────────────────

- (void)setupAudioEngine {
    _audioEngine = [[AVAudioEngine alloc] init];

    AVAudioFormat* format = [[AVAudioFormat alloc]
        initStandardFormatWithSampleRate:48000.0 channels:2];

    RealtimeRunner* engine = &_engine;
    StandaloneSharedState* shared = &_sharedState;

    _sourceNode = [[AVAudioSourceNode alloc]
        initWithFormat:format
        renderBlock:^OSStatus(BOOL* isSilence, const AudioTimeStamp* timestamp,
                              AVAudioFrameCount frameCount, AudioBufferList* outputData) {
        float* outL = (float*)outputData->mBuffers[0].mData;
        float* outR = (outputData->mNumberBuffers > 1)
                      ? (float*)outputData->mBuffers[1].mData : outL;

        if (!engine->is_loaded()) {
            memset(outL, 0, frameCount * sizeof(float));
            if (outputData->mNumberBuffers > 1) {
                memset(outR, 0, frameCount * sizeof(float));
            }
            *isSilence = YES;
        } else {
            engine->read_audio_stereo(outL, outR, frameCount, /*blocking=*/false);
        }

        shared->levelProcessor.process_block(outL, outR, frameCount);
        return noErr;
    }];

    [_audioEngine attachNode:_sourceNode];
    [_audioEngine connect:_sourceNode
                       to:_audioEngine.mainMixerNode
                   format:format];

    NSError* error = nil;
    if (![_audioEngine startAndReturnError:&error]) {
        NSLog(@"MagentaRT Standalone: AVAudioEngine failed to start: %@", error);
    } else {
        NSLog(@"MagentaRT Standalone: Audio engine started (48kHz stereo)");
    }
}

// ─── CoreMIDI ───────────────────────────────────────────────────────────────

- (void)setupMIDI {
    RealtimeRunner* engine = &_engine;

    // Create MIDI client
    __weak MagentaRTAppController* weakController = _controller;
    OSStatus status = MIDIClientCreateWithBlock(
        CFSTR("MRT2"),
        &_midiClient,
        ^(const MIDINotification* notification) {
            if (notification->messageID == kMIDIMsgSetupChanged) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    [weakController handleMIDIStructureChanged];
                });
            }
        }
    );
    if (status != noErr) {
        NSLog(@"MagentaRT Standalone: MIDIClientCreate failed: %d", (int)status);
        return;
    }

    // Create input port for connecting to physical MIDI sources
    StandaloneSharedState* shared = &_sharedState;
    status = MIDIInputPortCreateWithProtocol(
        _midiClient,
        CFSTR("MRT2 In"),
        kMIDIProtocol_1_0,
        &_midiInputPort,
        ^(const MIDIEventList* evtList, void* srcConnRefCon) {
            const MIDIEventPacket* pkt = &evtList->packet[0];
            for (UInt32 i = 0; i < evtList->numPackets; ++i) {
                for (UInt32 w = 0; w < pkt->wordCount; ++w) {
                    uint32_t word = pkt->words[w];
                    // UMP Message Type 0x2 = MIDI 1.0 Channel Voice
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
        NSLog(@"MagentaRT Standalone: MIDIInputPortCreate failed: %d", (int)status);
        return;
    }

    // Create virtual destination so other apps can send MIDI to us
    status = MIDIDestinationCreateWithProtocol(
        _midiClient,
        CFSTR("MRT2 Input"),
        kMIDIProtocol_1_0,
        &_midiVirtualDest,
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
        NSLog(@"MagentaRT Standalone: MIDIDestinationCreate failed: %d", (int)status);
    } else {
        NSLog(@"MRT2 Standalone: MIDI virtual destination created ('MRT2 Input')");
    }

    NSLog(@"MagentaRT Standalone: MIDI input port created, %lu sources available",
          (unsigned long)MIDIGetNumberOfSources());
}

// ─── Menu bar ───────────────────────────────────────────────────────────────

- (void)setupMenuBar {
    NSMenu* menuBar = [[NSMenu alloc] init];

    // App menu
    NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
    NSMenu* appMenu = [[NSMenu alloc] init];
    [appMenu addItemWithTitle:@"About MRT2"
                       action:@selector(orderFrontStandardAboutPanel:)
                keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Settings..."
                       action:@selector(menuShowSettings:)
                keyEquivalent:@","];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Quit MRT2"
                       action:@selector(terminate:)
                keyEquivalent:@"q"];
    appMenuItem.submenu = appMenu;
    [menuBar addItem:appMenuItem];

    // File menu
    NSMenuItem* fileMenuItem = [[NSMenuItem alloc] init];
    NSMenu* fileMenu = [[NSMenu alloc] initWithTitle:@"File"];
    [fileMenu addItemWithTitle:@"Load Model..."
                        action:@selector(menuLoadModel:)
                 keyEquivalent:@"o"];
    [fileMenu addItemWithTitle:@"Load Corpus..."
                        action:@selector(menuLoadCorpus:)
                 keyEquivalent:@""];
    fileMenuItem.submenu = fileMenu;
    [menuBar addItem:fileMenuItem];

    // Edit menu (for copy/paste to work in WebView text fields)
    NSMenuItem* editMenuItem = [[NSMenuItem alloc] init];
    NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    editMenuItem.submenu = editMenu;
    [menuBar addItem:editMenuItem];

    // Transport menu
    NSMenuItem* transportMenuItem = [[NSMenuItem alloc] init];
    NSMenu* transportMenu = [[NSMenu alloc] initWithTitle:@"Transport"];
    _playStopMenuItem = [transportMenu addItemWithTitle:@"Start"
                                                 action:@selector(menuTogglePlayStop:)
                                          keyEquivalent:@"z"];
    _isPlaying = NO;
    _engine.set_bypass(true);
    transportMenuItem.submenu = transportMenu;
    [menuBar addItem:transportMenuItem];

    [NSApp setMainMenu:menuBar];
}

- (void)menuTogglePlayStop:(id)sender {
    if (_isPlaying) {
        // Stop: bypass the engine (silence + pause inference GPU usage)
        _engine.set_bypass(true);
        _isPlaying = NO;
        _playStopMenuItem.title = @"Start";
        NSLog(@"MagentaRT Standalone: Stopped");
    } else {
        // Start: un-bypass and reset to get fresh audio
        _engine.set_bypass(false);
        _engine.trigger_reset();
        _isPlaying = YES;
        _playStopMenuItem.title = @"Stop";
        NSLog(@"MagentaRT Standalone: Started");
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

- (void)menuLoadCorpus:(id)sender {
    [_controller handleLoadPCAFile];
}

// ─── Auto-load model from preferences ───────────────────────────────────────

- (void)autoLoadModel {
    NSString* modelPath = [_controller startupModelPath];
    if (!modelPath) return;

    NSLog(@"MagentaRT Standalone: Auto-loading model from %@", modelPath);

    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
        BOOL success = self->_engine.load_model(modelPath.UTF8String);
        if (success) {
            NSLog(@"MagentaRT Standalone: Auto-loaded model successfully.");

            NSString* parentDir = [modelPath stringByDeletingLastPathComponent];
            NSString* corpusPath = [parentDir stringByAppendingPathComponent:@"corpus.safetensors"];
            if ([[NSFileManager defaultManager] fileExistsAtPath:corpusPath]) {
                if (self->_engine.load_pca_file(corpusPath.UTF8String)) {
                    NSLog(@"MagentaRT Standalone: Auto-loaded corpus.");
                    dispatch_async(dispatch_get_main_queue(), ^{
                        [self->_controller notifyPCALoaded:self->_engine.pca_component_count()
                                            centroidCount:self->_engine.pca_centroid_count()
                                                 fileName:corpusPath.lastPathComponent];
                    });
                }
            }

            // Load SpectroStream encoder: model dir → external spectrostream → bundle
            NSString* encoderName = @(magentart::paths::SPECTROSTREAM_ENCODER_NAME);
            NSString* spectrostreamPath = [parentDir stringByAppendingPathComponent:[encoderName stringByAppendingPathExtension:@"mlxfn"]];
            if ([[NSFileManager defaultManager] fileExistsAtPath:spectrostreamPath]) {
                NSLog(@"MagentaRT Standalone: Auto-loading spectrostream encoder from model dir: %@", spectrostreamPath.lastPathComponent);
                self->_engine.load_prefill_model(spectrostreamPath.UTF8String, nullptr);
            } else {
                std::string extPath = magentart::paths::get_spectrostream_encoder_path();
                NSString* extNSPath = [NSString stringWithUTF8String:extPath.c_str()];
                if ([[NSFileManager defaultManager] fileExistsAtPath:extNSPath]) {
                    NSLog(@"MagentaRT Standalone: Auto-loading spectrostream encoder from external path: %@", extNSPath);
                    self->_engine.load_prefill_model(extNSPath.UTF8String, nullptr);
                } else {
                    NSString* fallbackPath = [[NSBundle mainBundle] pathForResource:encoderName ofType:@"mlxfn"];
                    if (fallbackPath) {
                        NSLog(@"MagentaRT Standalone: Auto-loading spectrostream encoder from bundle: %@", fallbackPath.lastPathComponent);
                        self->_engine.load_prefill_model(fallbackPath.UTF8String, nullptr);
                    }
                }
            }

            NSArray* savedPrompts = [[NSUserDefaults standardUserDefaults] arrayForKey:@"MagentaRT_Prompts"];

            // Restore persisted advanced controls (buffer size, temperature, etc.)
            [self->_controller restoreSavedParams];

            dispatch_async(dispatch_get_main_queue(), ^{
                // Set saved prompts on the controller, then notify model loaded.
                // notifyModelLoaded triggers connectToEngine which reads _prompts and
                // sends them to the UI + re-applies to the engine for fresh embedding computation.
                [self->_controller restorePrompts:savedPrompts];
                [self->_controller notifyModelLoaded:modelPath.lastPathComponent];
            });
        } else {
            NSLog(@"MagentaRT Standalone: Auto-load failed for %@", modelPath);
        }
    });
}

// ─── Lifecycle ──────────────────────────────────────────────────────────────

- (void)applicationWillTerminate:(NSNotification*)notification {
    _engine.stop();
    _engine.unload();
    [_audioEngine stop];

    if (_midiVirtualDest) {
        MIDIEndpointDispose(_midiVirtualDest);
    }
    if (_midiInputPort) {
        MIDIPortDispose(_midiInputPort);
    }
    if (_midiClient) {
        MIDIClientDispose(_midiClient);
    }
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    return YES;
}

- (BOOL)applicationSupportsSecureRestorableState:(NSApplication *)app {
    return YES;
}

@end

// ─── main ───────────────────────────────────────────────────────────────────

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
