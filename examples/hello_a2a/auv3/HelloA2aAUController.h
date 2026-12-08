#pragma once
#import "HelloA2aController.h"
#include <memory>

class HelloA2aHostAudio;

/// HelloA2aController as the Audio Unit runs it. Each of the plugin's
/// changes from the app is a section of its implementation, made as another
/// client of the controller's API (`handleScriptMessage:` and the state it
/// pushes), so the app's code stays as it is. The README lists them.
@interface HelloA2aAUController : HelloA2aController

/// Both stay alive as long as the controller, which may outlive the audio unit.
- (instancetype)initWithProcessor:(std::shared_ptr<hello_a2a::HelloA2aProcessor>)processor
                        hostAudio:(std::shared_ptr<HelloA2aHostAudio>)hostAudio;

/// The last value the controller pushed for each state key the plugin
/// follows: params, paramSpecs, promptPresets, currentPrompt, settings,
/// isPlaying, isLoading, isCalibrating and mirrorGuided. Main thread.
@property (nonatomic, readonly) NSDictionary* pushedState;

/// Loads the last-used model (else the first downloaded), as the app does
/// when its UI loads, unless the UI or a project restore already chose one.
/// Called when the host first plays; until then a plugin that's only been
/// scanned, or never shown, loads nothing.
- (void)startIfNeeded;

/// What a project saves. Safe to read from any thread.
@property (atomic, copy, readonly) NSDictionary* projectState;

/// Applies a saved `projectState`: params now, then the model, then the
/// prompt once the model has loaded.
- (void)restoreProjectState:(NSDictionary*)state;

/// The delay the host should compensate, in seconds. Safe to read from any
/// thread.
@property (atomic, readonly) NSTimeInterval hostLatency;

/// Called on the main queue when `hostLatency` changes.
@property (nonatomic, copy) void (^hostLatencyChanged)(void);

/// Called on the main queue on every tick, plugin window open or closed.
@property (nonatomic, copy) void (^tickHandler)(void);

/// Called on the main queue with each message the plugin's UI sends, once
/// the app has handled it.
@property (nonatomic, copy) void (^uiMessageHandler)(NSDictionary* message);

@end
