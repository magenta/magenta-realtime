#pragma once
#import <AudioToolbox/AudioToolbox.h>
#import <CoreAudioKit/CoreAudioKit.h>

@class HelloA2aAUController;

/// Hello A2A as an AUv3 audio effect: the track's audio is the model's input
/// and the generated audio is the output. Owns the processor, the host audio
/// that moves the track's audio in and out of it, and the controller, which
/// runs as it does in the app.
@interface HelloA2aAudioUnit : AUAudioUnit

/// Main thread only. Made on first use.
@property (nonatomic, readonly) HelloA2aAUController* controller;

@end

/// The extension's principal class: makes the audio unit and shows the
/// controller's UI.
@interface HelloA2aAUViewController : AUViewController <AUAudioUnitFactory>
@end
