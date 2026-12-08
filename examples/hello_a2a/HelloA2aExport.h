#pragma once
#import <Foundation/Foundation.h>
#include "HelloA2aProcessor.h"

/// Writes the session's encoded tokens as raw int32. Returns NO if there is
/// nothing to save or the write fails.
BOOL HelloA2aSaveTokens(hello_a2a::HelloA2aProcessor* processor, NSURL* url);

/// Writes three 16-bit WAVs: `url` (input mono left, output mono right),
/// `<name>_input.wav` and `<name>_output.wav`. Returns NO if there is nothing
/// to save or a write fails.
BOOL HelloA2aSaveAudio(hello_a2a::HelloA2aProcessor* processor, NSURL* url);
