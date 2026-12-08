#pragma once
#import <Foundation/Foundation.h>
#include <vector>

/// Reads up to `maxFrames` frames of the audio file at `url`, converted to
/// interleaved float32 at `sampleRate` with `channels` channels.
/// On success, `samples` holds `maxFrames * channels` values (zero-padded past
/// the end of the file) and the number of frames actually read is returned.
/// Returns 0 on failure.
UInt32 MagentaReadAudioFile(NSURL* url, double sampleRate, UInt32 channels,
                            UInt32 maxFrames, std::vector<float>& samples);

/// Reads an audio prompt in the format MusicCoCa expects: 10 s of 16 kHz mono,
/// looped to fill the window if the file is shorter. Returns false on failure.
bool MagentaReadAudioPromptSamples(NSURL* url, std::vector<float>& samples);
