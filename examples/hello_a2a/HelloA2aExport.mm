#import "HelloA2aExport.h"
#import <AVFoundation/AVFoundation.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

BOOL HelloA2aSaveTokens(hello_a2a::HelloA2aProcessor* processor, NSURL* url) {
    std::vector<int32_t> tokens = processor->encoded_tokens_snapshot();
    if (tokens.empty()) {
        NSLog(@"[hello_a2a] No tokens to save.");
        return NO;
    }
    FILE* f = std::fopen(url.path.UTF8String, "wb");
    if (!f) {
        NSLog(@"[hello_a2a] Failed to open %@ for writing.", url.path);
        return NO;
    }
    std::fwrite(tokens.data(), sizeof(int32_t), tokens.size(), f);
    std::fclose(f);
    NSLog(@"[hello_a2a] Saved %zu frames of encoded tokens to %@", tokens.size() / 8, url.path);
    return YES;
}

BOOL HelloA2aSaveAudio(hello_a2a::HelloA2aProcessor* processor, NSURL* url) {
    std::vector<const float*> blocks_in_L, blocks_in_R, blocks_out_L, blocks_out_R;
    size_t totalSamples = processor->export_snapshot(blocks_in_L, blocks_in_R, blocks_out_L, blocks_out_R);
    if (totalSamples == 0) {
        NSLog(@"[hello_a2a] No audio to save.");
        return NO;
    }

    NSString* pathNoExt = [url.path stringByDeletingPathExtension];
    NSURL* inputURL = [NSURL fileURLWithPath:[pathNoExt stringByAppendingString:@"_input.wav"]];
    NSURL* outputURL = [NSURL fileURLWithPath:[pathNoExt stringByAppendingString:@"_output.wav"]];

    AVAudioFormat* fileFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatInt16 sampleRate:48000.0 channels:2 interleaved:YES];
    AVAudioFormat* processingFormat = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32 sampleRate:48000.0 channels:2 interleaved:NO];

    NSError* error = nil;
    AVAudioFile* mixFile = [[AVAudioFile alloc] initForWriting:url settings:fileFormat.settings commonFormat:AVAudioPCMFormatFloat32 interleaved:NO error:&error];
    AVAudioFile* inputFile = error ? nil : [[AVAudioFile alloc] initForWriting:inputURL settings:fileFormat.settings commonFormat:AVAudioPCMFormatFloat32 interleaved:NO error:&error];
    AVAudioFile* outputFile = error ? nil : [[AVAudioFile alloc] initForWriting:outputURL settings:fileFormat.settings commonFormat:AVAudioPCMFormatFloat32 interleaved:NO error:&error];
    if (error) {
        NSLog(@"[hello_a2a] Failed to open audio file(s) for writing: %@", error.localizedDescription);
        return NO;
    }

    const size_t blockSamples = hello_a2a::HelloA2aProcessor::kExportBlockSamples;
    AVAudioPCMBuffer* buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:processingFormat frameCapacity:(AVAudioFrameCount)blockSamples];
    float* ch0 = buffer.floatChannelData[0];
    float* ch1 = buffer.floatChannelData[1];

    size_t written = 0;
    for (size_t bi = 0; written < totalSamples; ++bi) {
        size_t n = std::min(blockSamples, totalSamples - written);
        buffer.frameLength = (AVAudioFrameCount)n;

        // 1. Hard panned mix (Input Mono on Left, Output Mono on Right)
        for (size_t s = 0; s < n; ++s) {
            ch0[s] = (blocks_in_L[bi][s] + blocks_in_R[bi][s]) * 0.5f;
            ch1[s] = (blocks_out_L[bi][s] + blocks_out_R[bi][s]) * 0.5f;
        }
        if (![mixFile writeFromBuffer:buffer error:&error]) break;

        // 2. Input Stereo
        std::memcpy(ch0, blocks_in_L[bi], n * sizeof(float));
        std::memcpy(ch1, blocks_in_R[bi], n * sizeof(float));
        if (![inputFile writeFromBuffer:buffer error:&error]) break;

        // 3. Output Stereo
        std::memcpy(ch0, blocks_out_L[bi], n * sizeof(float));
        std::memcpy(ch1, blocks_out_R[bi], n * sizeof(float));
        if (![outputFile writeFromBuffer:buffer error:&error]) break;

        written += n;
    }

    if (error) {
        NSLog(@"[hello_a2a] Failed to write audio file(s): %@", error.localizedDescription);
        return NO;
    }
    NSLog(@"[hello_a2a] Exported %zu samples (%.1f s) of audio to 3 files.", written, written / 48000.0);
    return YES;
}
