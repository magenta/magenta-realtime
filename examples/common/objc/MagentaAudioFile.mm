#import "MagentaAudioFile.h"
#import <AudioToolbox/AudioToolbox.h>

UInt32 MagentaReadAudioFile(NSURL* url, double sampleRate, UInt32 channels,
                            UInt32 maxFrames, std::vector<float>& samples) {
    ExtAudioFileRef extFile = nullptr;
    if (ExtAudioFileOpenURL((__bridge CFURLRef)url, &extFile) != noErr || !extFile) {
        return 0;
    }

    // Apple's ExtAudioFile (AudioToolbox) does not downmix to mono: with a
    // 1-channel client format and no channel map, its converter keeps only
    // channel 0 of a multi-channel file and discards the rest.
    // So read at the source channel count and
    // average into mono ourselves, matching Python's
    // `Waveform.as_mono("average")`.
    UInt32 readChannels = channels;
    if (channels == 1) {
        AudioStreamBasicDescription fileFormat = {};
        UInt32 propSize = sizeof(fileFormat);
        if (ExtAudioFileGetProperty(extFile, kExtAudioFileProperty_FileDataFormat,
                                    &propSize, &fileFormat) == noErr &&
            fileFormat.mChannelsPerFrame > 1) {
            readChannels = fileFormat.mChannelsPerFrame;
        }
    }

    AudioStreamBasicDescription clientFormat = {};
    clientFormat.mSampleRate = sampleRate;
    clientFormat.mFormatID = kAudioFormatLinearPCM;
    clientFormat.mFormatFlags = kAudioFormatFlagIsFloat;
    clientFormat.mBitsPerChannel = 32;
    clientFormat.mChannelsPerFrame = readChannels;
    clientFormat.mBytesPerFrame = 4 * readChannels;
    clientFormat.mFramesPerPacket = 1;
    clientFormat.mBytesPerPacket = 4 * readChannels;

    UInt32 framesRead = 0;
    if (ExtAudioFileSetProperty(extFile, kExtAudioFileProperty_ClientDataFormat,
                                sizeof(clientFormat), &clientFormat) == noErr) {
        const bool downmixToMono = (channels == 1 && readChannels > 1);
        std::vector<float> multi;
        std::vector<float>& readBuf = downmixToMono ? multi : samples;
        readBuf.assign((size_t)maxFrames * readChannels, 0.0f);

        AudioBufferList bufferList;
        bufferList.mNumberBuffers = 1;
        bufferList.mBuffers[0].mNumberChannels = readChannels;
        bufferList.mBuffers[0].mDataByteSize = (UInt32)(readBuf.size() * sizeof(float));
        bufferList.mBuffers[0].mData = readBuf.data();

        framesRead = maxFrames;
        if (ExtAudioFileRead(extFile, &framesRead, &bufferList) != noErr) {
            framesRead = 0;
        } else if (downmixToMono) {
            samples.assign((size_t)maxFrames, 0.0f);
            const float inv = 1.0f / (float)readChannels;
            for (UInt32 f = 0; f < framesRead; ++f) {
                float sum = 0.0f;
                const size_t base = (size_t)f * readChannels;
                for (UInt32 ch = 0; ch < readChannels; ++ch) {
                    sum += multi[base + ch];
                }
                samples[f] = sum * inv;
            }
        }
    }
    ExtAudioFileDispose(extFile);
    return framesRead;
}

bool MagentaReadAudioPromptSamples(NSURL* url, std::vector<float>& samples) {
    const UInt32 maxFrames = 160000;  // 10 s @ 16 kHz
    UInt32 framesRead = MagentaReadAudioFile(url, 16000.0, 1, maxFrames, samples);
    if (framesRead == 0) return false;
    for (UInt32 i = framesRead; i < maxFrames; ++i) {
        samples[i] = samples[i % framesRead];
    }
    return true;
}
