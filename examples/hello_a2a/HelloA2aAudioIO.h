#pragma once
#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#include "HelloA2aProcessor.h"

/// Duplex audio I/O for hello_a2a: an output engine that plays the processor's
/// rings, an input engine that resamples the mic into them, device selection,
/// and reported I/O latency.
@interface HelloA2aAudioIO : NSObject

- (instancetype)initWithProcessor:(hello_a2a::HelloA2aProcessor*)processor;

/// Devices (CoreAudio UIDs) to bind before `setupWithError:` builds the
/// graphs, so each chain is built once against the right device. A device
/// that isn't connected falls back to the system default.
@property (nonatomic, copy) NSString* preferredInputUID;
@property (nonatomic, copy) NSString* preferredOutputUID;

/// Builds both audio graphs. Starts them unless the processor is paused.
- (BOOL)setupWithError:(NSError**)error;
@property (nonatomic, readonly) BOOL isSetUp;

/// Starts output, and input unless the processor reads from a file.
- (void)start;
- (void)pause;
/// Removes observers and stops both engines. Call before tearing down the processor.
- (void)stop;

- (BOOL)startOutputWithError:(NSError**)error;
- (BOOL)startInputWithError:(NSError**)error;
@property (nonatomic, readonly) BOOL isOutputRunning;
@property (nonatomic, readonly) BOOL isInputRunning;
@property (nonatomic, readonly) BOOL isInputConfigured;

/// Drops the resampler's fractional remainder on the next active buffer.
- (void)resetInputConverter;

/// Highest absolute sample per selected input channel since the last call.
/// Returns NO when no usable input is running.
- (BOOL)takeInputPeakLeft:(float*)left right:(float*)right;

/// Whether live input needs the user's microphone permission: a CoreAudio
/// device does; a plugin's track doesn't. Calibration checks it first.
@property (nonatomic, readonly) BOOL requiresMicPermission;

// ─── Devices ─────────────────────────────────────────────────────────────────
/// Called on the main queue whenever the device list, system default, or
/// engine configuration changes so the UI can refresh its device state.
@property (nonatomic, copy) void (^devicesChangedHandler)(void);

/// Each entry: {id, name, channels, selected}.
- (NSArray<NSDictionary*>*)inputDevices;
- (NSArray<NSDictionary*>*)outputDevices;
- (void)setInputDevice:(AudioDeviceID)deviceID;
- (void)setOutputDevice:(AudioDeviceID)deviceID;
/// CoreAudio UID of the current device: stable across replugs and reboots,
/// unlike `AudioDeviceID`.
- (NSString*)currentDeviceUID:(BOOL)input;
/// The current device, or the saved one (else the system default) before
/// the engines exist.
- (AudioDeviceID)currentDevice:(BOOL)input;

// ─── Buffer size & latency ───────────────────────────────────────────────────
/// The device's own I/O buffer size (frames); the app never changes it.
- (int)bufferSize;

/// I/O path latency from the CoreAudio device query (an under-report; the
/// calibration measures the remainder).
@property (nonatomic, readonly) double inLatencyMs;
@property (nonatomic, readonly) double outLatencyMs;
- (void)updateHardwareLatency;

@end
