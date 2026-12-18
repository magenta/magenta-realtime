#pragma once
#import <Foundation/Foundation.h>
#include "HelloA2aProcessor.h"

@protocol HelloA2aAudioIO;

/// Runs the round-trip latency calibration: warms the pipeline, derives the
/// steady-state buffering, then hands the audio path to `CalibrationEngine`.
/// All callbacks are delivered on the main queue.
@interface HelloA2aCalibration : NSObject

- (instancetype)initWithProcessor:(hello_a2a::HelloA2aProcessor*)processor
                          audioIO:(id<HelloA2aAudioIO>)audioIO;

@property (nonatomic, copy) void (^logHandler)(NSString* message, NSString* level);
@property (nonatomic, copy) void (^progressHandler)(float progress, NSString* status);
/// Keys: success, hardwareRtlMs, hardwareRtlFrames, suggestedOffsetFrames,
/// peakRatio, energyRatio, peakSharpness, error; manual for manual results.
@property (nonatomic, copy) void (^completionHandler)(NSDictionary* result);
/// Restores the offset from before a cancelled manual calibration.
@property (nonatomic, copy) void (^offsetHandler)(float offsetFrames);

@property (nonatomic, readonly) BOOL isCalibrating;

/// `mode` is "sweep" or "pulse".
- (void)startWithMode:(NSString*)mode
          warmstartMs:(int)warmstartMs
    fullModelPipeline:(BOOL)fullModelPipeline
         minSharpness:(float)minSharpness;
/// Replaces the output with the input delayed by 4 s. The user adjusts the
/// I/O offset by ear until the two line up, then confirms or cancels.
/// Returns NO if a calibration is already running.
- (BOOL)startManual;
- (void)confirmManual;
- (void)cancel;

@end
