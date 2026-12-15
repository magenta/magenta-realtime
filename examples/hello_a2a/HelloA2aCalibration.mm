#import "HelloA2aCalibration.h"
#import "HelloA2aAudioIO.h"
#import <AVFoundation/AVFoundation.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>

@implementation HelloA2aCalibration {
    hello_a2a::HelloA2aProcessor* _processor;
    id<HelloA2aAudioIO> _audioIO;
    std::atomic<bool> _isCalibrating;
    float _manualStartOffset;
}

- (instancetype)initWithProcessor:(hello_a2a::HelloA2aProcessor*)processor
                          audioIO:(id<HelloA2aAudioIO>)audioIO {
    if (self = [super init]) {
        _processor = processor;
        _audioIO = audioIO;
        _isCalibrating.store(false);
    }
    return self;
}

- (BOOL)isCalibrating {
    return _isCalibrating.load() ||
           (_processor && (_processor->calibration_engine().is_active() || _processor->manual_delay_mode().load()));
}

- (void)log:(NSString*)message level:(NSString*)level {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (self.logHandler) self.logHandler(message ?: @"", level ?: @"info");
    });
}

- (void)progress:(float)progress status:(NSString*)status {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (self.progressHandler) self.progressHandler(progress, status ?: @"");
    });
}

- (void)complete:(NSDictionary*)result {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (self.completionHandler) self.completionHandler(result);
    });
}

- (void)startWithMode:(NSString*)modeStr
          warmstartMs:(int)warmstartMs
    fullModelPipeline:(BOOL)fullModelPipeline
         minSharpness:(float)minSharpness {
    if (!_processor) {
        [self log:@"[Init ERROR] Cannot start calibration: no processor." level:@"error"];
        return;
    }
    hello_a2a::HelloA2aProcessor* proc = _processor;

    [self log:[NSString stringWithFormat:@"[1/5 Init] startCalibration received (mode=%@, warmstart=%dms, fullModel=%@, minSharpness=%.1f)",
               modeStr, warmstartMs, fullModelPipeline ? @"YES" : @"NO", minSharpness] level:@"info"];

    AVAuthorizationStatus authStatus = _audioIO.requiresMicPermission
        ? [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio]
        : AVAuthorizationStatusAuthorized;
    if (authStatus == AVAuthorizationStatusDenied || authStatus == AVAuthorizationStatusRestricted) {
        NSString* err = @"Microphone access is off. Allow Hello A2A in System Settings > Privacy & Security > Microphone.";
        [self log:[NSString stringWithFormat:@"[AudioEngine ERROR] %@", err] level:@"error"];
        [self complete:@{@"success": @NO, @"error": err}];
        return;
    }

    // Unpause before touching the engines. The render callback starts
    // draining the playout ring the moment the output engine runs, but a
    // paused model produces nothing to replace it — and the drained
    // cushion can never be won back, because once the mic gate engages the
    // loop produces exactly one frame per frame the audio thread consumes.
    // CoreAudio's first start of a session is far slower than later ones
    // (IOProc allocation, format negotiation, `prepare`), so leaving the
    // model paused here makes the very first calibration read a shorter
    // output queue than every subsequent one, and report too large an
    // offset. Back-pressure keeps the early frames from overfilling.
    BOOL prevPaused = proc->paused().load();
    if (warmstartMs > 0) {
        proc->paused().store(false);
    }

    auto failEarly = ^(NSString* userErr, NSString* logMsg) {
        if (warmstartMs > 0 && prevPaused) {
            proc->paused().store(true);
        }
        [self log:logMsg level:@"error"];
        [self complete:@{@"success": @NO, @"error": userErr}];
    };

    // Ensure output engine is running for sweep playback
    if (!_audioIO.isSetUp) {
        failEarly(@"Output device failed to start. Check your headphones or audio interface.",
                  @"[AudioEngine ERROR] Audio engine is not set up!");
        return;
    } else if (_audioIO.isOutputRunning) {
        [self log:@"[AudioEngine] Output engine is already running." level:@"info"];
    } else {
        NSError* outErr = nil;
        if ([_audioIO startOutputWithError:&outErr]) {
            [self log:@"[AudioEngine] Output engine started successfully." level:@"info"];
        } else {
            failEarly(@"Output device failed to start. Check your headphones or audio interface.",
                      [NSString stringWithFormat:@"[AudioEngine ERROR] Output engine failed to start: %@",
                       outErr.localizedDescription ?: @"unknown error"]);
            return;
        }
    }

    // Ensure input engine is running for microphone recording
    if (proc->has_file_input()) {
        failEarly(@"Input device failed to start. Check your mic or audio interface.",
                  @"[AudioEngine ERROR] Running in file input mode; live microphone input is disabled!");
        return;
    } else if (!_audioIO.isInputConfigured) {
        failEarly(@"Input device failed to start. Check your mic or audio interface.",
                  @"[AudioEngine ERROR] Input chain is not configured! Please ensure a valid microphone device is active.");
        return;
    } else if (_audioIO.isInputRunning) {
        [self log:@"[AudioEngine] Microphone input engine is already running." level:@"info"];
    } else {
        NSError* inErr = nil;
        if ([_audioIO startInputWithError:&inErr]) {
            [self log:@"[AudioEngine] Microphone input engine started successfully." level:@"info"];
        } else {
            failEarly(@"Input device failed to start. Check your mic or audio interface.",
                      [NSString stringWithFormat:@"[AudioEngine ERROR] Input engine failed to start: %@",
                       inErr.localizedDescription ?: @"unknown error"]);
            return;
        }
    }

    hello_a2a::calibration::CalibrationMode mode = [modeStr isEqualToString:@"pulse"]
        ? hello_a2a::calibration::CalibrationMode::ClickPulse
        : hello_a2a::calibration::CalibrationMode::SineSweep;

    _isCalibrating.store(true);

    __weak HelloA2aCalibration* weakSelf = self;
    proc->calibration_engine().set_progress_callback([weakSelf](float progress, const std::string& status) {
        HelloA2aCalibration* strongSelf = weakSelf;
        if (!strongSelf) return;
        NSString* statusStr = [NSString stringWithUTF8String:status.c_str()] ?: @"";
        [strongSelf log:[NSString stringWithFormat:@"[Engine %d%%] %@", (int)std::round(progress * 100), statusStr] level:@"info"];
        [strongSelf progress:progress status:statusStr];
    });

    proc->calibration_engine().set_completion_callback([weakSelf](const auto& res) {
        HelloA2aCalibration* strongSelf = weakSelf;
        if (!strongSelf) return;
        strongSelf->_isCalibrating.store(false);
        NSString* errStr = [NSString stringWithUTF8String:res.error_message.c_str()] ?: @"";

        if (res.success) {
            [strongSelf log:[NSString stringWithFormat:@"[5/5 SUCCESS] RTL=%.2f ms (%.2f frames), PeakRatio=%.1f, EnergyRatio=%.1f, Sharpness=%.1f -> Golden Offset=%.2f frames",
                             res.hardware_rtl_ms, res.hardware_rtl_frames, res.quality.peak_ratio,
                             res.quality.energy_ratio, res.quality.peak_sharpness, res.suggested_offset_frames] level:@"success"];
        } else {
            [strongSelf log:[NSString stringWithFormat:@"[5/5 FAILED] Calibration routine failed: %@", errStr] level:@"error"];
        }

        [strongSelf complete:@{
            @"success": @(res.success),
            @"hardwareRtlMs": @(res.hardware_rtl_ms),
            @"hardwareRtlFrames": @(res.hardware_rtl_frames),
            @"suggestedOffsetFrames": @(res.suggested_offset_frames),
            @"peakRatio": @(res.quality.peak_ratio),
            @"energyRatio": @(res.quality.energy_ratio),
            @"peakSharpness": @(res.quality.peak_sharpness),
            @"error": errStr
        }];
    });

    // Read on the main thread; the device query below is not otherwise
    // touched from the background queue.
    const int queriedBufferFrames = [_audioIO bufferSize];

    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
        // prevPaused was captured above, before the pre-engine unpause.

        if (warmstartMs > 0) {
            [self log:[NSString stringWithFormat:@"[2/5 Warmstart] Starting pipeline warmstart (%d ms, fullModel=%@)...",
                       warmstartMs, fullModelPipeline ? @"YES" : @"NO"] level:@"info"];
            proc->paused().store(false);

            int elapsedMs = 0;
            while (elapsedMs < warmstartMs && self->_isCalibrating.load()) {
                float remainingSec = std::max(0.1f, (float)(warmstartMs - elapsedMs) / 1000.0f);
                float prog = 0.02f + 0.10f * ((float)elapsedMs / (float)warmstartMs);
                NSString* statusText = fullModelPipeline
                    ? [NSString stringWithFormat:@"Stabilizing neural model pipeline (%.1f s)...", remainingSec]
                    : [NSString stringWithFormat:@"Stabilizing audio pipeline buffers (%.1f s)...", remainingSec];
                [self progress:prog status:statusText];

                int step = std::min(100, warmstartMs - elapsedMs);
                std::this_thread::sleep_for(std::chrono::milliseconds(step));
                elapsedMs += step;
            }
        }

        if (!self->_isCalibrating.load()) {
            [self log:@"[WARN] Calibration was cancelled during warmstart phase." level:@"warn"];
            return;
        }

        // Snapshot pipeline metrics after warmstart stabilization.
        [self log:@"[3/5 Snapshot] Taking 10 pipeline latency snapshots (500 ms)..." level:@"info"];
        [self progress:0.15f status:@"Snapshotting pipeline latency..."];

        // The lead the offset is subtracted from. kLiveBudgetFrames is
        // measured from the END of the newest input frame, so the frame
        // spent collecting that input is already accounted for and must
        // NOT appear again in the total below; see HelloA2aProcessor.h for
        // the breakdown.
        double lead = (double)proc->live_budget_frames();

        // Restore previous state before handing the audio path to the sweep.
        if (warmstartMs > 0 && prevPaused) {
            proc->paused().store(true);
        }

        // Steady-state buffering between mic read and speaker, derived
        // rather than measured. The back-pressure gate only releases a step
        // once the playout ring has drained to
        // virtual_capacity - kFrameSamples, so the frame it produces always
        // queues behind exactly that much audio. Model exec is spent out of
        // that cushion rather than added to it, which is why the term is
        // constant no matter how fast the model runs. The inference loop
        // checks this against its own live metrics and warns if it drifts,
        // so nothing has to be sampled here.
        //
        // The frame of mic collection is deliberately absent: lead is
        // kLiveBudgetFrames, which already starts counting after it.
        const int pinSamples = proc->config().virtual_capacity -
                               hello_a2a::HelloA2aProcessor::kFrameSamples;
        double pipelineMs = (double)pinSamples / 48.0;

        // Callback start skew is a phase difference between the two I/O
        // callbacks, so in principle it cannot exceed one buffer period;
        // allow a few so a merely late callback is not rejected. Beyond
        // that it is not phase at all (device switch, engine stall) and
        // gets reported instead of applied.
        //
        // bufferSize reports frames at the *device* rate, while this
        // converts at the engine rate. Every supported device runs at
        // 48 kHz, and on anything else the mismatch only moves a
        // plausibility bound by a few percent.
        constexpr double kSamplesPerMs = 48.0;       // 48 kHz engine rate
        constexpr double kSkewBufferPeriods = 3.0;
        constexpr int kFallbackBufferFrames = 512;   // CoreAudio's default
        const double bufferMs =
            (queriedBufferFrames > 0 ? queriedBufferFrames : kFallbackBufferFrames) / kSamplesPerMs;
        const double maxSkewMs = kSkewBufferPeriods * bufferMs;

        [self log:[NSString stringWithFormat:@"[3/5 Pipeline] Buffering: %.2f ms, lead=%.1f frames", pipelineMs, lead] level:@"info"];

        [self log:@"[4/5 Calibration] Invoking CalibrationEngine::start()..." level:@"info"];
        bool started = proc->calibration_engine().start(mode, lead, minSharpness, pipelineMs, maxSkewMs);
        if (!started) {
            [self log:@"[ERROR] CalibrationEngine::start() returned false! Engine is already active or allocation failed." level:@"error"];
            self->_isCalibrating.store(false);
            [self complete:@{
                @"success": @NO,
                @"error": @"Calibration engine was already active or failed to initialize."
            }];
        }
    });
}

- (BOOL)startManual {
    if (!_processor || self.isCalibrating) return NO;
    _manualStartOffset = _processor->io_offset_frames().load();
    _processor->manual_delay_frames().store(100);
    _processor->manual_delay_mode().store(true);
    return YES;
}

- (void)confirmManual {
    if (!_processor || !_processor->manual_delay_mode().load()) return;

    float offsetFrames = std::max(0.0f, std::min(6.0f, _processor->io_offset_frames().load()));
    _processor->io_offset_frames().store(offsetFrames);
    _processor->manual_delay_mode().store(false);

    double lead = (double)_processor->live_budget_frames();
    const int pinSamples = _processor->config().virtual_capacity -
                           hello_a2a::HelloA2aProcessor::kFrameSamples;
    double pipelineMs = (double)pinSamples / 48.0;
    double totalFrames = lead - (double)offsetFrames;
    double totalMs = totalFrames * 40.0;
    double hwRtlMs = std::max(0.0, totalMs - pipelineMs);
    double hwRtlFrames = hwRtlMs / 40.0;

    [self log:[NSString stringWithFormat:@"[Manual Calibration] Confirmed Offset=%.2f frames -> Hardware RTL=%.2f ms (%.2f frames, pipeline=%.2f ms, lead=%.1f frames)",
               offsetFrames, hwRtlMs, hwRtlFrames, pipelineMs, lead] level:@"success"];

    [self complete:@{
        @"success": @YES,
        @"manual": @YES,
        @"hardwareRtlMs": @(hwRtlMs),
        @"hardwareRtlFrames": @(hwRtlFrames),
        @"suggestedOffsetFrames": @(offsetFrames),
        @"peakRatio": @0.0f,
        @"energyRatio": @0.0f,
        @"peakSharpness": @0.0f,
        @"error": @""
    }];
}

- (void)cancel {
    [self log:@"[Cancel] Calibration cancelled." level:@"warn"];
    _isCalibrating.store(false);
    if (_processor) {
        _processor->calibration_engine().cancel();
        if (_processor->manual_delay_mode().load()) {
            _processor->manual_delay_mode().store(false);
            if (self.offsetHandler) self.offsetHandler(_manualStartOffset);
        }
    }
}

@end
