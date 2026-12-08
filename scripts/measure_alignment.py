#!/usr/bin/env python3
"""Measure the L/R content alignment of a hello_a2a "Save Audio" export.

The export writes the model input on the left channel and the (fixed
6-frame-delayed) model output on the right. With the echo/calibrate model the
right channel should therefore lag the left by exactly --expected-frames
(default 100) frames of 1920 samples. Any deviation is a constant
content-side delay somewhere in the pipeline (e.g. codec group delay),
measured here to sub-sample precision by cross-correlation. Deviations the
two channels share (hardware, queues) cancel and are invisible by design.

Record ~30-60 s of a sharp metronome through the echo model, Save Audio,
then:  python scripts/measure_alignment.py output_audio.wav
"""

import argparse

import numpy as np
import soundfile as sf

FRAME = 1920
SR = 48000


def cross_correlate(l, r, lo, hi):
    """c[tau] = sum_n l[n] * r[n + tau] for tau in [lo, hi], via FFT."""
    n = len(l)
    size = 1
    while size < n + hi + 1:
        size *= 2
    fl = np.fft.rfft(l, size)
    fr = np.fft.rfft(r, size)
    c = np.fft.irfft(np.conj(fl) * fr, size)
    return c[lo:hi + 1]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wav", help="Stereo WAV produced by hello_a2a Save Audio")
    p.add_argument("--expected-frames", type=float, default=100.0,
                   help="Expected R-behind-L lag in 1920-sample frames "
                        "(100 for the echo model)")
    p.add_argument("--window-frames", type=float, default=2.0,
                   help="Search half-window around the expected lag, in "
                        "frames. Keep below half the metronome period so the "
                        "peak can't lock onto a neighbouring click.")
    p.add_argument("--max-seconds", type=float, default=120.0)
    args = p.parse_args()

    audio, sr = sf.read(args.wav, always_2d=True)
    if sr != SR:
        print(f"WARNING: sample rate is {sr}, expected {SR}")
    if audio.shape[1] < 2:
        raise SystemExit("Need a stereo file (input on L, output on R).")

    n = min(len(audio), int(args.max_seconds * sr))
    l = np.asarray(audio[:n, 0], dtype=np.float64)
    r = np.asarray(audio[:n, 1], dtype=np.float64)

    expected = int(round(args.expected_frames * FRAME))
    half = int(round(args.window_frames * FRAME))
    lo, hi = max(0, expected - half), expected + half

    c = cross_correlate(l, r, lo, hi)
    peak = int(np.argmax(c))
    lag = lo + peak

    # Parabolic interpolation for sub-sample precision (sharp clicks give a
    # sharp peak, so this is meaningful).
    frac = 0.0
    if 0 < peak < len(c) - 1:
        y0, y1, y2 = c[peak - 1], c[peak], c[peak + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            frac = 0.5 * (y0 - y2) / denom
    lag_precise = lag + frac

    # Confidence: normalized correlation at the peak.
    norm = np.linalg.norm(l) * np.linalg.norm(r)
    confidence = c[peak] / norm if norm > 0 else 0.0

    delta = lag_precise - args.expected_frames * FRAME
    print(f"analyzed          : {n / sr:.1f} s")
    print(f"peak lag          : {lag_precise:.1f} samples "
          f"({lag_precise / sr * 1000:.2f} ms, {lag_precise / FRAME:.4f} frames)")
    print(f"expected lag      : {args.expected_frames * FRAME:.0f} samples "
          f"({args.expected_frames:.2f} frames)")
    print(f"content delay δ   : {delta:+.1f} samples "
          f"({delta / sr * 1000:+.2f} ms, {delta / FRAME:+.4f} frames)")
    print(f"peak correlation  : {confidence:.3f}")
    if confidence < 0.1:
        print("WARNING: weak peak — use a sharper/louder metronome or a "
              "longer recording.")
    print()
    print("Interpretation: δ is the constant content-side delay of the "
          "pipeline (codec group delay etc.).")
    print("The live-sync residual minus δ is physical path latency the "
          "hardware queries under-report.")


if __name__ == "__main__":
    main()
