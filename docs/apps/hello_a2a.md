# Hello A2A

Real-time audio processing application demonstrating waveform alignment and latency compensation for Audio-to-Audio (A2A) models.

## Overview

`Hello A2A` is a standalone macOS application that processes audio in real-time. It is designed to demonstrate how to handle input/output latency and align generated audio with input audio, which is crucial for seamless audio-to-audio transformations.

## Features

-   **Real-time Audio I/O**: Low-latency audio processing.
-   **Waveform Visualization**: Real-time display of Input, Output, and Mixed waveforms.
-   **Latency Compensation**: Tools to align generated audio with input audio.
-   **Launcher Mode**: GUI interface to select models and configure settings.
-   **MIDI Learn**: Map MIDI controllers to UI controls.

## Build & deploy

```bash
source .venv/bin/activate
cmake . -B build
cmake --build build --target deploy_mrt3_hello_a2a -j10
```

After a successful build, the app is deployed to `~/Applications/MRT3 - Hello A2A.app`.

## Usage

1.  Launch **MRT3 - Hello A2A.app**.
2.  In **Launcher Mode**, select your Model Directory and Audio Encoder.
3.  Configure buffer sizes and other parameters if needed.
4.  Start the engine.
5.  Use the UI to monitor waveforms and adjust latency compensation (IO Offset).

## Audio Unit plugin

Hello A2A also runs inside a DAW as an AUv3 audio effect, with the app's UI and the track's audio as its input. Build and register it with:

```bash
cmake --build build --target deploy_mrt3_hello_a2a_au -j10
```

It's deployed to `~/Applications/MRT3 - Hello A2A (AU).app` and shows up in DAWs as **Google: MRT3 - Hello A2A**. See [`examples/hello_a2a/auv3/INSTALL.md`](../../examples/hello_a2a/auv3/INSTALL.md) for using it, and [`examples/hello_a2a/auv3/README.md`](../../examples/hello_a2a/auv3/README.md) for how it differs from the app.
