# Examples

This directory contains example applications and plug-ins that consume the `magentart::core` inference engine.

## Subdirectories

- [`mrt2/`](mrt2/) — Main plugin: standalone host, AUv3 host.
- [`jam/`](jam/) — App for exploring note control.
- [`collider/`](collider/) — App for exploring prompt space.
- [`hello_mrt2/`](hello_mrt2/) — Minimal CLI application that loads a model and exports generated audio as a WAV file. Useful as the shortest starting point to understand the core API.
- [`hello_a2a/`](hello_a2a/) — Real-time audio processing application demonstrating waveform alignment and latency compensation.
- [`max/`](max/) — `mrt~` MaxMSP signal external (`.mxo`).
- [`pd/`](pd/) — `mrt~` Pure Data signal external (`.pd_darwin`).
- [`sc/`](sc/) — `MagentaRT` SuperCollider UGen plugin (`.scx`).
- [`python/`](python/) — Python API examples for the audio-to-audio model: file to file, and live accompaniment of an audio input; `torch_jam.py` plays MRT2 live from a computer or MIDI keyboard on Windows / Linux GPUs via the PyTorch backend.
