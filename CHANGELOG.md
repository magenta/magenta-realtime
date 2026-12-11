# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- PyTorch backend (`magenta_rt.torch`, `magenta-rt[torch]`) for MRT2 inference on
  NVIDIA (CUDA), AMD (ROCm, including Windows) and CPU, with a real-time
  `StreamingEngine` (one CUDA/HIP graph per 40 ms frame). Loads the raw JAX
  checkpoints; verified against the JAX reference with
  `tests/test_torch_parity.py`. Currently `mrt2_small`.
- `mrt torch generate`, and `examples/python/torch_jam.py`, a live jam app played
  from the computer or a MIDI keyboard.

## [3.0.0] - 2026-12-08

### Added

- Magenta RealTime 3 (MRT3): `mrt3_base`, an audio-to-audio model that generates
  an accompaniment for an input track in real time, steered by a style prompt and
  a target role. Model card: [MODEL-MRT3.md](MODEL-MRT3.md).
- New example: MRT3 - Hello A2A, a macOS app for live audio-to-audio accompaniment.
- `mrt mlx generate --input-audio FILE` with `--role` and `-o`, using the
  recommended A2A settings (temperature 1.0, top-k 30, guidance 1.4 / 0.6 / 3.6).
- Python A2A API (`MagentaRTA2AMlxfn.generate()`), `examples/python/a2a_file_to_file.py`
  and `a2a_live.py`, and [docs/audio_to_audio.md](docs/audio_to_audio.md).
- `mrt models init --a2a` / `mrt models download mrt3_base --a2a`.

### Changed

- **Breaking:** Python classes renamed: `MagentaRT2Jax` → `MagentaRTJax`,
  `MagentaRT2Mlx` → `MagentaRTMlx`, `MagentaRT2StdMlxfn` → `MagentaRTStdMlxfn`.
- **Breaking:** models, checkpoints and resources now live under
  `~/Documents/Magenta/magenta-rt-v3` (was `magenta-rt-v2`); run `mrt models init`
  and `mrt models download` again, or move the folder.
- **Breaking:** requires Python >= 3.12. MLX is pinned to 0.32.1, and the MRT2
  exports were re-made for it: downloads come from the `mrt2-2.1.0` tag of
  [google/magenta-realtime-2](https://huggingface.co/google/magenta-realtime-2);
  the 2.0.x files remain at the `mrt2-2.0.3` tag.
- sequence-layers is now a PyPI dependency (`sequence-layers>=0.3`) instead of a
  vendored git submodule. It requires JAX >= 0.12; JAX outputs differ from those
  produced with JAX 0.11.
- MusicCoCa embeddings are L2-normalized before quantization

### Fixed

- Multi-channel audio prompts are averaged to mono instead of keeping only the
  first channel.

## [2.0.3] - 2026-07-30

- Fix prefilling forced token bug
- Increase modularity on the MRT2 model input/conditioning configs
- Add mrt checkpoints download CLI
- Improvements and bug fixes to examples

## [2.0.2] - 2026-06-04

### Added

- First release of Magenta RealTime 2.
- - Model weights via Hugging Face
- - PyPI package `magenta-rt[mlx]` supports JAX and optionally MLX
- - C++ inference library
- New examples:
- - Jam v0.0.1
- - Collider v0.0.1
- - Audio Unit (AUv3) v0.0.1
- - Standalone v0.0.1
- - Pure Data v0.0.1
- - SuperCollider v0.0.1
- - Max/MSP v0.0.1

### Removed

- Removed Magenta RealTime 1. It can be found at the branch [v1_legacy](https://github.com/magenta/magenta-realtime/commits/v1_legacy).
