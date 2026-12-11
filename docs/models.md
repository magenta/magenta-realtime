# Models

Magenta RealTime comprises three components:
1. [MusicCoCa](https://arxiv.org/abs/2508.04651): a text / audio style embedding model
2. [SpectroStream](https://arxiv.org/abs/2508.05207): a codec model for audio encoding and decoding
3. [Depthformer](https://deepmind.google/blog/pushing-the-frontiers-of-audio-generation/): a transformer-based model that generates SpectroStream tokens

## Hardware requirements

We offer three models so far:

- **`mrt2_small`** (230M parameters) — MIDI model, runs real-time on any Apple Silicon Mac, including Air models.
- **`mrt2_base`** (2.4B parameters) — MIDI model, higher quality; requires a Pro/Max chip for real-time streaming.
- **`mrt3_base`** (2.3B parameters) — A2A model, higher quality; requires a Pro/Max chip for real-time streaming.

The table below shows which devices support **real-time streaming** (generating audio faster than playback):

| Device | `mrt2_small` (230M) | `mrt2_base` (2.4B) | `mrt3_base` (2.3B) |
|---|---|---|---|
| M5 Max | ✅ | ✅ | ✅ |
| M3 Max | ✅ | ✅ | ✅ |
| M2 Max | ✅ | ✅ | ✅ |
| M4 Pro | ✅ | ✅ | ✅ |
| M2 Pro | ✅ | ❌ | ❌ |
| M1 Pro | ✅ | ❌ | ❌ |
| M4 Air | ✅ | ❌ | ❌ |
| M3 Air | ✅ | ❌ | ❌ |
| M1 Air | ✅ | ❌ | ❌ |

On Windows and Linux, `mrt2_small` also streams in real time on NVIDIA and AMD
GPUs through the [PyTorch backend](torch.md) (for example ~24 ms per 40 ms frame
on an AMD Radeon RX 9060 XT).

## Download models

Use the `mrt models` CLI to fetch models (automatically saved in `~/Documents/Magenta/magenta-rt-v3/`)

```bash
# Download resource models:
# MusicCoCa and SpectroStream
mrt models init

# Download Depthformer models
# exported in mlxfn format
mrt models download

# Audio-to-audio (MRT3): its resources and model
mrt models init --a2a
mrt models download mrt3_base --a2a
```

Expected directory layout:

```
~/Documents/Magenta/magenta-rt-v3/
├── resources/
│   ├── musiccoca/
│   │   ├── audio_preprocessor.tflite
│   │   ├── mapper.tflite
│   │   ├── music_encoder.tflite
│   │   ├── pretrained_vector_quantizer.tflite
│   │   ├── spm.model
│   │   └── text_encoder.tflite
│   └── spectrostream/
│       ├── spectrostream_encoder.mlxfn              # MRT2
│       ├── spectrostream_encoder_step.mlxfn         # MRT3 (streaming)
│       ├── spectrostream_encoder_step_state.safetensors
│       ├── decoder.safetensors
│       ├── encoder.safetensors
│       └── quantizer.safetensors
├── models/
│   └── <model_name>/
│       ├── <model_name>.mlxfn
│       └── <model_name>_state.safetensors
└── checkpoints/
    └── <model_name>.safetensors
```

## Download raw checkpoints

One may find raw model checkpoints (safetensors before exporting to mlxfn) useful for research purposes. Thus we offer them via `mrt checkpoints download` CLI.
